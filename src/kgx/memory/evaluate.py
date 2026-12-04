"""Scoring an extracted memory graph against benchmark gold.

The extractor (``gpt-5.5``) never grades itself: every judgment here is made by a different
model, by default ``glm.llm("match")`` (``gpt-5.4``), under strict structured output, so a verdict
is one of a fixed set of strings and never prose to be parsed.

==========================  ==================================================================
scorer                      question it answers
==========================  ==================================================================
:func:`judge_fact`          does any of these memories state this gold fact?
                            (``stated`` / ``partial`` / ``absent``, and which memories), under
                            a ``key`` (main point + specifics) or ``strict`` (every detail) rubric
:func:`judge_support`       is this memory supported by the turns it cites?
                            (``supported`` / ``unsupported`` / ``trivial``)
:func:`classify_kind`       which of the six memory kinds is this statement?
:func:`judge_preservation`  did an extraction keep a turn's polarity, comparison or change?
:func:`miss_reason`         a gold fact the graph does not hold: never extracted, extracted
                            wrong, or extracted but linked to the wrong turns?
==========================  ==================================================================

Candidates come from evidence linking: a memory is a candidate for a gold item when the turns
it cites (``FROM_MESSAGE``, stored as ``evidence``) overlap the gold item's source turns.
Judging the same gold item against *every* memory of the partition as well measures how much
of recall depends on that link being right.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any, Iterable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from kgx.memory.schema import MEMORY_KINDS, Kind

# ---------------------------------------------------------------------------------------------
# Ids: benchmark gold → Message node ids
# ---------------------------------------------------------------------------------------------


def dolphin_message_id(persona: str, message_id: str, *, ns: str | None = None) -> str:
    """DolphinBench ``"000012"`` → the ``Message`` id ``dolphin-alex:m000012``."""
    uid = f"dolphin-{persona}:m{message_id}"
    return f"{ns}/{uid}" if ns else uid


def beam_message_id(conv_id: str, turn: int, *, ns: str | None = None) -> str:
    """BEAM turn ``62`` of conversation ``15`` → ``beam15:t62``."""
    uid = f"beam{conv_id}:t{turn}"
    return f"{ns}/{uid}" if ns else uid


def evidence_overlap(memories: Iterable[dict[str, Any]], ids: Iterable[str]) -> list[dict[str, Any]]:
    """Memories whose ``evidence`` (cited message ids) shares at least one id with ``ids``."""
    wanted = set(ids)
    return [m for m in memories if wanted & set(m.get("evidence") or [])]


def render_memories(memories: Sequence[dict[str, Any]], *, dates: bool = False) -> str:
    """One line per memory, keyed ``M1``, ``M2``…, as a judge sees them.

    ``dates`` adds each memory's ``observed_at`` (the date of the turns that evidence it), which
    the graph stores but the statement may not repeat.
    """
    lines = []
    for i, m in enumerate(memories, 1):
        extra = ", ".join(f"{k}={m[k]}" for k in ("aspect", "value", "polarity", "certainty") if m.get(k))
        head = m.get("kind", "?") + (f", observed {m['observed_at']}" if dates and m.get("observed_at") else "")
        lines.append(f"[M{i}] ({head}) {m.get('statement', '')}" + (f"  [{extra}]" if extra else ""))
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------
# Verdict shapes (strict structured output)
# ---------------------------------------------------------------------------------------------


class FactVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["stated", "partial", "absent"] = Field(
        description="stated: one memory (or two together) states the gold fact's key content; partial: a "
        "memory covers it but misses or gets wrong a key detail; absent: no memory states it")
    memories: list[str] = Field(description="Keys of the memories that state it, e.g. ['M3']; [] if absent")
    reason: str = Field(description="Under 25 words")


class SupportVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["supported", "unsupported", "trivial"] = Field(
        description="supported: the cited turns state or clearly imply it and it is worth remembering; "
        "unsupported: the turns do not say this, or it misattributes, overstates or gets a detail wrong; "
        "trivial: true but not worth remembering beyond this conversation")
    reason: str = Field(description="Under 25 words")


class KindVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Kind


class PreservationVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["preserved", "lost", "absent", "no_stance"] = Field(
        description="preserved: the extraction keeps the turn's stance (like/dislike, chosen over what, "
        "changed from what, not/no longer); lost: it records the things but drops or inverts that stance; "
        "absent: it records nothing about the stance at all; no_stance: the message expresses no such stance")
    lost: list[Literal["polarity", "comparison", "change", "negation", "condition"]] = Field(
        description="What was dropped or inverted; [] when preserved")
    reason: str = Field(description="Under 25 words")


FACT_SYSTEM = """You check whether a personal assistant's memory store contains a piece of gold information about its user, in full.

You are given numbered MEMORIES, extracted from the user's own messages and dated by when they were said, then one GOLD item.
"The user" in a memory is the person the gold item is about, whether the gold item names them (e.g. "Alex Valdez") or speaks as "I".
- stated: the memories (one, or several together) carry EVERY detail the gold item states: its main point, its specifics (numbers, names, dates, times, which option over which), and the reasons, conditions and context it gives. Wording does not matter; meaning does. A date may come from a memory's observed date.
- partial: the memories cover the gold item but at least one of its details, reasons or conditions is missing or wrong.
- absent: no memory covers it.

MEMORIES:
{memories}"""

FACT_SYSTEM_KEY = """You check whether a personal assistant's memory store contains a piece of gold information about its user.

You are given numbered MEMORIES, extracted from the user's own messages and dated by when they were said, then one GOLD item.
"The user" in a memory is the person the gold item is about, whether the gold item names them (e.g. "Alex Valdez") or speaks as "I".
- stated: the memories (one, or several together) carry the gold item's main point and its key specifics: the numbers, names, dates, and which option over which. Missing background, rationale or exact wording does not matter, and a date may come from a memory's observed date.
- partial: a memory covers the same thing but a key specific is missing or wrong (a different number or date, an old value instead of the current one), or only part of the main point is there.
- absent: no memory covers it.

MEMORIES:
{memories}"""

#: The two readings of "does the store hold this fact", both with observed dates and "the user" =
#: the person the gold names. ``key``: the main point and its key specifics; reasons, background
#: and wording do not matter. ``strict``: every detail the gold states, reasons and conditions too.
FACT_RUBRICS = ("key", "strict")

SUPPORT_SYSTEM = """You audit one memory that an assistant extracted about its user, against the conversation turns the memory cites as evidence.

Verdicts:
- supported: the cited turns state it or clearly imply it, and it is worth remembering about the user.
- unsupported: the turns do not say it, or the memory misattributes, overstates (e.g. turns a maybe into a decision) or gets a detail wrong.
- trivial: it is supported, but it is small talk or only true for that one moment, not worth remembering."""

KIND_SYSTEM = """Classify a statement about a person into exactly one memory kind:
{kinds}"""


def _kinds_text() -> str:
    return "\n".join(f"- {k}: {v}" for k, v in MEMORY_KINDS.items())


async def _ask(llm: Any, system: str, user: str, model: type[BaseModel]) -> BaseModel:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    response = await llm.ainvoke(messages, response_format=model)
    return model.model_validate_json(response.content)


async def judge_fact(llm: Any, gold: str, memories: Sequence[dict[str, Any]], *, rubric: str = "key") -> FactVerdict:
    """Does any memory state ``gold``? No memories → ``absent`` without a call.

    ``rubric="key"`` (default) asks for the gold item's main point and key specifics;
    ``rubric="strict"`` asks for every detail it states, reasons and conditions included. Both show
    the judge each memory's observed date and tell it "the user" is the person the gold names. The memory list goes in the system message and the gold item last, so judging
    many gold items against the same memory list reuses OpenAI's prompt cache.
    """
    if rubric not in FACT_RUBRICS:
        raise ValueError(f"rubric must be one of {FACT_RUBRICS}")
    if not memories:
        return FactVerdict(verdict="absent", memories=[], reason="no candidate memories")
    template = FACT_SYSTEM_KEY if rubric == "key" else FACT_SYSTEM
    system = template.format(memories=render_memories(memories, dates=True))
    return await _ask(llm, system, f"GOLD: {gold}", FactVerdict)  # type: ignore[return-value]


async def judge_support(llm: Any, memory: dict[str, Any], turns: Sequence[str]) -> SupportVerdict:
    """Is ``memory`` supported by the texts of the turns it cites?"""
    body = "\n".join(f"[turn {i}] {t}" for i, t in enumerate(turns, 1)) or "(no turns)"
    user = f"MEMORY ({memory.get('kind', '?')}): {memory.get('statement', '')}\n\nCITED TURNS:\n{body}"
    return await _ask(llm, SUPPORT_SYSTEM, user, SupportVerdict)  # type: ignore[return-value]


PRESERVATION_SYSTEM = """You audit what a knowledge-graph extractor kept from one message a user wrote to an assistant.

The message may express a stance: a preference or dislike, a choice of one option over another, a change of mind, a negation ("not", "no longer"), or a condition ("if", "unless"). If it expresses none (the cue words were incidental, e.g. "over the weekend"), answer no_stance.
You see the message and everything the extractor produced from it, as text.
Decide whether someone reading ONLY the extraction would know that stance correctly: which way the preference points, what was chosen over what, what changed from what, what is no longer true.
- preserved: the stance survives (in a property, a statement, a relationship type, anything).
- lost: the extraction names the things involved but drops or inverts the stance.
- absent: the extraction records nothing about the stance."""


async def judge_preservation(llm: Any, turn: str, extraction: str) -> PreservationVerdict:
    """Did an extraction keep the polarity / comparison / change a user turn expresses?"""
    user = f"MESSAGE:\n{turn}\n\nEXTRACTION:\n{extraction or '(nothing)'}"
    return await _ask(llm, PRESERVATION_SYSTEM, user, PreservationVerdict)  # type: ignore[return-value]


async def classify_kind(llm: Any, statement: str) -> str:
    v = await _ask(llm, KIND_SYSTEM.format(kinds=_kinds_text()), statement, KindVerdict)
    return v.kind  # type: ignore[attr-defined]


async def gather_limited(coros: Iterable[Any], limit: int = 8, *, warm_first: bool = False) -> list[Any]:
    """``asyncio.gather`` with a concurrency limit. ``warm_first`` runs the first alone, so the
    rest can hit the prompt cache its shared prefix created."""
    coros = list(coros)
    if not coros:
        return []
    head: list[Any] = []
    if warm_first:
        head = [await coros[0]]
        coros = coros[1:]
    sem = asyncio.Semaphore(limit)

    async def one(c: Any) -> Any:
        async with sem:
            return await c

    return head + list(await asyncio.gather(*(one(c) for c in coros)))


# ---------------------------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------------------------

MISS_REASONS = ("hit", "judges disagree", "partly unlinked", "evidence mislinked",
                "extracted but wrong", "wrong and unlinked", "not extracted")


def miss_reason(with_evidence: str, with_all: str, *, all_match_linked: str | None = None) -> str:
    """Why a gold fact is (not) in the graph, from two verdicts on it.

    ``with_evidence``: the verdict over memories whose evidence overlaps the fact's source turns.
    ``with_all``: the verdict over every memory in the partition.
    ``all_match_linked``: of the memories the second judgment matched, do ``"all"``, ``"some"`` or
    ``"none"`` cite the fact's turns (``None`` when unknown)?

    * ``hit`` — stated by evidence-linked memories.
    * ``judges disagree`` — the all-memory judgment says stated, using only evidence-linked memories
      the first judgment did not accept: the same memories, read differently.
    * ``partly unlinked`` — stated, but only together with a memory that does not cite the fact's
      turns: part of the fact sits under the wrong (or an incomplete) citation.
    * ``evidence mislinked`` — stated only by memories that do not cite the fact's turns.
    * ``extracted but wrong`` — the closest memory is ``partial``: right topic, wrong or missing detail.
    * ``wrong and unlinked`` — nothing linked covers it, and the partial match is a memory citing
      other turns: possibly a link failure as well as a detail failure.
    * ``not extracted`` — nothing covers it.
    """
    if with_evidence == "stated":
        return "hit"
    if with_all == "stated":
        return {"all": "judges disagree", "some": "partly unlinked"}.get(all_match_linked or "", "evidence mislinked")
    if with_evidence == "partial":
        return "extracted but wrong"
    if with_all == "partial":
        return "wrong and unlinked" if all_match_linked in ("none", None) else "extracted but wrong"
    return "not extracted"


def link_state(picked: Sequence[dict[str, Any]], ids: Iterable[str]) -> str | None:
    """``"all"`` / ``"some"`` / ``"none"`` of ``picked`` memories cite one of ``ids``; ``None`` if none picked."""
    if not picked:
        return None
    wanted = set(ids)
    n = sum(bool(wanted & set(m.get("evidence") or [])) for m in picked)
    return "all" if n == len(picked) else "some" if n else "none"


def recall(verdicts: Iterable[str], *, partial_credit: float = 0.0) -> float:
    vs = list(verdicts)
    if not vs:
        return 0.0
    return sum(1.0 if v == "stated" else partial_credit if v == "partial" else 0.0 for v in vs) / len(vs)


def distribution(kinds: Iterable[str]) -> dict[str, float]:
    """Share of each memory kind, in the schema's order, summing to 1."""
    c = Counter(kinds)
    total = sum(c.values()) or 1
    return {k: c.get(k, 0) / total for k in MEMORY_KINDS}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n (the precision sample is small)."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (max(0.0, centre - half), min(1.0, centre + half))
