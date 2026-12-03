"""Time for agent memory: supersession, contradiction, and bi-temporal validity on the memory graph.

The extractor (notebook 21) writes every memory ``current = true``. When the user changes their
mind, both values stay current: *the sneaker budget is $600* and *the sneaker budget is $650*.
This module decides, for each memory, how it relates to the earlier memories of the same user,
and writes the answer into the graph::

    (:Memory)-[:SUPERSEDES|CONTRADICTS|REINFORCES|REFINES {method, reason, at}]->(:Memory)

A superseded memory is never deleted. It keeps its statement and evidence, and gets
``current = false``, ``valid_until`` (when it stopped being true in the world) and
``superseded_at`` (when the agent learned that), so "what is true now", "what was true on
2023-04-05" and "what did the agent believe on 2023-04-05" are three different queries.

==============================  ===============================================================
piece                           what it does
==============================  ===============================================================
:func:`read_memories`           a partition's memories as :class:`Mem` rows, in conversation
                                order (latest evidence turn: ``ts``, then position)
candidate generators            earlier memories that might be related: :func:`exact_aspect`,
                                :func:`fuzzy_aspect`, :func:`vector_candidates` (Cypher 25
                                ``SEARCH`` on ``memory_embedding`` with an in-index
                                ``WHERE source/user_id/current``), :func:`shared_entity`,
                                :func:`union`
:func:`judge`                   one strict-JSON LLM call per new memory: the relation to each
                                of its candidates (unrelated candidates are left out)
:func:`latest_wins`             the no-LLM baselines: every candidate (above a score) is
                                superseded by the later memory
:func:`plan_updates` /          decisions → edges and property updates (pure), then one write;
:func:`apply_decisions`         processed in conversation order
:class:`SupersessionResolver`   a graphrag ``Component``: for a partition (or the memories one
                                run wrote), session by session in order, candidates → judge →
                                write; idempotent (``temporal_checked``)
:func:`reset`                   undo everything this module wrote to a partition
gold and scoring                :func:`load_gold`, :func:`score` against
                                ``kgx/data/memory_change_gold.json``
:func:`ensure_temporal`         the canonical partitions, once, with the recommended method;
                                a ``(:TemporalRun)`` node makes re-runs no-ops
==============================  ===============================================================

Everything is scoped to one partition and one user: memories of two users are never compared.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Optional, Sequence

from neo4j_graphrag.components.base import Component, DataModel
from pydantic import BaseModel, ConfigDict, Field

from kgx.memory import store

RELATIONS = ("supersedes", "contradicts", "reinforces", "refines", "unrelated")
EDGE_TYPES = {"supersedes": "SUPERSEDES", "contradicts": "CONTRADICTS", "reinforces": "REINFORCES", "refines": "REFINES"}
TEMPORAL_RUN = "TemporalRun"
GOLD_PATH = Path(__file__).resolve().parents[1] / "data" / "memory_change_gold.json"
#: The partitions ``ensure_temporal`` processes (the ones notebook 22 resolved).
TEMPORAL_PARTITIONS = ("beam:15", "beam:16", "beam:11", "beam:17", "dolphin:alex")
#: Bump when the recommended method or its settings change: ``ensure_temporal`` re-runs.
VERSION = "3"
#: Version history. 1: neighbours by ``SEARCH``, no verifier. 2: exact neighbours + verifier. 3: the prompt
#: examples replaced by invented ones (v1/v2 used pairs from notebook 23's gold), and LLM failures are no longer
#: silent: a memory whose judgment failed is not stamped, and ``ensure_temporal`` records no run with errors.

Relation = Literal["supersedes", "contradicts", "reinforces", "refines", "unrelated"]
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def strip_ns(value: str) -> str:
    """``nb23/beam15:t62`` → ``beam15:t62``."""
    head, sep, tail = value.partition("/")
    return tail if sep and ":" not in head else value


def memory_key(evidence: Sequence[str], statement: str) -> str:
    """A memory's stable, namespace-free key: first evidence turn + statement.

    Memory nodes carry no id of their own (graphrag's writer drops the extraction-time id), and a
    namespaced copy replays the same extraction, so this key is the same in ``beam:15`` and
    ``nb23/beam:15``.
    """
    first = strip_ns(evidence[0]) if evidence else ""
    return f"{first}|{statement}"


# =============================================================================================
# Reading memories
# =============================================================================================


@dataclass
class Mem:
    """One memory as the temporal layer sees it."""

    id: str  # elementId
    key: str
    statement: str
    kind: str = ""
    aspect: str = ""
    value: str = ""
    polarity: str = ""
    certainty: str = ""
    valid_from: str = ""
    valid_until: str = ""
    observed_at: str = ""
    current: bool = True
    evidence: list[str] = field(default_factory=list)
    session: str = ""
    ts: str = ""
    position: int = 0
    entities: list[str] = field(default_factory=list)
    checked: str | None = None

    @property
    def order(self) -> tuple[str, int, str]:
        """Conversation order: the latest evidence turn's timestamp, then its position, then the key."""
        return (self.ts, self.position, self.key)

    def before(self, other: "Mem") -> bool:
        """Strictly earlier in the conversation (memories of one turn are simultaneous)."""
        return (self.ts, self.position) < (other.ts, other.position)


def read_memories(drv: Any, source: str) -> list[Mem]:
    """Every memory of ``source``, ordered by its latest evidence turn."""
    rows = store.query(drv, """
        MATCH (m:Memory {source: $source})
        OPTIONAL MATCH (m)-[:FROM_MESSAGE]->(msg:Message)
        WITH m, msg ORDER BY msg.ts DESC, msg.position DESC
        WITH m, collect(msg)[0] AS last
        OPTIONAL MATCH (m)-[:ABOUT]->(e)
        RETURN elementId(m) AS id, m.statement AS statement, m.kind AS kind, m.aspect AS aspect, m.value AS value,
               m.polarity AS polarity, m.certainty AS certainty, m.valid_from AS valid_from,
               m.valid_until AS valid_until, m.observed_at AS observed_at, m.current AS current,
               coalesce(m.evidence, []) AS evidence, last.session AS session, last.ts AS ts,
               coalesce(last.position, 0) AS position, collect(DISTINCT elementId(e)) AS entities,
               m.temporal_checked AS checked""", source=source)
    out = [Mem(id=r["id"], key=memory_key(r["evidence"], r["statement"] or ""), statement=r["statement"] or "",
               kind=r["kind"] or "", aspect=r["aspect"] or "", value=r["value"] or "", polarity=r["polarity"] or "",
               certainty=r["certainty"] or "", valid_from=r["valid_from"] or "", valid_until=r["valid_until"] or "",
               observed_at=r["observed_at"] or "", current=r["current"] is not False, evidence=list(r["evidence"]),
               session=r["session"] or "", ts=r["ts"] or r["observed_at"] or "", position=int(r["position"] or 0),
               entities=[e for e in r["entities"] if e], checked=r["checked"]) for r in rows]
    return sorted(out, key=lambda m: m.order)


def user_of(drv: Any, source: str) -> str:
    rows = store.query(drv, "MATCH (m:Memory {source: $s}) RETURN DISTINCT m.user_id AS u", s=source)
    users = [r["u"] for r in rows if r["u"]]
    if len(users) > 1:
        raise ValueError(f"{source} holds {len(users)} users; pass user_id")
    return users[0] if users else ""


# =============================================================================================
# Candidate generation: for each memory, earlier memories it might relate to
# =============================================================================================

#: ``{new memory id: {earlier memory id: score}}``. Scores are generator-specific (1.0, a ratio, a cosine).
Candidates = dict[str, dict[str, float]]


def normalise_aspect(aspect: str) -> str:
    s = re.sub(r"[_\-/]", " ", aspect.casefold())
    s = re.sub(r"[^\w\s$%.]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def _earlier(mems: Sequence[Mem]) -> Iterable[tuple[Mem, list[Mem]]]:
    """Each memory with the memories strictly before it."""
    ordered = sorted(mems, key=lambda m: m.order)
    for i, m in enumerate(ordered):
        yield m, [o for o in ordered[:i] if o.before(m)]


def exact_aspect(mems: Sequence[Mem], *, new: Iterable[str] | None = None) -> Candidates:
    """Earlier memories whose normalised ``aspect`` is identical."""
    want = set(new) if new is not None else None
    out: Candidates = {}
    for m, prior in _earlier(mems):
        if want is not None and m.id not in want:
            continue
        key = normalise_aspect(m.aspect)
        hits = {o.id: 1.0 for o in prior if key and normalise_aspect(o.aspect) == key}
        if hits:
            out[m.id] = hits
    return out


def fuzzy_aspect(mems: Sequence[Mem], *, cutoff: float = 0.8, new: Iterable[str] | None = None,
                 scorer: str = "token_set") -> Candidates:
    """Earlier memories whose ``aspect`` is a near match (rapidfuzz, 0–1)."""
    from rapidfuzz import fuzz

    fn = {"token_set": fuzz.token_set_ratio, "ratio": fuzz.ratio, "partial": fuzz.partial_ratio,
          "token_sort": fuzz.token_sort_ratio}[scorer]
    want = set(new) if new is not None else None
    out: Candidates = {}
    for m, prior in _earlier(mems):
        if want is not None and m.id not in want:
            continue
        a = normalise_aspect(m.aspect)
        hits = {}
        for o in prior:
            b = normalise_aspect(o.aspect)
            if a and b:
                s = fn(a, b) / 100.0
                if s >= cutoff:
                    hits[o.id] = s
        if hits:
            out[m.id] = hits
    return out


def shared_entity(mems: Sequence[Mem], *, max_degree: int | None = None, new: Iterable[str] | None = None) -> Candidates:
    """Earlier memories ``ABOUT`` at least one of the same (resolved) entities.

    ``max_degree`` ignores entities that more than that many memories are about (hubs such as
    the user's main project). The score is the number of shared entities.
    """
    degree = Counter(e for m in mems for e in set(m.entities))
    keep = (lambda e: degree[e] <= max_degree) if max_degree else (lambda e: True)  # noqa: E731
    want = set(new) if new is not None else None
    out: Candidates = {}
    for m, prior in _earlier(mems):
        if want is not None and m.id not in want:
            continue
        mine = {e for e in m.entities if keep(e)}
        hits = {o.id: float(len(mine & set(o.entities))) for o in prior if mine & set(o.entities)}
        if hits:
            out[m.id] = hits
    return out


VECTOR_QUERY = """CYPHER 25
UNWIND $ids AS id
MATCH (m:Memory) WHERE elementId(m) = id AND m.embedding IS NOT NULL
CALL (m) {
  MATCH (c:Memory)
  SEARCH c IN (VECTOR INDEX memory_embedding FOR m.embedding
               WHERE c.source = $source AND c.user_id = $user_id %s LIMIT $limit) SCORE AS score
  RETURN c, score
}
WITH m, c, score WHERE c <> m
RETURN elementId(m) AS new, elementId(c) AS old, score"""


def vector_search(drv: Any, source: str, user_id: str, ids: Sequence[str], *, limit: int = 24,
                  current_only: bool = False) -> list[dict[str, Any]]:
    """Nearest memories by statement embedding, filtered *inside* the index.

    ``memory_embedding`` declares ``user_id``, ``source``, ``kind`` and ``current`` as filterable
    properties (``store.setup``), so the ``WHERE`` runs in the index and another user's memories
    are never returned. Neo4j's score is ``(1 + cos) / 2``; the cosine is returned.
    """
    q = VECTOR_QUERY % ("AND c.current = true" if current_only else "")
    rows: list[dict[str, Any]] = []
    for i in range(0, len(ids), 200):
        rows += store.query(drv, q, ids=list(ids[i:i + 200]), source=source, user_id=user_id, limit=limit)
    return [{"new": r["new"], "old": r["old"], "cosine": 2 * r["score"] - 1} for r in rows]


def vector_candidates(drv: Any, source: str, mems: Sequence[Mem], *, k: int = 6, user_id: str | None = None,
                      min_cosine: float | None = None, current_only: bool = False, limit: int | None = None,
                      new: Iterable[str] | None = None) -> Candidates:
    """The ``k`` most similar *earlier* memories of each memory, by ``SEARCH`` on ``memory_embedding``.

    The index cannot filter on conversation order, so ``limit`` neighbours (default ``max(100, 10k)``)
    are fetched and the later or simultaneous ones dropped before taking ``k``. Notebook 23 §3: with
    24, 24% of memories got a different top-6 than an exact search; with 300, under 1%. ``current_only`` adds
    ``c.current = true`` to the in-index filter.
    """
    by_id = {m.id: m for m in mems}
    want = [m.id for m in mems] if new is None else [i for i in new if i in by_id]
    user_id = user_id if user_id is not None else user_of(drv, source)
    rows = vector_search(drv, source, user_id, want, limit=limit or max(100, 10 * k), current_only=current_only)
    near: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for r in rows:
        a, b = by_id.get(r["new"]), by_id.get(r["old"])
        if a is None or b is None or not b.before(a):
            continue
        if current_only and not b.current:  # the index may lag a write made moments ago
            continue
        if min_cosine is not None and r["cosine"] < min_cosine:
            continue
        near[a.id].append((r["cosine"], b.key, b.id))
    return {a: {b: c for c, _, b in sorted(v, key=lambda x: (-x[0], x[1]))[:k]} for a, v in near.items() if v}


def exact_cosines(mems: Sequence[Mem], embeddings: Mapping[str, Sequence[float]], *, k: int = 6,
                  new: Iterable[str] | None = None, current_only: bool = False) -> Candidates:
    """The same as :func:`vector_candidates`, computed exactly in numpy over one user's memories.

    Deterministic (ties break on the memory key, not the element id), so a namespaced copy and the
    canonical partition get the same candidates and the same cached judge prompts. ``current_only``
    keeps only earlier memories that are still current.
    """
    import numpy as np

    ordered = sorted((m for m in mems if m.id in embeddings), key=lambda m: m.order)
    if not ordered:
        return {}
    mat = np.asarray([embeddings[m.id] for m in ordered], dtype=float)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    sims = mat @ mat.T
    want = set(new) if new is not None else None
    out: Candidates = {}
    for i, m in enumerate(ordered):
        if want is not None and m.id not in want:
            continue
        prior = [(float(sims[i, j]), o.key, o.id) for j, o in enumerate(ordered[:i])
                 if o.before(m) and (o.current or not current_only)]
        if prior:
            out[m.id] = {b: c for c, _, b in sorted(prior, key=lambda x: (-x[0], x[1]))[:k]}
    return out


def union(*cands: Candidates, cap: int | None = None, rank: Candidates | None = None,
          keys: Mapping[str, str] | None = None) -> Candidates:
    """Every candidate any generator proposed. ``cap`` keeps the best ``cap`` per memory, ranked by
    ``rank`` (e.g. the cosines) where it has a score, then by how many generators agree."""
    votes: dict[str, Counter] = defaultdict(Counter)
    for c in cands:
        for a, olds in c.items():
            for b in olds:
                votes[a][b] += 1
    out: Candidates = {}
    for a, olds in votes.items():
        ranked = sorted(olds, key=lambda b: (-(rank or {}).get(a, {}).get(b, -1.0), -olds[b], (keys or {}).get(b, b)))
        if cap:
            ranked = ranked[:cap]
        out[a] = {b: float(olds[b]) for b in ranked}
    return out


def pair_set(cands: Candidates) -> set[tuple[str, str]]:
    return {(a, b) for a, olds in cands.items() for b in olds}


# =============================================================================================
# The judge
# =============================================================================================


class PairRelation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    candidate: str = Field(description="The earlier memory's key, e.g. 'E2'")
    relation: Literal["supersedes", "contradicts", "reinforces", "refines"]
    reason: str = Field(description="Under 15 words")


class Judgment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    relations: list[PairRelation] = Field(description="Only the earlier memories that are related to the NEW one; "
                                                      "leave unrelated ones out")


JUDGE_SYSTEM = """You maintain a personal assistant's long-term memory about one user. Memories were extracted from the user's own messages, in order; each is dated by when the user said it.

You get one NEW memory and a numbered list of EARLIER memories (E1, E2, ...). For each earlier memory that is related to the new one, say how the NEW memory relates to it:
- supersedes: the new memory replaces the earlier one as the current value of the same thing: a changed value, amount, date, time, plan, schedule, status, progress or preference, or a correction. After the new memory, the earlier one is no longer true now (it was true when said).
- contradicts: both cannot be true, and the new memory is not a change over time: typically the user denies a past event or experience they described earlier ("I've never been to Lisbon" after "I spent a week in Lisbon with my sister"). Past events cannot change, so a later denial is a contradiction to clarify, not an update.
- reinforces: the new memory restates or confirms the same information, with the same value.
- refines: the new memory adds detail to the earlier one, which stays true.
Leave out earlier memories about different things, and ones that can both be true at the same time (two different budgets, two separate events, a plan and an unrelated fact). When unsure, leave it out."""


def _is_cache_miss(e: BaseException) -> bool:
    from kgx import glm

    return isinstance(e, glm.CacheMiss) or isinstance(e.__cause__, glm.CacheMiss) or isinstance(e.__context__, glm.CacheMiss)


def render_memory(m: Mem) -> str:
    """One memory as the judge sees it: kind, the date it was said, statement, aspect = value."""
    dated = f"said {m.observed_at}" if m.observed_at else "undated"
    if m.valid_from and m.valid_from != m.observed_at:
        dated += f", valid from {m.valid_from}"
    if m.valid_until:
        dated += f", valid until {m.valid_until}"
    extra = f"  [{m.aspect} = {m.value}]" if m.aspect or m.value else ""
    cert = f", {m.certainty}" if m.certainty and m.certainty != "stated" else ""
    return f"({m.kind}{cert}; {dated}) {m.statement}{extra}"


def judge_prompt(new: Mem, olds: Sequence[Mem]) -> list[dict[str, str]]:
    body = "\n".join(f"[E{i}] {render_memory(o)}" for i, o in enumerate(olds, 1))
    user = f"EARLIER MEMORIES:\n{body}\n\nNEW MEMORY:\n{render_memory(new)}"
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


async def judge(llm: Any, new: Mem, olds: Sequence[Mem]) -> tuple[dict[str, tuple[str, str]], dict[str, Any]]:
    """The relation of ``new`` to each of ``olds`` (earlier memories, in conversation order).

    Returns ``{old id: (relation, reason)}`` for the related ones (everything else is unrelated) and
    the call's token usage. A failed call relates nothing: an empty dict and ``{"error": ...}``.
    """
    if not olds:
        return {}, {}
    try:
        response = await llm.ainvoke(judge_prompt(new, olds), response_format=Judgment)
        parsed = Judgment.model_validate_json(response.content)
    except Exception as e:  # noqa: BLE001 — a failed judgment is not a supersession
        if _is_cache_miss(e):
            raise  # offline and not cached: a replay must not quietly decide "unrelated"
        return {}, {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    usage = response.usage.model_dump() if getattr(response, "usage", None) else {}
    out: dict[str, tuple[str, str]] = {}
    for r in parsed.relations:
        m = re.fullmatch(r"\[?E?(\d+)\]?", r.candidate.strip())
        if m and 1 <= int(m.group(1)) <= len(olds):
            out[olds[int(m.group(1)) - 1].id] = (r.relation, r.reason)
    return out, usage


class AuditVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["correct", "wrong"] = Field(
        description="correct: after the NEW memory, the OLD one no longer describes the present; wrong: it still does, "
        "or the two are about different things")
    actual: Literal["supersedes", "contradicts", "reinforces", "refines", "unrelated"] = Field(
        description="What the NEW memory actually is to the OLD one")
    reason: str = Field(description="Under 20 words")


AUDIT_SYSTEM = """You audit an assistant's long-term memory about one user. The memory system decided that a NEW memory supersedes an OLD one, and marked the OLD one as no longer current. Both were extracted from the user's own messages; each is dated by when the user said it.

Decide whether that is correct.
- correct: the NEW memory reports a changed value, plan, schedule, status or preference for the same thing, or corrects the OLD one, so that after the NEW memory the OLD one no longer describes the present.
- wrong: the OLD memory is still true and current after the NEW one: they are about different things, the NEW one restates or adds detail to the OLD one, or the NEW one denies a past event the OLD one described (a contradiction to clarify, not an update).
Then say what the NEW memory actually is to the OLD one: supersedes, contradicts, reinforces, refines or unrelated."""


async def audit_supersession(llm: Any, old: Mem, new: Mem) -> AuditVerdict:
    """Is ``new`` superseding ``old`` right? A second model's verdict, for measuring false supersession."""
    user = f"OLD MEMORY:\n{render_memory(old)}\n\nNEW MEMORY:\n{render_memory(new)}"
    response = await llm.ainvoke([{"role": "system", "content": AUDIT_SYSTEM}, {"role": "user", "content": user}],
                                 response_format=AuditVerdict)
    return AuditVerdict.model_validate_json(response.content)


class Verification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    attribute: str = Field(description="The one attribute both memories give a value for, e.g. 'weekly piano lesson day'; "
                                       "'' if they do not share one")
    old_value: str
    new_value: str
    relation: Literal["supersedes", "reinforces", "refines", "unrelated"]


VERIFY_SYSTEM = """Two memories about one user, extracted from the user's messages and dated by when they were said. A first pass decided that the NEW memory supersedes the OLD one. Check that decision strictly.

First name the one attribute both memories give a value for (for example "weekly piano lesson day", "apartment lease end date", "marathon training pace", "book club members"), with the OLD and NEW values. If they do not give values for the same attribute of the same thing, the attribute is "".
Then decide:
- supersedes: same attribute of the same thing, and the NEW value replaces the OLD one (a change, a correction, or a decision that settles what the OLD memory left open), so the OLD memory no longer describes the present.
- reinforces: same attribute, same value.
- refines: the NEW memory adds detail to the OLD one, which stays true.
- unrelated: different attributes or different things, even when the topic is shared; both can be true at once."""


async def verify_supersession(llm: Any, old: Mem, new: Mem) -> tuple["Verification | None", dict[str, Any]]:
    """Second opinion on one ``supersedes`` verdict. ``(None, {"error": ...})`` when the call fails."""
    user = f"OLD MEMORY:\n{render_memory(old)}\n\nNEW MEMORY:\n{render_memory(new)}"
    try:
        response = await llm.ainvoke([{"role": "system", "content": VERIFY_SYSTEM}, {"role": "user", "content": user}],
                                     response_format=Verification)
        v = Verification.model_validate_json(response.content)
    except Exception as e:  # noqa: BLE001
        if _is_cache_miss(e):
            raise
        return None, {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    return v, (response.usage.model_dump() if getattr(response, "usage", None) else {})


AUDIT_CONTRADICTION_SYSTEM = """You audit an assistant's long-term memory about one user. The memory system decided that a NEW memory CONTRADICTS an OLD one: both cannot be true, and the new one is not simply a change over time, so both are kept and flagged for the assistant to clarify. Both were extracted from the user's own messages; each is dated by when the user said it.

Decide whether that is correct.
- correct: the two memories cannot both be true (for example the user denies an experience they described earlier).
- wrong: they can both be true, or the NEW memory is an ordinary change of value (an update), a restatement, or more detail.
Then say what the NEW memory actually is to the OLD one: supersedes, contradicts, reinforces, refines or unrelated."""


class ContradictionVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["correct", "wrong"] = Field(description="correct: the two cannot both be true; wrong: they can")
    actual: Literal["supersedes", "contradicts", "reinforces", "refines", "unrelated"]
    reason: str = Field(description="Under 20 words")


async def audit_contradiction(llm: Any, old: Mem, new: Mem) -> ContradictionVerdict:
    """Is flagging ``new`` as contradicting ``old`` right? The auditor's verdict on a CONTRADICTS edge."""
    user = f"OLD MEMORY:\n{render_memory(old)}\n\nNEW MEMORY:\n{render_memory(new)}"
    response = await llm.ainvoke([{"role": "system", "content": AUDIT_CONTRADICTION_SYSTEM}, {"role": "user", "content": user}],
                                 response_format=ContradictionVerdict)
    return ContradictionVerdict.model_validate_json(response.content)


def usage_usd(model: str, usage: Mapping[str, Any]) -> float:
    from kgx import glm

    prompt = int(usage.get("request_tokens") or usage.get("prompt_tokens") or 0)
    completion = int(usage.get("response_tokens") or usage.get("completion_tokens") or 0)
    return glm.cost_usd(model, prompt, 0, completion) if (prompt or completion) else 0.0


# =============================================================================================
# Decisions → graph
# =============================================================================================


@dataclass
class Decision:
    new: str  # elementId of the later memory
    old: str  # elementId of the earlier memory
    relation: str
    method: str
    reason: str = ""
    score: float | None = None


def end_of_validity(old: Mem, new: Mem) -> str:
    """When ``old`` stopped being true: the new memory's ``valid_from`` if it is an ISO date not before
    the old one's, else the date the agent learned of the change (``observed_at``)."""
    vf = new.valid_from if _ISO_DATE.match(new.valid_from or "") else ""
    old_vf = old.valid_from if _ISO_DATE.match(old.valid_from or "") else ""
    if vf and (not old_vf or vf >= old_vf):
        return vf
    return new.observed_at


def plan_updates(mems: Sequence[Mem], decisions: Sequence[Decision]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Edges to write and node updates, applied in conversation order of the new memory.

    Each related pair becomes one edge ``(new)-[:TYPE]->(old)``. A ``supersedes`` decision closes the
    old memory if it is still current: ``current=false``, ``valid_until`` (:func:`end_of_validity`),
    ``superseded_at`` (the new memory's ``observed_at``: the transaction time) and ``superseded_by``.
    A memory already closed by an earlier superseder keeps that first closing. ``contradicts``,
    ``reinforces`` and ``refines`` leave both memories current. Pure: nothing is written.
    """
    by_id = {m.id: m for m in mems}
    current = {m.id: m.current for m in mems}
    edges, updates = [], []
    seen: set[tuple[str, str, str]] = set()
    for d in sorted(decisions, key=lambda d: (by_id[d.new].order, by_id[d.old].order, d.relation)):
        if d.relation not in EDGE_TYPES:
            continue
        new, old = by_id[d.new], by_id[d.old]
        if not old.before(new) or (d.new, d.old, d.relation) in seen:
            continue
        seen.add((d.new, d.old, d.relation))
        edges.append({"new": d.new, "old": d.old, "type": EDGE_TYPES[d.relation], "method": d.method,
                      "reason": d.reason, "at": new.observed_at, "score": d.score})
        if d.relation == "supersedes" and current[d.old]:
            current[d.old] = False
            updates.append({"id": d.old, "valid_until": end_of_validity(old, new), "superseded_at": new.observed_at,
                            "superseded_by": new.key})
    return edges, updates


def apply_decisions(drv: Any, source: str, mems: Sequence[Mem], decisions: Sequence[Decision]) -> dict[str, int]:
    """Write :func:`plan_updates` to the graph, and update the in-memory ``mems`` to match."""
    edges, updates = plan_updates(mems, decisions)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in edges:
        by_type[e["type"]].append(e)
    for rtype, rows in by_type.items():
        drv.execute_query(f"""
            UNWIND $rows AS row
            MATCH (n:Memory) WHERE elementId(n) = row.new
            MATCH (o:Memory) WHERE elementId(o) = row.old
            MERGE (n)-[r:{rtype}]->(o)
            SET r.method = row.method, r.reason = row.reason, r.at = row.at, r.score = row.score, r.source = $source,
                r.version = $version""",
                          rows=rows, source=source, version=VERSION)
    if updates:
        drv.execute_query("""
            UNWIND $rows AS row
            MATCH (o:Memory) WHERE elementId(o) = row.id
            SET o.extracted_valid_until = coalesce(o.extracted_valid_until, o.valid_until),
                o.current = false, o.valid_until = row.valid_until,
                o.superseded_at = row.superseded_at, o.superseded_by = row.superseded_by""", rows=updates)
    by_id = {m.id: m for m in mems}
    for u in updates:
        by_id[u["id"]].current = False
        by_id[u["id"]].valid_until = u["valid_until"]
    return {"edges": len(edges), "closed": len(updates), **{t: len(r) for t, r in by_type.items()}}


def reset(drv: Any, source: str, *, keep_run: bool = False) -> dict[str, int]:
    """Undo this module on a partition: drop every temporal edge between its memories, make every memory current
    again (restoring the extracted ``valid_until``), and delete its ``TemporalRun`` unless ``keep_run``."""
    rels = store.query(drv, f"""
        MATCH (:Memory {{source: $s}})-[r:{'|'.join(EDGE_TYPES.values())}]->(:Memory)
        DELETE r RETURN count(r) AS n""", s=source)[0]["n"]
    nodes = store.query(drv, """
        MATCH (m:Memory {source: $s})
        WHERE m.current = false OR m.temporal_checked IS NOT NULL OR m.extracted_valid_until IS NOT NULL
        SET m.current = true, m.valid_until = coalesce(m.extracted_valid_until, m.valid_until)
        REMOVE m.extracted_valid_until, m.superseded_at, m.superseded_by, m.temporal_checked
        RETURN count(m) AS n""", s=source)[0]["n"]
    if not keep_run:
        drv.execute_query(f"MATCH (r:{TEMPORAL_RUN} {{source: $s}}) DELETE r", s=source)
    return {"edges_deleted": rels, "memories_reset": nodes}


TEMPORAL_LOCK = "TemporalLock"


def acquire_lock(drv: Any, source: str, owner: str, *, stale_s: int = 3600) -> bool:
    """Claim the partition for one writer. Two processes running the resolver on one partition at once interleave
    their resets and writes (notebook 23: a concurrent ``ensure_temporal`` left extra edges and wrong ``current``
    flags). A uniqueness constraint makes the ``MERGE`` atomic; a lock older than ``stale_s`` is taken over."""
    drv.execute_query(f"CREATE CONSTRAINT temporal_lock_source IF NOT EXISTS FOR (l:{TEMPORAL_LOCK}) REQUIRE l.source IS UNIQUE")
    rows = store.query(drv, f"""
        MERGE (l:{TEMPORAL_LOCK} {{source: $s}})
        ON CREATE SET l.owner = $o, l.at = datetime()
        WITH l
        CALL (l) {{
          WITH l WHERE l.owner <> $o AND l.at < datetime() - duration({{seconds: $stale}})
          SET l.owner = $o, l.at = datetime()
        }}
        RETURN l.owner = $o AS mine""", s=source, o=owner, stale=stale_s)
    return bool(rows and rows[0]["mine"])


def release_lock(drv: Any, source: str, owner: str) -> None:
    drv.execute_query(f"MATCH (l:{TEMPORAL_LOCK} {{source: $s, owner: $o}}) DELETE l", s=source, o=owner)


def edge_counts(drv: Any, source: str) -> dict[str, int]:
    rows = store.query(drv, f"""
        MATCH (:Memory {{source: $s}})-[r:{'|'.join(EDGE_TYPES.values())}]->(:Memory)
        RETURN type(r) AS t, count(r) AS n""", s=source)
    out = {t: 0 for t in EDGE_TYPES.values()}
    out.update({r["t"]: r["n"] for r in rows})
    return out


# =============================================================================================
# Baselines
# =============================================================================================


def latest_wins(mems: Sequence[Mem], cands: Candidates, *, threshold: float | None = None, method: str = "latest-wins") -> list[Decision]:
    """Every candidate scoring at least ``threshold`` is superseded by the later memory. No LLM."""
    out = []
    for new, olds in cands.items():
        for old, s in olds.items():
            if threshold is None or s >= threshold:
                out.append(Decision(new, old, "supersedes", method, score=s))
    return out


# =============================================================================================
# The resolver: a graphrag Component
# =============================================================================================


class TemporalStats(DataModel):
    source: str
    memories: int = 0
    processed: int = 0
    runs: int = 0
    candidate_pairs: int = 0
    judged_memories: int = 0
    supersedes: int = 0
    contradicts: int = 0
    reinforces: int = 0
    refines: int = 0
    closed: int = 0
    current_before: int = 0
    current_after: int = 0
    llm_calls: int = 0
    llm_errors: int = 0
    usd: float = 0.0
    seconds: float = 0.0


class SupersessionResolver(Component):
    """Relate each memory to the earlier memories of its user, and write the result.

    For a partition (``run(source)``) or the memories one write produced (``memory_ids``), in
    conversation order, one session at a time:

    1. **Candidates** for each new memory: its ``k`` nearest *current, earlier* memories by
       statement embedding, plus current earlier memories whose aspect is a fuzzy match
       (``fuzzy_cutoff``; ``None`` turns it off), at most ``max_candidates`` in all. ``search``
       picks how the neighbours are found: ``"exact"`` (default) scans the user's embeddings in
       numpy; ``"index"`` uses ``SEARCH`` on ``memory_embedding`` with ``WHERE source, user_id,
       current`` in the index. Notebook 23 §7: the index's approximate neighbours differ between
       two builds of the same partition, which changes judge prompts and so defeats the cache;
       one user's memories are a few hundred vectors, which an exact scan handles in milliseconds.
    2. **Judge**: one strict-JSON call per new memory with candidates (``llm``), returning
       ``supersedes`` / ``contradicts`` / ``reinforces`` / ``refines`` for the related ones.
       ``llm=None`` with ``threshold`` set runs the latest-wins-on-similarity baseline instead.
    3. **Verify** (``verifier``, optional): every ``supersedes`` verdict is re-checked in its own
       call, which must name the one attribute both memories give a value for; a pair that fails
       is downgraded to what the verifier says it is (or dropped when unrelated).
    4. **Write**, in order: an edge per related pair; a superseded memory gets ``current=false``,
       ``valid_until``, ``superseded_at``. Contradicted memories stay current, linked.
    5. Every processed memory gets ``temporal_checked``, so a re-run skips it (idempotent);
       ``memory_ids`` processes exactly those.

    Sessions are processed in order because supersession is order-dependent: a memory made
    non-current by session 3 is not a candidate for session 4.
    """

    def __init__(self, driver: Any, llm: Any = None, *, verifier: Any = None, k: int = 6,
                 fuzzy_cutoff: float | None = 0.8, max_candidates: int = 8, current_only: bool = True,
                 threshold: float | None = None, search: Literal["exact", "index"] = "exact",
                 concurrency: int = 8, method: str | None = None) -> None:
        self.driver = driver
        self.llm, self.verifier = llm, verifier
        self.k, self.fuzzy_cutoff, self.max_candidates = k, fuzzy_cutoff, max_candidates
        self.current_only, self.threshold, self.concurrency = current_only, threshold, concurrency
        self.search = search
        model = getattr(llm, "model_name", None)
        if method is None:
            method = f"llm:{model}" if llm is not None else f"latest-wins:cos>={threshold}"
            if verifier is not None:
                method += f"+verify:{getattr(verifier, 'model_name', '?')}"
        self.method = method
        self.pairs: list[dict[str, Any]] = []  # every (new, candidate) the judge saw, with its verdict
        self.verified: list[dict[str, Any]] = []  # every supersedes verdict the verifier re-checked
        self.decisions: list[Decision] = []
        self.usage: dict[str, float] = {"calls": 0, "prompt": 0, "completion": 0, "usd": 0.0, "errors": 0}
        self._emb: dict[str, list[float]] | None = None
        self.errored: set[str] = set()  # new memories whose judge or verifier call failed: not applied, not stamped

    def _account(self, llm: Any, usage: Mapping[str, Any]) -> None:
        self.usage["calls"] += 1
        if "error" in usage:
            self.usage["errors"] += 1
            return
        self.usage["prompt"] += int(usage.get("request_tokens") or usage.get("prompt_tokens") or 0)
        self.usage["completion"] += int(usage.get("response_tokens") or usage.get("completion_tokens") or 0)
        self.usage["usd"] += usage_usd(getattr(llm, "model_name", ""), usage)

    def neighbours(self, source: str, mems: Sequence[Mem], new: Sequence[str], user_id: str) -> Candidates:
        if self.search == "index":
            return vector_candidates(self.driver, source, mems, k=self.k, user_id=user_id,
                                     current_only=self.current_only, new=new)
        if self._emb is None:
            self._emb = {r["id"]: r["v"] for r in store.query(
                self.driver, "MATCH (m:Memory {source: $s}) WHERE m.embedding IS NOT NULL "
                             "RETURN elementId(m) AS id, m.embedding AS v", s=source)}
        return exact_cosines(mems, self._emb, k=self.k, new=new, current_only=self.current_only)

    def candidates(self, source: str, mems: Sequence[Mem], new: Sequence[str], user_id: str) -> Candidates:
        vec = self.neighbours(source, mems, new, user_id)
        if self.fuzzy_cutoff is None:
            return vec
        alive = [m for m in mems if m.current or m.id in set(new)] if self.current_only else list(mems)
        fz = fuzzy_aspect(alive, cutoff=self.fuzzy_cutoff, new=new)
        return union(vec, fz, cap=self.max_candidates, rank=vec, keys={m.id: m.key for m in mems})

    async def _judge_all(self, by_id: dict[str, Mem], cands: Candidates) -> list[Decision]:
        sem = asyncio.Semaphore(self.concurrency)
        out: list[Decision] = []

        async def one(new_id: str) -> None:
            new = by_id[new_id]
            olds = sorted((by_id[o] for o in cands[new_id]), key=lambda m: m.order)
            async with sem:
                rel, usage = await judge(self.llm, new, olds)
            self._account(self.llm, usage)
            if "error" in usage:
                self.errored.add(new.id)
                return
            for o in olds:
                r, why = rel.get(o.id, ("unrelated", ""))
                self.pairs.append({"new": new.id, "old": o.id, "relation": r, "reason": why})
                if r != "unrelated":
                    out.append(Decision(new.id, o.id, r, self.method, reason=why))

        await asyncio.gather(*(one(n) for n in sorted(cands, key=lambda i: by_id[i].order)))
        return out

    async def _verify_all(self, by_id: dict[str, Mem], decisions: list[Decision]) -> list[Decision]:
        sem = asyncio.Semaphore(self.concurrency)

        async def one(d: Decision) -> Decision | None:
            if d.relation != "supersedes":
                return d
            async with sem:
                v, usage = await verify_supersession(self.verifier, by_id[d.old], by_id[d.new])
            self._account(self.verifier, usage)
            self.verified.append({"new": d.new, "old": d.old, "relation": v.relation if v else "error",
                                  "attribute": v.attribute if v else "", "reason": d.reason})
            if v is None:  # a failed verification is retried on the next run, not guessed
                self.errored.add(d.new)
                return None
            if v.relation == "supersedes":
                return d
            if v.relation == "unrelated":
                return None
            return Decision(d.new, d.old, v.relation, d.method, reason=f"{d.reason} [verifier: {v.relation}]")

        return [d for d in await asyncio.gather(*(one(d) for d in decisions)) if d is not None]

    async def run(self, source: str, memory_ids: Optional[list[str]] = None) -> TemporalStats:  # type: ignore[override]
        started = time.perf_counter()
        mems = read_memories(self.driver, source)
        by_id = {m.id: m for m in mems}
        user_id = user_of(self.driver, source)
        stats = TemporalStats(source=source, memories=len(mems), current_before=sum(m.current for m in mems))
        wanted = set(memory_ids) if memory_ids is not None else None
        todo = [m for m in mems if (m.id in wanted if wanted is not None else m.checked is None)]
        sessions: dict[str, list[Mem]] = defaultdict(list)
        for m in todo:
            sessions[m.session].append(m)
        for sid in sorted(sessions, key=lambda s: min(m.order for m in sessions[s])):
            group = [m.id for m in sorted(sessions[sid], key=lambda m: m.order)]
            if self.llm is not None:
                cands = self.candidates(source, mems, group, user_id)
                decisions = await self._judge_all(by_id, cands)
                if self.verifier is not None:
                    decisions = await self._verify_all(by_id, decisions)
                stats.judged_memories += len(cands)
            else:  # the baseline: latest wins on statement similarity
                cands = self.neighbours(source, mems, group, user_id)
                decisions = latest_wins(mems, cands, threshold=self.threshold, method=self.method)
            stats.candidate_pairs += sum(len(v) for v in cands.values())
            # a memory whose judgment failed contributes nothing and stays unstamped, so the next run retries it
            decisions = [d for d in decisions if d.new not in self.errored]
            done = [i for i in group if i not in self.errored]
            self.decisions += decisions
            res = apply_decisions(self.driver, source, mems, decisions)
            stats.closed += res["closed"]
            self.driver.execute_query("UNWIND $ids AS id MATCH (m:Memory) WHERE elementId(m) = id SET m.temporal_checked = $v",
                                      ids=done, v=VERSION)
            stats.runs += 1
            stats.processed += len(done)
        counts = Counter(d.relation for d in self.decisions)
        stats.supersedes, stats.contradicts = counts["supersedes"], counts["contradicts"]
        stats.reinforces, stats.refines = counts["reinforces"], counts["refines"]
        stats.current_after = sum(m.current for m in mems)
        stats.llm_calls, stats.llm_errors = int(self.usage["calls"]), int(self.usage["errors"])
        stats.usd = round(self.usage["usd"], 4)
        stats.seconds = round(time.perf_counter() - started, 2)
        return stats


# =============================================================================================
# Gold and scoring
# =============================================================================================


def load_gold(path: Path | None = None) -> dict[str, Any]:
    return json.loads((path or GOLD_PATH).read_text())


def resolve_ref(mems: Sequence[Mem], ref: Mapping[str, str]) -> Mem | None:
    """The memory a gold reference names: its evidence includes ``turn`` and its statement matches."""
    for m in mems:
        if ref["statement"] == m.statement and any(strip_ns(e) == ref["turn"] for e in m.evidence):
            return m
    return None


def _group(mems: Sequence[Mem], refs: Sequence[Mapping[str, str]]) -> list[Mem]:
    out = []
    for r in refs:
        m = resolve_ref(mems, r)
        if m is None:
            raise KeyError(f"gold memory not found: {r['turn']} {r['statement'][:60]!r}")
        out.append(m)
    return out


def edges_between(drv: Any, source: str) -> dict[tuple[str, str], set[str]]:
    """``{(new id, old id): {edge types}}`` for every temporal edge in the partition."""
    rows = store.query(drv, f"""
        MATCH (n:Memory {{source: $s}})-[r:{'|'.join(EDGE_TYPES.values())}]->(o:Memory)
        RETURN elementId(n) AS n, elementId(o) AS o, type(r) AS t""", s=source)
    out: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in rows:
        out[(r["n"], r["o"])].add(r["t"])
    return out


def score(drv: Any, gold: Mapping[str, Any], sources: Mapping[str, str]) -> dict[str, Any]:
    """Score the graph's current temporal state against the change gold.

    ``sources`` maps a gold partition (``beam:15``) to the partition holding it (``nb23/beam:15``).
    Returns per-item rows (``chains``, ``contradictions``, ``negatives``) and summary rates:

    * ``ku_accuracy`` — BEAM knowledge-update probes: every memory of the original value is not
      current, and the chain's latest value (the update, or a later update of it) is current.
    * ``chain_accuracy`` — every chain: only its final state is current.
    * ``pair_accuracy`` — consecutive states: the older one is closed.
    * ``resurrection`` — share of gold old-state memories still current.
    * ``contradiction_recall`` — genuine, scoreable contradiction pairs with a ``CONTRADICTS``
      edge between a first- and a second-statement memory (either direction).
    * ``contradiction_as_update`` — those pairs where a first-statement memory was closed by a
      second-statement memory (a contradiction treated as a change).
    * ``negative_superseded`` — must-not-supersede pairs that were superseded.
    """
    mems_by: dict[str, list[Mem]] = {}

    def mems(part: str) -> list[Mem]:
        if part not in mems_by:
            mems_by[part] = read_memories(drv, sources[part])
        return mems_by[part]

    edges_by: dict[str, dict[tuple[str, str], set[str]]] = {}

    def edges(part: str) -> dict[tuple[str, str], set[str]]:
        if part not in edges_by:
            edges_by[part] = edges_between(drv, sources[part])
        return edges_by[part]

    chains = []
    for c in gold.get("chains", []):
        if c["partition"] not in sources:
            continue
        ms = mems(c["partition"])
        states = [_group(ms, g) for g in c["states"]]
        final_ok = any(m.current for m in states[-1])
        olds = [m for g in states[:-1] for m in g]
        pairs = [all(not m.current for m in states[i]) for i in range(len(states) - 1)]
        chains.append({"id": c["id"], "partition": c["partition"], "benchmark": c.get("benchmark", ""),
                       "ku_probe": c.get("ku_probe", False), "final_current": final_ok,
                       "old_closed": sum(not m.current for m in olds), "old_total": len(olds),
                       "pairs_ok": sum(pairs), "pairs": len(pairs), "ok": final_ok and all(pairs)})
    contras = []
    for x in gold.get("contradictions", []):
        if x["partition"] not in sources or not x.get("first") or not x.get("second"):
            continue
        ms, es = mems(x["partition"]), edges(x["partition"])
        first, second = _group(ms, x["first"]), _group(ms, x["second"])
        linked = any("CONTRADICTS" in es.get((a.id, b.id), set()) | es.get((b.id, a.id), set()) for a in first for b in second)
        as_update = any("SUPERSEDES" in es.get((b.id, a.id), set()) for a in first for b in second)
        contras.append({"id": x["id"], "partition": x["partition"], "genuine": x.get("genuine", True), "linked": linked,
                        "as_update": as_update, "first_current": all(m.current for m in first)})
    negs = []
    for n in gold.get("negatives", []):
        if n["partition"] not in sources:
            continue
        ms, es = mems(n["partition"]), edges(n["partition"])
        a, b = _group(ms, [n["earlier"]])[0], _group(ms, [n["later"]])[0]
        negs.append({"id": n["id"], "partition": n["partition"], "relation": n["relation"],
                     "superseded": "SUPERSEDES" in es.get((b.id, a.id), set()), "earlier_current": a.current})
    ku = [c for c in chains if c["ku_probe"]]
    genuine = [x for x in contras if x["genuine"]]
    rate = lambda xs, f: (sum(f(x) for x in xs) / len(xs)) if xs else float("nan")  # noqa: E731
    summary = {
        "ku_accuracy": rate(ku, lambda c: c["ok"]), "ku_n": len(ku),
        "chain_accuracy": rate(chains, lambda c: c["ok"]), "chains": len(chains),
        "pair_accuracy": sum(c["pairs_ok"] for c in chains) / max(1, sum(c["pairs"] for c in chains)),
        "pairs": sum(c["pairs"] for c in chains),
        "resurrection": 1 - sum(c["old_closed"] for c in chains) / max(1, sum(c["old_total"] for c in chains)),
        "contradiction_recall": rate(genuine, lambda x: x["linked"]), "contradictions": len(genuine),
        "contradiction_as_update": rate(genuine, lambda x: x["as_update"]),
        "negative_superseded": rate(negs, lambda n: n["superseded"]), "negatives": len(negs),
    }
    return {"summary": summary, "chains": chains, "contradictions": contras, "negatives": negs}


def gold_pairs(gold: Mapping[str, Any], mems_by_partition: Mapping[str, Sequence[Mem]]) -> list[dict[str, Any]]:
    """Every consecutive (old state, new state) of every chain, plus contradiction pairs, as memory ids.

    For measuring candidate recall: a pair is *reachable* when some memory of the new state has
    some memory of the old state among its candidates.
    """
    out = []
    for c in gold.get("chains", []):
        ms = mems_by_partition.get(c["partition"])
        if ms is None:
            continue
        states = [_group(ms, g) for g in c["states"]]
        for i in range(len(states) - 1):
            out.append({"id": f"{c['id']}#{i + 1}", "partition": c["partition"], "kind": "update",
                        "old": [m.id for m in states[i]], "new": [m.id for m in states[i + 1]]})
    for x in gold.get("contradictions", []):
        ms = mems_by_partition.get(x["partition"])
        if ms is None or not x.get("first") or not x.get("second") or not x.get("genuine", True):
            continue
        out.append({"id": x["id"], "partition": x["partition"], "kind": "contradiction",
                    "old": [m.id for m in _group(ms, x["first"])], "new": [m.id for m in _group(ms, x["second"])]})
    return out


def candidate_recall(pairs: Sequence[Mapping[str, Any]], cands: Candidates) -> float:
    """Share of gold pairs where some new-state memory has some old-state memory as a candidate."""
    if not pairs:
        return float("nan")
    hit = sum(any(o in cands.get(n, {}) for n in p["new"] for o in p["old"]) for p in pairs)
    return hit / len(pairs)


# =============================================================================================
# The canonical graph
# =============================================================================================


def recommended(drv: Any, **kw: Any) -> SupersessionResolver:
    """The method notebook 23 recommends, configured as it was measured."""
    from kgx import glm

    return SupersessionResolver(drv, glm.llm("small"), verifier=glm.llm("small"), **kw)


def temporal_runs(drv: Any) -> list[dict[str, Any]]:
    return store.query(drv, f"MATCH (r:{TEMPORAL_RUN}) RETURN r {{.*}} AS run ORDER BY r.source")


def ensure_temporal(drv: Any, sources: Iterable[str] | None = None, *, force: bool = False) -> list[dict[str, Any]]:
    """Run the recommended resolver on each canonical partition once; afterwards a no-op.

    A run with LLM errors records no ``TemporalRun`` (its row says ``incomplete``); the memories whose judgment failed
    are left unstamped, so the next call retries just those. Offline cache misses raise.

    A ``(:TemporalRun {source, method, version})`` node records each run with its counts; a run
    with the current :data:`VERSION` is skipped unless ``force``. A partition holding a run of
    another version, or ``force``, is :func:`reset` first. LLM calls go through the ``kgx.glm`` cache under ``nb23.ensure.<source>``.

    Each partition is processed under a ``(:TemporalLock {source})`` (:func:`acquire_lock`), so two processes calling
    this at once do not interleave; the second waits and then finds the run recorded. A run whose written edge counts
    differ from what it decided raises instead of being recorded.
    """
    import uuid

    owner = uuid.uuid4().hex
    out = []
    for source in sources or TEMPORAL_PARTITIONS:
        done = store.query(drv, f"MATCH (r:{TEMPORAL_RUN} {{source: $s, version: $v}}) RETURN r {{.*}} AS r",
                           s=source, v=VERSION)
        if done and not force:
            out.append({**done[0]["r"], "skipped": True})
            continue
        waited = 0.0
        while not acquire_lock(drv, source, owner):  # another process is writing this partition: wait for it
            time.sleep(5)
            waited += 5
            if waited > 3600:
                raise TimeoutError(f"temporal lock on {source} held for over an hour")
        try:
            done = store.query(drv, f"MATCH (r:{TEMPORAL_RUN} {{source: $s, version: $v}}) RETURN r {{.*}} AS r",
                               s=source, v=VERSION)
            if done and not force:  # it finished while we waited
                out.append({**done[0]["r"], "skipped": True})
                continue
            out.append(_temporal_run(drv, source, force=force))
        finally:
            release_lock(drv, source, owner)
    return out


def _temporal_run(drv: Any, source: str, *, force: bool = False, keep_run: bool = False) -> dict[str, Any]:
    """One partition, under the lock: reset if needed, run the recommended resolver, check, record."""
    from kgx import glm
    from kgx.memory.build import _aclose, _run

    stale = store.query(drv, f"MATCH (r:{TEMPORAL_RUN} {{source: $s}}) RETURN count(r) AS n", s=source)[0]["n"]
    stale += store.query(drv, "MATCH (m:Memory {source: $s}) WHERE m.temporal_checked IS NOT NULL AND m.temporal_checked <> $v "
                              "RETURN count(m) AS n", s=source, v=VERSION)[0]["n"]
    if force or stale or keep_run:  # a run of another version, or a repair: undo everything first
        reset(drv, source, keep_run=keep_run)
    resolver = recommended(drv)

    async def go() -> TemporalStats:
        try:
            return await resolver.run(source)
        finally:
            await _aclose(resolver.llm)
            await _aclose(resolver.verifier)

    with glm.tag(f"nb23.ensure.{source}"):
        stats = _run(go())
    if stats.llm_errors:
        # no TemporalRun: the unstamped memories are retried by the next call
        return {"source": source, "version": VERSION, "skipped": False, "incomplete": True, **stats.model_dump()}
    written = edge_counts(drv, source)
    decided = {"SUPERSEDES": stats.supersedes, "CONTRADICTS": stats.contradicts, "REINFORCES": stats.reinforces,
               "REFINES": stats.refines}
    if written != decided:
        raise RuntimeError(f"{source}: edges written {written} differ from decided {decided}; not recording the run")
    row = {"version": VERSION, "method": resolver.method, **stats.model_dump(), **written}
    drv.execute_query(f"MERGE (r:{TEMPORAL_RUN} {{source: $s}}) SET r = $row, r.at = datetime()", s=source, row=row)
    return {**row, "skipped": False}


def repair_temporal(drv: Any, sources: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """Reset and re-apply the current version on partitions, under the lock, keeping each ``TemporalRun`` in place
    until it is overwritten (so readers never see a partition with no run). From the cache, this makes no calls."""
    import uuid

    owner = uuid.uuid4().hex
    out = []
    for source in sources or TEMPORAL_PARTITIONS:
        while not acquire_lock(drv, source, owner):
            time.sleep(5)
        try:
            out.append(_temporal_run(drv, source, keep_run=True))
        finally:
            release_lock(drv, source, owner)
    return out
