"""Context assembly for agent memory (notebook 27): from retrieved items to one budgeted, sectioned,
cited block of text to paste into a system prompt.

A retriever returns a ranked list. A prompt needs something else: a fixed token budget spent across
kinds of information, each kind once, in an order the model can read. Notebook 25 showed what a
per-record formatter cannot do: the same supersession chain rendered twice when both its memories are
retrieved, a topic summary repeated under 6 of 10 items, evidence turns that cost 3x the tokens.

=============================  ================================================================
piece                          what it does
=============================  ================================================================
:class:`ContextAssembler`      items (any retriever's, with this series' metadata) → sections:
                               Profile / Active decisions & commitments / Current facts / Evidence
                               excerpts / Topic context / Recent turns; one memory once, one
                               supersession chain once ("now Y; was X"), a ``CONTRADICTS`` pair as a
                               conflict to ask about, turns deduplicated; a token budget per section
                               with the unused remainder handed on; citations ``[m:<key>]`` /
                               ``[t:<turn id>]``; deterministic order
:class:`AssembledContext`      the result: ``render()``, ``tokens``, ``covers`` (turn ids the text
                               stands for), ``citations``, what was dropped
:func:`fetch_evidence`         the turns (and the assistant's replies) behind a list of memories
:func:`recent_turns`           the user's last turns
:class:`ContextRetriever`      a graphrag ``Retriever`` whose one item is the rendered context, so
                               ``GraphRAG`` (or a tool) can use the assembler unchanged
scoring                        :func:`covers_at_budgets`, :func:`recall_at_budgets`, :func:`fact_recall`,
                               :func:`bootstrap_ci`, :func:`paired_permutation_p`, :func:`sign_test_p`
=============================  ================================================================

Token counts are o200k (``kgx.bench.tokens``), the same as the harness in :mod:`kgx.memory.retrieval`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

import neo4j
from neo4j_graphrag.retrievers.base import Retriever
from neo4j_graphrag.types import RawSearchResult, RetrieverResultItem

from kgx.memory.retrieval import Scope
from kgx.memory.retrievers import cite_id, day, format_item

SECTIONS = ("profile", "commitments", "facts", "evidence", "topics", "recent")
TITLES = {
    "profile": "Profile",
    "commitments": "Active decisions & commitments",
    "facts": "Current facts",
    "evidence": "Evidence excerpts",
    "topics": "Topic context",
    "recent": "Recent turns",
}
#: Share of the budget each section may use in the first pass; what a section leaves unused is handed on
#: in :data:`REFILL_ORDER` in the second pass.
DEFAULT_SHARES = {"profile": 0.15, "commitments": 0.10, "facts": 0.40, "evidence": 0.20, "topics": 0.05, "recent": 0.10}
REFILL_ORDER = ("facts", "evidence", "commitments", "profile", "topics", "recent")
PROFILE_ORDER = {"instruction": 0, "preference": 1, "goal": 2}
COMMITMENT_KINDS = ("decision", "commitment")

PREAMBLE = ("What you remember about this user, from past conversations. Citations in brackets: [m:…] a memory, "
            "[t:…] a conversation turn. \"was\" marks a value a later conversation replaced; CONFLICT marks two "
            "statements that cannot both hold: ask the user which is right instead of choosing.")


def _tokens(text: str) -> int:
    from kgx.bench import tokens

    return tokens(text)


def as_meta(x: Any) -> dict[str, Any]:
    """A graphrag ``RetrieverResultItem`` or a dict → one flat dict: metadata plus ``content``."""
    if isinstance(x, RetrieverResultItem):
        return {**(x.metadata or {}), "content": x.content}
    return dict(x)


def _clip(text: str, max_chars: Optional[int]) -> str:
    text = " ".join(str(text or "").split())
    if max_chars and len(text) > max_chars:
        return text[:max_chars].rstrip() + " […]"
    return text


@dataclass
class Entry:
    """One candidate bullet in a section.

    ``claims`` are the memories (or turns, or topic labels) whose content the bullet shows. An entry is
    chosen only if none of its claims is already shown, so a memory appears once. ``conflicts`` are the
    memories it contradicts; their lines are rendered when the entry is chosen (:meth:`ContextAssembler.assemble`).
    """

    section: str
    lines: list[str]
    covers: list[str]
    cites: dict[str, dict[str, Any]]
    rank: int
    sort: tuple = ()
    claims: frozenset = frozenset()
    primary: Optional[str] = None
    statement: str = ""
    conflicts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.lines)


@dataclass
class AssembledContext:
    query: str
    budget: int
    sections: dict[str, list[Entry]]
    dropped: dict[str, int]
    preamble: str = PREAMBLE
    count_tokens: Callable[[str], int] = field(default=_tokens, repr=False)

    def render(self) -> str:
        """The context as text: a preamble, then one ``## <section>`` block per non-empty section."""
        parts = [self.preamble] if self.preamble else []
        for s in SECTIONS:
            entries = self.sections.get(s) or []
            if entries:
                parts.append(f"## {TITLES[s]}\n" + "\n".join(e.text for e in entries))
        return "\n\n".join(parts)

    @property
    def tokens(self) -> int:
        return self.count_tokens(self.render())

    @property
    def covers(self) -> set[str]:
        return {c for es in self.sections.values() for e in es for c in e.covers}

    @property
    def citations(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for es in self.sections.values():
            for e in es:
                out.update(e.cites)
        return out

    @property
    def shown(self) -> set[str]:
        """Every key (memory element id, turn id, ``topic:<label>``) whose content the context shows."""
        return {k for es in self.sections.values() for e in es for k in e.claims}

    def counts(self) -> dict[str, int]:
        return {s: len(self.sections.get(s) or []) for s in SECTIONS}


class ContextAssembler:
    """Budgeted, sectioned context from retrieved items.

    ``assemble(query, items, profile=, evidence=, recent=)``:

    * ``items`` (any retriever's, best first) fill **Current facts** (retrieved memories, whatever their
      kind), **Evidence excerpts** (turns) and **Topic context** (``TopicSummary`` items);
    * ``profile`` items (a :class:`~kgx.memory.retrievers.ProfileRetriever`'s) fill **Profile**
      (instructions, preferences, goals) and **Active decisions & commitments** (decisions, commitments);
      retrieved memories of those kinds are offered there too, after the standing ones;
    * ``evidence`` (from :func:`fetch_evidence`) adds turns to Evidence excerpts; ``recent`` fills
      **Recent turns**.

    **One memory once.** Every candidate entry lists the memories it shows (``claims``), and an entry is
    chosen only if none of them is already shown. So a memory can be offered in several sections, and it is
    shown in the first that has room for it; it vanishes only if every offer is cut. (Two earlier versions
    marked a memory as shown when its entry was *created*, so a budget cut in one section removed it from
    the others too; notebook 27 §4 and §5.) A superseded memory and the memory that replaced it collapse into
    one bullet, ``now: Y; was: X``; if that bullet cannot be shown, each memory is offered alone. A memory with
    a ``CONTRADICTS`` edge gets a ``CONFLICT`` line under its bullet, once per pair: with the other memory's
    statement if that memory is not shown elsewhere (which then counts as shown), or by citation if it is.
    Turns and topic labels appear once.

    The budget: each section may first use ``shares[section] × budget`` tokens (entries in rank order;
    an entry that does not fit is skipped, a smaller later one may still fit); then what is left of the
    budget goes to the remaining entries in :data:`REFILL_ORDER`. The rendered text, headers and preamble
    included, never exceeds ``budget`` tokens (with a budget too small for the preamble, the preamble goes
    too). Display order within a section is deterministic: profile by kind then rank, evidence and recent
    turns by time, everything else by rank.
    """

    def __init__(self, budget: int = 1500, *, shares: Optional[Mapping[str, float]] = None, evidence_chars: int = 300,
                 recent_chars: int = 240, preamble: str = PREAMBLE, count_tokens: Callable[[str], int] = _tokens,
                 conflicts: bool = True) -> None:
        self.budget, self.shares = int(budget), dict(shares or DEFAULT_SHARES)
        self.evidence_chars, self.recent_chars = evidence_chars, recent_chars
        self.preamble, self.count_tokens, self.conflicts = preamble, count_tokens, conflicts

    # ---- candidate entries (pure: no state shared between them)
    def _memory_entries(self, section: str, m: Mapping[str, Any], rank: int) -> list[Entry]:
        """The full bullet for a memory (with its supersession chain), then, if the full bullet shows other
        memories too, the memory alone as a fallback."""
        key = m.get("key")
        if not key:
            return []
        cite = m.get("cite") or cite_id("memory", key)
        statement = m.get("statement")
        conflicts = [c for c in (m.get("conflicts") or []) if c.get("key")] if self.conflicts else []
        if not statement:  # an item from a built-in retriever: its rendered content is all there is
            return [Entry(section, [f"- {_clip(m.get('content'), None)} [{cite}]"], list(m.get("covers") or []),
                          {cite: {"key": key, "type": "memory"}}, rank, claims=frozenset({key}), primary=key)]
        said = day(m.get("observed_at"))
        evidence = list(m.get("evidence") or [])
        cites = {cite: {"key": key, "type": "memory", "statement": statement}}
        newer = [x for x in (m.get("superseded_by") or []) if x.get("key")]
        older = [x for x in (m.get("supersedes") or []) if x.get("key")]

        def entry(line: str, covers: list[str], cites_: dict, claims: set) -> Entry:
            return Entry(section, [line], list(dict.fromkeys(c for c in covers if c)), dict(cites_), rank,
                         claims=frozenset(claims), primary=key, statement=statement, conflicts=conflicts)

        alone_line = (f"- earlier, since replaced: {statement} ({said}) [{cite}]" if newer
                      else f"- {statement} ({m.get('kind') or 'memory'}, {said}) [{cite}]")
        alone = entry(alone_line, evidence, cites, {key})
        if newer:
            n = newer[0]
            ncite = cite_id("memory", n["key"])
            line = f"- now: {n.get('statement', '')} ({day(n.get('observed_at'))}) [{ncite}]; was: {statement} ({said}) [{cite}]"
            full = entry(line, evidence + list(n.get("evidence") or []),
                         {**cites, ncite: {"key": n["key"], "type": "memory", "statement": n.get("statement")}}, {key, n["key"]})
            return [full, alone]
        if older:
            shown = older[:2]
            was = "; ".join(f"{o.get('statement', '')} ({day(o.get('observed_at'))}) [{cite_id('memory', o['key'])}]" for o in shown)
            full = entry(f"{alone_line}; was: {was}", evidence + [c for o in shown for c in (o.get("evidence") or [])],
                         {**cites, **{cite_id("memory", o["key"]): {"key": o["key"], "type": "memory", "statement": o.get("statement")}
                                      for o in shown}}, {key} | {o["key"] for o in shown})
            return [full, alone]
        return [alone]

    def _turn_entry(self, section: str, t: Mapping[str, Any], rank: int, max_chars: int) -> Optional[Entry]:
        key = t.get("key") or t.get("id")
        if not key:
            return None
        cite = f"t:{key}"
        line = f"- [{cite}] {day(t.get('ts'))} {t.get('role', '?')}: {_clip(t.get('text') or t.get('content'), max_chars)}"
        return Entry(section, [line], [key], {cite: {"key": key, "type": "message"}}, rank,
                     sort=(str(t.get("ts") or ""), t.get("position") or 0, key), claims=frozenset({key}))

    def entries(self, items: Sequence[Any], *, profile: Sequence[Any] = (), evidence: Sequence[Any] = (),
                recent: Sequence[Any] = ()) -> dict[str, list[Entry]]:
        """Every candidate entry per section, in priority (rank) order, before the budget. A memory or turn
        may be a candidate in several places; :meth:`assemble` shows it once."""
        out: dict[str, list[Entry]] = {s: [] for s in SECTIONS}
        items, profile = [as_meta(x) for x in items], [as_meta(x) for x in profile]
        for rank, x in enumerate(items):
            kind = x.get("type", "memory")
            if kind == "memory":
                out["facts"] += self._memory_entries("facts", x, rank)
            elif kind == "message":
                e = self._turn_entry("evidence", x, rank, self.evidence_chars)
                if e:
                    out["evidence"].append(e)
            elif kind == "topic":
                label = x.get("label") or x.get("key")
                cite = x.get("cite") or cite_id("topic", x.get("key", label))
                out["topics"].append(Entry("topics", [f"- {label}: {_clip(x.get('summary'), None)}"], [],
                                           {cite: {"key": x.get("key"), "type": "topic"}}, rank,
                                           claims=frozenset({f"topic:{label}"})))
        base = len(profile)
        standing = [(rank, x) for rank, x in enumerate(profile) if x.get("type", "memory") == "memory"]
        # Retrieved memories of profile kinds are offered to Profile / Commitments too, after the standing ones.
        offered = [(base + rank, x) for rank, x in enumerate(items)
                   if x.get("type", "memory") == "memory" and x.get("statement")
                   and (x.get("kind") in COMMITMENT_KINDS or x.get("kind") in PROFILE_ORDER)
                   and x.get("current") is not False]
        for rank, x in standing + offered:
            section = "commitments" if x.get("kind") in COMMITMENT_KINDS else "profile"
            for e in self._memory_entries(section, x, rank):
                e.sort = (PROFILE_ORDER.get(x.get("kind"), 9), rank) if section == "profile" else (rank,)
                out[section].append(e)
        for rank, x in enumerate(map(as_meta, evidence)):
            e = self._turn_entry("evidence", x, len(items) + rank, self.evidence_chars)
            if e:
                out["evidence"].append(e)
        for rank, x in enumerate(map(as_meta, recent)):
            e = self._turn_entry("recent", x, rank, self.recent_chars)
            if e:
                out["recent"].append(e)
        return out

    def _conflict_lines(self, e: Entry, shown: set[str], flagged: set[frozenset]) -> tuple[list[str], set[str], list[str], set[frozenset], dict]:
        """The CONFLICT lines entry ``e`` would add now, the memories they would show, the turns they cover,
        the pairs they flag and the citations they add."""
        lines, claims, covers, pairs, cites = [], set(), [], set(), {}
        for c in e.conflicts:
            pair = frozenset((e.primary, c["key"]))
            if pair in flagged or pair in pairs:
                continue
            pairs.add(pair)
            ccite = cite_id("memory", c["key"])
            if c["key"] in shown or c["key"] in e.claims or c["key"] in claims:
                lines.append(f"  CONFLICT, ask the user which holds: this contradicts [{ccite}] (shown in this context)")
            else:
                lines.append(f"  CONFLICT, ask the user which holds: this vs \"{c.get('statement', '')}\" "
                             f"({day(c.get('observed_at'))}) [{ccite}]")
                claims.add(c["key"])
                covers += list(c.get("evidence") or [])
                cites[ccite] = {"key": c["key"], "type": "memory", "statement": c.get("statement")}
        return lines, claims, covers, pairs, cites

    def assemble(self, query: str, items: Sequence[Any], *, profile: Sequence[Any] = (), evidence: Sequence[Any] = (),
                 recent: Sequence[Any] = ()) -> AssembledContext:
        cands = self.entries(items, profile=profile, evidence=evidence, recent=recent)
        tok = self.count_tokens
        fixed = tok(self.preamble) + 2 if self.preamble else 0
        header = {s: tok(f"## {TITLES[s]}") + 2 for s in SECTIONS}
        chosen: dict[str, list[Entry]] = {s: [] for s in SECTIONS}
        picked: set[int] = set()
        shown: set[str] = set()
        flagged: set[frozenset] = set()
        used = fixed

        def take(s: str, e: Entry, limit: float) -> int:
            """Choose ``e`` if none of its claims is shown and it fits; returns the tokens it used (0 if not)."""
            nonlocal used
            if id(e) in picked or e.claims & shown:
                return 0
            extra_lines, extra_claims, extra_covers, pairs, cites = self._conflict_lines(e, shown, flagged)
            lines = e.lines + extra_lines
            extra = tok("\n".join(lines)) + 1 + (header[s] if not chosen[s] else 0)
            if used + extra > self.budget or extra > limit:
                return 0
            e.lines = lines
            e.covers = list(dict.fromkeys(e.covers + extra_covers))
            e.cites = {**e.cites, **cites}
            e.claims = e.claims | frozenset(extra_claims)
            chosen[s].append(e)
            picked.add(id(e))
            shown.update(e.claims)
            flagged.update(pairs)
            used += extra
            return extra

        spent = {s: 0 for s in SECTIONS}
        for s in SECTIONS:  # pass 1: each section within its share
            cap = self.shares.get(s, 0.0) * self.budget
            for e in cands[s]:
                spent[s] += take(s, e, cap - spent[s])
        for s in REFILL_ORDER:  # pass 2: whatever is left, to what did not fit
            for e in cands[s]:
                take(s, e, float("inf"))
        for s in SECTIONS:
            chosen[s].sort(key=lambda e: e.sort if e.sort else (e.rank,))
        # A candidate counts as dropped if what it would show is not shown anywhere.
        dropped = {s: sum(1 for e in cands[s] if id(e) not in picked and not (e.claims & shown)) for s in SECTIONS}
        ctx = AssembledContext(query, self.budget, chosen, dropped, preamble=self.preamble, count_tokens=tok)
        # Guard: token counts of parts and of the joined text can differ by a token or two.
        while ctx.tokens > self.budget:
            s = next((s for s in reversed(REFILL_ORDER) if chosen[s]), None)
            if s is not None:
                chosen[s].pop()
                ctx.dropped[s] += 1
            elif ctx.preamble:
                ctx.preamble = ""
            else:
                break
        return ctx


# =============================================================================================
# Reading what the assembler needs from the graph
# =============================================================================================

EVIDENCE = """
UNWIND range(0, size($keys) - 1) AS i
WITH i, $keys[i] AS key
MATCH (m:Memory) WHERE elementId(m) = key AND m.source = $source AND m.user_id = $user_id
MATCH (m)-[:FROM_MESSAGE]->(x:Message {source: $source})
OPTIONAL MATCH (x)-[:NEXT_MESSAGE]->(y:Message {role: 'assistant', source: $source}) WHERE $replies
WITH i, x, y ORDER BY i, x.ts, x.position
RETURN i, x {.id, .role, .ts, .text, .session, .position} AS turn, y {.id, .role, .ts, .text, .session, .position} AS reply
"""

RECENT = """
MATCH (x:Message {source: $source, user_id: $user_id})
WITH x ORDER BY x.ts DESC, x.position DESC LIMIT $n
RETURN x {.id, .role, .ts, .text, .session, .position} AS turn ORDER BY turn.ts, turn.position
"""


def _turn_item(t: Mapping[str, Any], scope: Scope) -> dict[str, Any]:
    return {"type": "message", "key": t["id"], "role": t.get("role"), "ts": t.get("ts"), "text": t.get("text"),
            "session": t.get("session"), "position": t.get("position"), "covers": [t["id"]],
            "source": scope.source, "user_id": scope.user_id}


def fetch_evidence(drv: Any, scope: Scope, keys: Sequence[str], *, replies: bool = True) -> list[dict[str, Any]]:
    """The user turns the memories ``keys`` were extracted from, each followed by the assistant's reply,
    in the order of ``keys``; each turn once."""
    if not keys:
        return []
    with drv.session(notifications_min_severity="OFF") as s:
        rows = s.run(EVIDENCE, keys=list(keys), source=scope.source, user_id=scope.user_id, replies=replies).data()
    out, seen = [], set()
    for r in rows:
        for t in (r["turn"], r["reply"]):
            if t and t["id"] not in seen:
                seen.add(t["id"])
                out.append(_turn_item(t, scope))
    return out


def recent_turns(drv: Any, scope: Scope, n: int = 4) -> list[dict[str, Any]]:
    """The user's last ``n`` turns (both roles), oldest first."""
    if n <= 0:
        return []
    with drv.session(notifications_min_severity="OFF") as s:
        rows = s.run(RECENT, n=int(n), source=scope.source, user_id=scope.user_id).data()
    return [_turn_item(r["turn"], scope) for r in rows]


# =============================================================================================
# The assembler as a retriever
# =============================================================================================


class ContextRetriever(Retriever):
    """A graphrag ``Retriever`` that runs a retriever (and the profile), fetches evidence turns and recent
    turns, and returns **one** item: the assembled context. ``GraphRAG(ContextRetriever(...), llm)`` then
    puts exactly the assembled text in the prompt's ``{context}``. ``last`` holds the last
    :class:`AssembledContext` (for its covers, tokens and citations)."""

    VERIFY_NEO4J_VERSION = False

    def __init__(self, driver: Any, scope: Scope, retriever: Retriever, assembler: ContextAssembler, *,
                 profile: Optional[Retriever] = None, top_k: int = 20, profile_k: int = 12, evidence_memories: int = 4,
                 replies: bool = True, recent: int = 4) -> None:
        super().__init__(driver, None)
        self.scope, self.retriever, self.assembler, self.profile = scope, retriever, assembler, profile
        self.top_k, self.profile_k, self.evidence_memories = top_k, profile_k, evidence_memories
        self.replies, self.recent = replies, recent
        self.last: Optional[AssembledContext] = None

    def get_result_formatter(self) -> Callable[[neo4j.Record], RetrieverResultItem]:
        return format_item

    def build(self, query_text: str) -> AssembledContext:
        items = self.retriever.search(query_text=query_text, top_k=self.top_k).items
        prof = self.profile.search(query_text=query_text, top_k=self.profile_k).items if self.profile else []
        mem_keys = [m["key"] for m in map(as_meta, items) if m.get("type", "memory") == "memory" and m.get("key")]
        ev = fetch_evidence(self.driver, self.scope, mem_keys[: self.evidence_memories], replies=self.replies) \
            if self.evidence_memories else []
        rec = recent_turns(self.driver, self.scope, self.recent)
        self.last = self.assembler.assemble(query_text, items, profile=prof, evidence=ev, recent=rec)
        return self.last

    def get_search_results(self, query_text: str) -> RawSearchResult:
        """The assembled memory context for this user and question, as one item."""
        ctx = self.build(query_text)
        item = {"content": ctx.render(), "type": "context", "key": "context", "covers": sorted(ctx.covers),
                "tokens": ctx.tokens, "source": self.scope.source, "user_id": self.scope.user_id,
                "sections": ctx.counts()}
        return RawSearchResult(records=[neo4j.Record({"item": item})], metadata={"scope": self.scope.source})


# =============================================================================================
# Scoring
# =============================================================================================


def covers_at_budgets(items: Sequence[Any], budgets: Sequence[int], *,
                      count_tokens: Callable[[str], int] = _tokens) -> dict[int, tuple[set[str], int]]:
    """For each budget: the turn ids covered by the longest prefix of ``items`` whose content fits it
    (tokens of each item's content plus one for the newline), and the tokens that prefix uses."""
    metas = [as_meta(x) for x in items]
    costs = [count_tokens(str(m.get("content", ""))) + 1 for m in metas]
    out: dict[int, tuple[set[str], int]] = {}
    for b in sorted(budgets):
        seen: set[str] = set()
        used = 0
        for m, c in zip(metas, costs):
            if used + c > b:
                break
            used += c
            seen.update(m.get("covers") or [])
        out[b] = (seen, used)
    return out


def recall_at_budgets(items: Sequence[Any], gold: Iterable[str], budgets: Sequence[int], *,
                      count_tokens: Callable[[str], int] = _tokens) -> dict[str, float]:
    """Recall of ``gold`` turn ids at each budget (:func:`covers_at_budgets`): ``recall@B`` and ``tokens@B``."""
    gold = set(gold)
    out: dict[str, float] = {}
    for b, (seen, used) in covers_at_budgets(items, budgets, count_tokens=count_tokens).items():
        out[f"recall@{b}"] = len(gold & seen) / len(gold) if gold else float("nan")
        out[f"tokens@{b}"] = used
    return out


def fact_recall(covers: Iterable[str], required: Sequence[Any], fact_turns: Mapping[Any, Iterable[str]]) -> float:
    """DolphinBench: the share of a test's required facts with at least one source or related turn covered."""
    covers = set(covers)
    if not required:
        return float("nan")
    return sum(bool(covers & set(fact_turns.get(f, ()))) for f in required) / len(required)


def bootstrap_ci(values: Sequence[float], *, n: int = 4000, alpha: float = 0.05, seed: int = 27) -> tuple[float, float]:
    """Percentile bootstrap interval of the mean (NaNs dropped)."""
    xs = [v for v in values if v == v]
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return (means[int(alpha / 2 * n)], means[min(n - 1, int((1 - alpha / 2) * n))])


def paired_permutation_p(diffs: Sequence[float], *, n: int = 20000, seed: int = 27) -> float:
    """Two-sided sign-flip permutation p-value for a mean paired difference of zero (NaNs dropped).
    Exact when there are at most 16 non-zero differences, Monte Carlo (``n`` draws) otherwise."""
    xs = [d for d in diffs if d == d]
    obs = abs(sum(xs))
    nz = [d for d in xs if d != 0]
    if not nz:
        return 1.0
    if len(nz) <= 16:
        from itertools import product

        hits = sum(abs(sum(s * d for s, d in zip(signs, nz))) >= obs - 1e-12 for signs in product((1, -1), repeat=len(nz)))
        return hits / 2 ** len(nz)
    rng = random.Random(seed)
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in nz)) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def sign_test_p(diffs: Sequence[float]) -> float:
    """Two-sided exact sign test on the non-zero paired differences."""
    from math import comb

    pos = sum(d > 0 for d in diffs if d == d)
    neg = sum(d < 0 for d in diffs if d == d)
    m = pos + neg
    if m == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2 ** m)
