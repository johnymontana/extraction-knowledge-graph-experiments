"""Custom graphrag retrievers for agent memory (notebook 27).

Notebook 25 measured the built-ins and listed what none of them does: answer "as of" a date, keep a
standing profile in context, expand from the first hits through the graph, gather evidence spread over
sessions, and fuse several of these under one budget. Every class here is a graphrag
:class:`~neo4j_graphrag.retrievers.base.Retriever` subclass, so it works wherever a built-in does:
``search()``, ``GraphRAG``, ``convert_to_tool`` (parameters are inferred from
``get_search_results``' signature) and the harness in :mod:`kgx.memory.retrieval`.

==================================  ===========================================================
retriever                           what it returns
==================================  ===========================================================
:class:`HybridMemoryRetriever`      vector + keyword over one user's memories, fused by reciprocal
                                    rank; exact cosine and BM25 over the user's own texts by default
                                    (``SEARCH`` with an in-index filter / Lucene fulltext as options)
:class:`AsOfRetriever`              memories true at a date (valid time) or known at a date
                                    (transaction time), each with what it replaced
:class:`ProfileRetriever`           the standing profile: current preferences, instructions,
                                    decisions, goals, commitments, by reinforcement and recency
:class:`PersonalizedPageRankRetriever`  HippoRAG-style: weighted seeds from vector + fulltext over
                                    memories and entities, ``gds.page_rank`` with
                                    ``source_nodes`` on the user's projection
:class:`SteinerRetriever`           ``gds.prize_steiner_tree`` over query-similarity prizes, with
                                    the text top-k as fallback when GDS returns no tree
:class:`TimeWindowRetriever`        a date window parsed from the question (``DateParser``), then
                                    memories (and optionally turns) in it, spread over sessions
:class:`TopicRetriever`             ``TopicSummary`` communities (notebook 26) and their memories
:class:`MessageSearchRetriever`     conversation turns (vector, in-index scope), as message items
:class:`FusionRetriever`            reciprocal rank fusion of any retrievers, an optional
                                    Generative-Agents rescoring and MMR diversity
:class:`RoutedRetriever`            :class:`QuestionRouter` (strict ``Choice``) → a retriever per
                                    question type
==================================  ===========================================================

Every retriever is bound to one :class:`~kgx.memory.retrieval.Scope` (``source`` + ``user_id``) in its
constructor; every Cypher statement filters on both. Every item carries the metadata the harness and
:class:`kgx.memory.context.ContextAssembler` read: ``type`` (memory / message / topic), ``key``
(element id or message id), ``cite``, ``covers`` (the ``Message`` ids its rendered text stands for),
``score``, ``retriever``, and for memories ``kind``, ``statement``, dates, ``current``, ``supersedes`` /
``superseded_by`` / ``conflicts`` (notebook 23's edges) and ``reinforced`` (``REINFORCES`` in-degree).

Scores: Neo4j's vector ``SEARCH`` and ``vector.similarity.cosine`` report ``(1 + cos) / 2``; this
module converts to raw cosine (``2 s - 1``) everywhere it reports a relevance.
"""

from __future__ import annotations

import hashlib
import math
import re
import threading
import uuid
from collections import defaultdict
from datetime import date
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence

import neo4j
from neo4j_graphrag.retrievers.base import Retriever
from neo4j_graphrag.types import RawSearchResult, RetrieverResultItem
from pydantic import BaseModel, ConfigDict, Field

from kgx.memory import store
from kgx.memory.retrieval import Scope, is_empty_filter_error, lucene_escape

# =============================================================================================
# Small pure functions (unit-tested)
# =============================================================================================


def cite_id(kind: str, key: str) -> str:
    """A short, stable citation: ``m:3f9a1c`` for a memory (hash of its element id), ``t:<id>`` for a turn."""
    if kind == "message":
        return f"t:{key}"
    prefix = {"memory": "m", "topic": "topic"}.get(kind, kind)
    return f"{prefix}:{hashlib.sha1(str(key).encode()).hexdigest()[:6]}"


def to_cosine(score: float) -> float:
    """Neo4j vector score ``(1 + cos) / 2`` → cosine."""
    return 2.0 * float(score) - 1.0


def minmax(values: Mapping[Any, float]) -> dict[Any, float]:
    """Scale to [0, 1]; all-equal values map to 1."""
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-12:
        return {k: 1.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


def rrf(rankings: Sequence[Sequence[Any]], *, k: int = 60, weights: Optional[Sequence[float]] = None) -> dict[Any, float]:
    """Reciprocal rank fusion: ``sum_r w_r / (k + rank_r(x))``, ranks from 1. Returns key → score."""
    weights = list(weights) if weights is not None else [1.0] * len(rankings)
    out: dict[Any, float] = defaultdict(float)
    for w, ranking in zip(weights, rankings):
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            out[key] += w / (k + rank)
    return dict(out)


def ga_score(relevance: float, recency: float, importance: float, weights: Sequence[float] = (1.0, 0.0, 0.0)) -> float:
    """Generative Agents' retrieval score (Park et al. 2023): a weighted sum of relevance, recency and
    importance, each already scaled to [0, 1]."""
    a, b, c = weights
    return a * relevance + b * recency + c * importance


def mmr(candidates: Sequence[Any], scores: Mapping[Any, float], similarity: Callable[[Any, Any], float], *,
        lam: float = 0.7, top_k: int = 10) -> list[Any]:
    """Maximal marginal relevance: repeatedly take ``argmax lam × score − (1 − lam) × max sim(selected)``.
    Ties go to the earlier candidate, so the result is deterministic."""
    pool = list(dict.fromkeys(candidates))
    chosen: list[Any] = []
    while pool and len(chosen) < top_k:
        best, best_v = None, -math.inf
        for c in pool:
            penalty = max((similarity(c, s) for s in chosen), default=0.0)
            v = lam * scores.get(c, 0.0) - (1.0 - lam) * penalty
            if v > best_v + 1e-12:
                best, best_v = c, v
        chosen.append(best)
        pool.remove(best)
    return chosen


def day(value: Any) -> str:
    return str(value or "")[:10]


_TOKEN = re.compile(r"[a-z0-9$%]+(?:[.,'’-][a-z0-9]+)*")
STOPWORDS = frozenset("""a an and are as at be been but by can could did do does for from had has have how i i'm if in
into is it its me my of on or our so than that the their them then there these they this to us was we were what when
where which who why will with would you your""".split())


def tokenize(text: str) -> list[str]:
    """Lower-cased word tokens (numbers, $ and % kept), stopwords dropped."""
    return [t for t in _TOKEN.findall(str(text or "").lower()) if t not in STOPWORDS]


def bm25_scores(query: str, docs: Mapping[Any, str], *, k1: float = 1.2, b: float = 0.75) -> dict[Any, float]:
    """Okapi BM25 of ``query`` against ``docs`` (key → text), with IDF computed over ``docs`` only.

    Lucene's fulltext index computes IDF over every node in the index: every user and partition. A
    user's keyword ranking then changes when someone else's memories are written (notebook 27 §2).
    Scoring against the user's own documents keeps the ranking a function of the user's memory alone.
    Keys with no query term are left out.
    """
    q = list(dict.fromkeys(tokenize(query)))
    if not q or not docs:
        return {}
    toks = {k: tokenize(v) for k, v in docs.items()}
    n = len(toks)
    avg = sum(len(t) for t in toks.values()) / n or 1.0
    df = {w: sum(1 for t in toks.values() if w in t) for w in q}
    idf = {w: math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) for w in q if df[w]}
    out: dict[Any, float] = {}
    for k, t in toks.items():
        if not t:
            continue
        tf: dict[str, int] = defaultdict(int)
        for w in t:
            if w in idf:
                tf[w] += 1
        if tf:
            out[k] = sum(idf[w] * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg)) for w in tf)
    return out


def valid_at(m: Mapping[str, Any], d: str, clock: str = "valid") -> bool:
    """Was memory ``m`` true on day ``d`` (``clock="valid"``: ``valid_from ≤ d < valid_until``), or did
    the agent believe it on ``d`` (``clock="known"``: ``observed_at ≤ d < superseded_at``)? Notebook 23 §6.2.
    A missing ``valid_from`` falls back to ``observed_at``; an empty end means still open."""
    if clock == "known":
        start, end = day(m.get("observed_at")), day(m.get("superseded_at"))
    elif clock == "valid":
        start, end = day(m.get("valid_from")) or day(m.get("observed_at")), day(m.get("valid_until"))
    else:
        raise ValueError("clock must be 'valid' or 'known'")
    return (not start or start <= d) and (not end or end > d)


def overlaps(m: Mapping[str, Any], start: str, end: str, clock: str = "valid") -> bool:
    """Was ``m`` valid (or known) at some day in ``[start, end]``?"""
    if clock == "known":
        a, b = day(m.get("observed_at")), day(m.get("superseded_at"))
    else:
        a, b = day(m.get("valid_from")) or day(m.get("observed_at")), day(m.get("valid_until"))
    return (not a or a <= end) and (not b or b > start)


def in_window(value: Any, start: str, end: str) -> bool:
    d = day(value)
    return bool(d) and start <= d <= end


def spread(keys: Sequence[Any], group_of: Mapping[Any, Any], top_k: int) -> list[Any]:
    """Round-robin over groups (sessions), best first within each group and groups in order of their best
    key: ``top_k`` keys that cover as many groups as possible."""
    groups: dict[Any, list[Any]] = {}
    for k in keys:
        groups.setdefault(group_of.get(k), []).append(k)
    out: list[Any] = []
    while len(out) < top_k and any(groups.values()):
        for g in list(groups):
            if groups[g] and len(out) < top_k:
                out.append(groups[g].pop(0))
    return out


# =============================================================================================
# Rendering: record → RetrieverResultItem
# =============================================================================================


def _covers(meta: Mapping[str, Any]) -> list[str]:
    out = list(meta.get("evidence") or [])
    for rel in ("superseded_by", "supersedes", "conflicts"):
        for x in meta.get(rel) or []:
            out += list(x.get("evidence") or [])
    return list(dict.fromkeys(c for c in out if c))


def render_memory(meta: Mapping[str, Any], *, history: bool = True) -> str:
    """``[fact · 2024-06-20] statement``; with ``history``: ``was … → now …`` for a superseded memory,
    an indented ``was`` line per memory it replaced, and a ``conflicts with`` line per contradiction."""
    kind, said = meta.get("kind") or "memory", day(meta.get("observed_at"))
    newer = list(meta.get("superseded_by") or []) if history else []
    if newer:
        n = newer[0]
        lines = [f"[{kind}] was ({said}): {meta.get('statement', '')} → now ({day(n.get('observed_at'))}): {n.get('statement', '')}"]
    else:
        head = " · ".join(x for x in (kind, said) if x)
        if meta.get("current") is False:
            head += " · superseded"
        lines = [f"[{head}] {meta.get('statement', '')}"]
    if history:
        for o in meta.get("supersedes") or []:
            lines.append(f"    was ({day(o.get('observed_at'))}): {o.get('statement', '')}")
        for c in meta.get("conflicts") or []:
            lines.append(f"    conflicts with ({day(c.get('observed_at'))}): {c.get('statement', '')}")
    return "\n".join(lines)


def render_message(meta: Mapping[str, Any], *, max_chars: Optional[int] = None) -> str:
    text = str(meta.get("text") or "")
    if max_chars and len(text) > max_chars:
        text = text[:max_chars].rstrip() + " […]"
    return f"[{day(meta.get('ts'))} · {meta.get('role', '?')}] {text}"


def render_topic(meta: Mapping[str, Any]) -> str:
    return f"topic «{meta.get('label', '')}»: {meta.get('summary', '')}"


def format_item(record: Any) -> RetrieverResultItem:
    """The one formatter for this module's records: ``{"item": {...metadata...}}``.

    A record from :class:`FusionRetriever` already holds a rendered item (``content`` present) and is
    passed through.
    """
    meta = dict(record.get("item") if hasattr(record, "get") else record["item"])
    if "content" in meta:
        content = meta.pop("content")
        return RetrieverResultItem(content=content, metadata=meta)
    kind = meta.get("type", "memory")
    if kind == "memory":
        history = meta.pop("history", True)
        content = render_memory(meta, history=history)
        meta["covers"] = _covers(meta) if history else list(meta.get("evidence") or [])
    elif kind == "message":
        content = render_message(meta, max_chars=meta.get("max_chars"))
        meta["covers"] = [meta.get("key")]
    elif kind == "topic":
        content = render_topic(meta)
        meta["covers"] = list(meta.get("covers") or [])
    else:
        content = str(meta.get("text") or "")
    meta.setdefault("cite", cite_id(kind, meta.get("key", "")))
    return RetrieverResultItem(content=content, metadata=meta)


def _records(items: Iterable[Mapping[str, Any]]) -> list[neo4j.Record]:
    return [neo4j.Record({"item": dict(x)}) for x in items]


# =============================================================================================
# Cypher
# =============================================================================================

#: Vector search over one user's memories, filtered inside the index (``memory_embedding`` declares
#: ``source`` and ``user_id`` filterable, ``store.setup``). Score is ``(1 + cos) / 2``.
VECTOR_MEMORIES = """CYPHER 25
MATCH (m:Memory)
SEARCH m IN (VECTOR INDEX memory_embedding FOR $vector WHERE m.source = $source AND m.user_id = $user_id LIMIT $k) SCORE AS score
RETURN elementId(m) AS key, score ORDER BY score DESC, m.statement, m.observed_at, key"""

#: Every memory of the user with its exact similarity (``(1 + cos) / 2``): a user has hundreds, not millions.
EXACT_MEMORIES = """
MATCH (m:Memory {source: $source, user_id: $user_id}) WHERE m.embedding IS NOT NULL
RETURN elementId(m) AS key, vector.similarity.cosine(m.embedding, $vector) AS score,
       m.observed_at AS observed_at, m.valid_from AS valid_from, m.valid_until AS valid_until,
       m.superseded_at AS superseded_at, m.current AS current, m.kind AS kind
ORDER BY score DESC, m.statement, m.observed_at, key"""

#: Fulltext over memory statements; the index is global, so the scope is applied after, with an over-fetch.
FULLTEXT_MEMORIES = """
CALL db.index.fulltext.queryNodes('memory_text', $text, {limit: $fetch}) YIELD node, score
WHERE node.source = $source AND node.user_id = $user_id
RETURN elementId(node) AS key, score ORDER BY score DESC, node.statement, node.observed_at, key LIMIT $k"""

VECTOR_ENTITIES = """CYPHER 25
MATCH (e:__Entity__)
SEARCH e IN (VECTOR INDEX entity_embedding FOR $vector WHERE e.source = $source AND e.user_id = $user_id LIMIT $k) SCORE AS score
RETURN elementId(e) AS key, score ORDER BY score DESC, e.name, key"""

EXACT_ENTITIES = """
MATCH (e:__Entity__ {source: $source, user_id: $user_id}) WHERE e.embedding IS NOT NULL
RETURN elementId(e) AS key, vector.similarity.cosine(e.embedding, $vector) AS score ORDER BY score DESC, e.name, key LIMIT $k"""

FULLTEXT_ENTITIES = """
CALL db.index.fulltext.queryNodes('entity_name', $text, {limit: $fetch}) YIELD node, score
WHERE node.source = $source AND node.user_id = $user_id
RETURN elementId(node) AS key, score ORDER BY score DESC, node.name, key LIMIT $k"""

#: Memories by element id → everything an item needs: properties, notebook 23's edges, the
#: reinforcement in-degree, and the session / timestamp of its latest evidence turn. Each edge list is
#: ordered (latest first, then element id), so ``superseded_by[0]`` is the latest current replacement.
HYDRATE = """
UNWIND range(0, size($keys) - 1) AS i
WITH i, $keys[i] AS key
MATCH (m:Memory) WHERE elementId(m) = key AND m.source = $source AND m.user_id = $user_id
CALL (m) {
  OPTIONAL MATCH (newer:Memory)-[:SUPERSEDES*1..4]->(m) WHERE coalesce(newer.current, true) AND newer.source = m.source
  WITH DISTINCT newer ORDER BY newer.observed_at DESC, elementId(newer)
  RETURN collect(newer {key: elementId(newer), .statement, .kind, .observed_at, .evidence}) AS superseded_by
}
CALL (m) {
  OPTIONAL MATCH (m)-[:SUPERSEDES]->(older:Memory)
  WITH DISTINCT older ORDER BY older.observed_at DESC, elementId(older)
  RETURN collect(older {key: elementId(older), .statement, .kind, .observed_at, .valid_until, .evidence}) AS supersedes
}
CALL (m) {
  OPTIONAL MATCH (m)-[:CONTRADICTS]-(c:Memory)
  WITH DISTINCT c ORDER BY c.observed_at DESC, elementId(c)
  RETURN collect(c {key: elementId(c), .statement, .kind, .observed_at, .current, .evidence}) AS conflicts
}
CALL (m) {
  OPTIONAL MATCH (m)-[:FROM_MESSAGE]->(x:Message)
  WITH x ORDER BY x.ts DESC, x.position DESC
  RETURN collect(x)[0] AS last
}
RETURN i, key, m {.statement, .kind, .observed_at, .valid_from, .valid_until, .current, .superseded_at, .evidence,
                  .importance, .recency, .community, .source, .user_id} AS memory,
       COUNT { (:Memory)-[:REINFORCES]->(m) } AS reinforced, superseded_by, supersedes, conflicts,
       last.session AS session, last.ts AS ts, last.position AS position
ORDER BY i"""

#: The standing profile: current memories of the profile kinds, with reinforcement and recency.
PROFILE = """
MATCH (m:Memory {source: $source, user_id: $user_id}) WHERE coalesce(m.current, true) AND m.kind IN $kinds
RETURN elementId(m) AS key, m.kind AS kind, coalesce(m.recency, 0.0) AS recency, coalesce(m.importance, 0.0) AS importance,
       COUNT { (:Memory)-[:REINFORCES]->(m) } AS reinforced, m.observed_at AS observed_at,
       CASE WHEN $vector IS NULL OR m.embedding IS NULL THEN 0.0 ELSE vector.similarity.cosine(m.embedding, $vector) END AS sim
ORDER BY key"""

#: Turns of one user in a window, with similarity to the question (``$vector`` may be null).
WINDOW_MESSAGES = """
MATCH (x:Message {source: $source, user_id: $user_id}) WHERE x.role IN $roles AND substring(x.ts, 0, 10) >= $start AND substring(x.ts, 0, 10) <= $end
RETURN x.id AS key, x.role AS role, x.ts AS ts, x.text AS text, x.session AS session, x.position AS position,
       CASE WHEN $vector IS NULL OR x.embedding IS NULL THEN 0.0 ELSE vector.similarity.cosine(x.embedding, $vector) END AS score
ORDER BY score DESC, key"""

TOPICS = """
MATCH (t:TopicSummary {source: $source, user_id: $user_id})
RETURN elementId(t) AS key, t.community AS community, t.label AS label, t.summary AS summary ORDER BY t.community"""

TOPIC_MEMBERS = """
MATCH (m:Memory {source: $source, user_id: $user_id, community: $community}) WHERE m.embedding IS NOT NULL
RETURN elementId(m) AS key, vector.similarity.cosine(m.embedding, $vector) AS score
ORDER BY score DESC, m.statement, m.observed_at, key LIMIT $k"""

MEMORY_DOCS = """
MATCH (m:Memory {source: $source, user_id: $user_id})
RETURN elementId(m) AS key, coalesce(m.statement, '') + ' ' + coalesce(m.aspect, '') + ' ' + coalesce(m.value, '') AS text"""

#: What a tie between two memories is broken on: element ids change when a partition is rebuilt, these do not.
STABLE_KEYS = """
MATCH (m:Memory {source: $source, user_id: $user_id})
RETURN elementId(m) AS key, coalesce(m.statement, '') AS statement, coalesce(m.observed_at, '') AS observed_at,
       coalesce(m.evidence[0], '') AS first_turn"""

ENTITY_DOCS = "MATCH (e:__Entity__ {source: $source, user_id: $user_id}) RETURN elementId(e) AS key, coalesce(e.name, '') AS text"

LAST_DATE = "MATCH (x:Message {source: $source, user_id: $user_id}) RETURN max(substring(x.ts, 0, 10)) AS d"

MEMORY_EMBEDDINGS = """
UNWIND $keys AS key MATCH (m:Memory) WHERE elementId(m) = key AND m.source = $source AND m.user_id = $user_id
RETURN key, m.embedding AS embedding"""

#: GDS (and Cypher projections) identify nodes by their internal id; ``id()`` is deprecated, so its notice is muted.
INTERNAL_IDS = "UNWIND $keys AS key MATCH (n) WHERE elementId(n) = key RETURN key, id(n) AS gid"

#: Notebook 26 §9's prize projection, for one user: a memory's / entity's prize is its query similarity
#: above the ``$ntop``-th best memory's, scaled so the best memory is worth ``$scale`` edges; ABOUT edges cost 1.
PCST_PROJECTION = """
MATCH (m:Memory {source: $source, user_id: $user_id})
WITH m, vector.similarity.cosine(m.embedding, $vector) AS sm
OPTIONAL MATCH (m)-[:ABOUT]->(e:__Entity__ {source: $source})
WITH m, sm, e, CASE WHEN e IS NULL OR e.embedding IS NULL THEN 0.0 ELSE vector.similarity.cosine(e.embedding, $vector) END AS se
RETURN gds.graph.project($graph, m, e,
  {sourceNodeLabels: ['Memory'], targetNodeLabels: ['Entity'],
   sourceNodeProperties: {prize: CASE WHEN sm > $t THEN (sm - $t) * $scale ELSE 0.0 END},
   targetNodeProperties: {prize: CASE WHEN se > $t THEN (se - $t) * $scale ELSE 0.0 END},
   relationshipProperties: {cost: 1.0}},
  {undirectedRelationshipTypes: ['*']})"""


# =============================================================================================
# Date windows (shared by AsOfRetriever and TimeWindowRetriever)
# =============================================================================================


class DateWindow(BaseModel):
    """What a question says about time, as strict structured output."""

    model_config = ConfigDict(extra="forbid")
    kind: Literal["none", "point", "range"] = Field(
        description="none: the question names no calendar date or period; point: one day; range: a period")
    start: str = Field(description="YYYY-MM-DD, first day of the window; '' when kind is none")
    end: str = Field(description="YYYY-MM-DD, last day of the window (equal to start for a point); '' when kind is none")


DATE_SYSTEM = """You read a question a user asks their personal assistant about their past conversations, and extract the calendar window the question is about.

Today, the date of the user's latest conversation, is {anchor}. Resolve relative expressions ("last month", "two weeks ago", "this year", "in the spring") against today.
- none: the question names no date or period. Questions about order ("in what order", "walk me through"), durations between two events ("how many days between X and Y") or the current state ("what is my budget") are none unless they also name a date or period.
- point: the question is about one day ("on March 5", "as of last Friday").
- range: the question is about a period ("in April 2024", "last month", "between June and August", "in 2023"). A month runs from its first to its last day; a year from January 1 to December 31.
Return ISO dates (YYYY-MM-DD)."""


class DateParser:
    """Question → :class:`DateWindow` with one strict-JSON call to ``llm`` (``glm.llm("nano")`` in the
    notebook), relative dates resolved against ``anchor``. Results are memoised per (question, anchor);
    a window whose dates do not parse falls back to ``none``."""

    def __init__(self, llm: Any) -> None:
        self.llm = llm
        self.memo: dict[tuple[str, str], DateWindow] = {}
        self.errors: list[str] = []

    def messages(self, question: str, anchor: str) -> list[dict[str, str]]:
        return [{"role": "system", "content": DATE_SYSTEM.format(anchor=anchor)}, {"role": "user", "content": question}]

    def parse(self, question: str, anchor: str) -> DateWindow:
        key = (question, anchor)
        if key not in self.memo:
            try:
                resp = self.llm.invoke(self.messages(question, anchor), response_format=DateWindow)
                w = DateWindow.model_validate_json(resp.content)
                w = clean_window(w)
            except Exception as e:  # noqa: BLE001 — recorded; a failed parse means "no window"
                self.errors.append(f"{type(e).__name__}: {e}"[:200])
                w = DateWindow(kind="none", start="", end="")
            self.memo[key] = w
        return self.memo[key]


_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def clean_window(w: DateWindow) -> DateWindow:
    """Validate a parsed window: ISO dates, start ≤ end (swapped if not), a point has end = start."""
    if w.kind == "none":
        return DateWindow(kind="none", start="", end="")
    s, e = w.start.strip(), (w.end or w.start).strip()
    if w.kind == "point":
        e = s
    try:
        if not (_ISO.match(s) and _ISO.match(e)):
            raise ValueError
        date.fromisoformat(s), date.fromisoformat(e)
    except ValueError:
        return DateWindow(kind="none", start="", end="")
    if s > e:
        s, e = e, s
    return DateWindow(kind=w.kind, start=s, end=e)


# =============================================================================================
# The base class
# =============================================================================================


class MemoryRetriever(Retriever):
    """Shared plumbing: one user's scope, query embeddings (``vectors`` cache first, then ``embedder``),
    the hydrate query, records in this module's format. Subclasses implement ``get_search_results``."""

    VERIFY_NEO4J_VERSION = False
    name = "memory"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, vectors: Optional[Mapping[str, Sequence[float]]] = None,
                 history: bool = True, vector_search: str = "exact", keyword_search: str = "bm25",
                 neo4j_database: Optional[str] = None) -> None:
        super().__init__(driver, neo4j_database)
        if vector_search not in ("exact", "index") or keyword_search not in ("bm25", "lucene"):
            raise ValueError("vector_search: 'exact' | 'index'; keyword_search: 'bm25' | 'lucene'")
        self.scope, self.embedder, self.history = scope, embedder, history
        self.vector_search, self.keyword_search = vector_search, keyword_search
        self.vectors = vectors if vectors is not None else {}
        self.calls: list[dict[str, Any]] = []
        self._last_date: Optional[str] = None
        self._docs: dict[str, dict[str, str]] = {}
        self._stable: Optional[dict[str, tuple]] = None
        self.index_fallbacks = 0  # index searches that hit the empty-filter DatabaseError and were scanned exactly

    def index_failed(self, error: BaseException) -> None:
        """Only the 2026.10 empty-filter ``DatabaseError`` (notebook 25 §2.2) falls back to the exact scan;
        anything else is raised."""
        if not is_empty_filter_error(error):
            raise error
        self.index_fallbacks += 1

    # ---- plumbing
    def q(self, cypher: str, **params: Any) -> list[dict[str, Any]]:
        with self.driver.session(database=self.neo4j_database, notifications_min_severity="OFF") as s:
            return s.run(cypher, source=self.scope.source, user_id=self.scope.user_id, **params).data()

    def embed(self, text: str) -> list[float]:
        if text in self.vectors:
            return list(self.vectors[text])
        if self.embedder is None:
            raise ValueError("no embedder and no precomputed vector for this query")
        v = self.embedder.embed_query(text)
        if isinstance(self.vectors, dict):
            self.vectors[text] = v
        return v

    def last_date(self) -> str:
        """The day of the user's latest turn: "today" for this user."""
        if self._last_date is None:
            rows = self.q(LAST_DATE)
            self._last_date = (rows[0]["d"] if rows else None) or date.today().isoformat()
        return self._last_date

    def get_result_formatter(self) -> Callable[[neo4j.Record], RetrieverResultItem]:
        return format_item

    # ---- searches (all scoped)
    def vector_memories(self, vector: Sequence[float], k: int) -> list[tuple[str, float]]:
        """``(key, cosine)``, best first. ``vector_search="index"``: in-index ``SEARCH`` (approximate; an
        exact scan if it raises, notebook 25 §2.2). ``"exact"`` (default): every memory of the user, scored in
        Cypher. A user has hundreds of memories, so the scan costs milliseconds, and its result does not depend
        on what else is in the index."""
        if self.vector_search == "index":
            try:
                rows = self.q(VECTOR_MEMORIES, vector=list(vector), k=int(k))
            except neo4j.exceptions.DatabaseError as e:
                self.index_failed(e)
                rows = self.q(EXACT_MEMORIES, vector=list(vector))[:k]
        else:
            rows = self.q(EXACT_MEMORIES, vector=list(vector))[:k]
        return [(r["key"], to_cosine(r["score"])) for r in rows]

    def exact_memories(self, vector: Sequence[float]) -> list[dict[str, Any]]:
        rows = self.q(EXACT_MEMORIES, vector=list(vector))
        for r in rows:
            r["cosine"] = to_cosine(r.pop("score"))
        return rows

    def docs(self, kind: str = "memory") -> dict[str, str]:
        """The user's memory texts (statement, aspect, value: the ``memory_text`` index's fields) or entity
        names, read once per retriever."""
        if kind not in self._docs:
            rows = self.q(MEMORY_DOCS if kind == "memory" else ENTITY_DOCS)
            self._docs[kind] = {r["key"]: r["text"] for r in rows}
        return self._docs[kind]

    def tiebreak(self, key: str) -> tuple:
        """A sort key for ties that survives a rebuild: (statement, observed_at, first evidence turn) for a
        memory, the name for an entity, then the key itself (a message id is already stable)."""
        if self._stable is None:
            self._stable = {r["key"]: (r["statement"], r["observed_at"], r["first_turn"]) for r in self.q(STABLE_KEYS)}
        if key in self._stable:
            return (*self._stable[key], key)
        name = self._docs.get("entity", {}).get(key)
        return (name if name is not None else "", "", "", key)

    def keyword_hits(self, text: str, k: int, kind: str = "memory", *, fetch: int = 500) -> list[tuple[str, float]]:
        """``(key, score)`` by keyword. ``keyword_search="bm25"`` (default): BM25 over the user's own texts
        (:func:`bm25_scores`). ``"lucene"``: the ``memory_text`` / ``entity_name`` fulltext index with the
        escaped question, scoped after the search; its scores use index-wide statistics."""
        if self.keyword_search == "bm25":
            sc = bm25_scores(text, self.docs(kind))
            return sorted(sc.items(), key=lambda x: (-x[1], self.tiebreak(x[0])))[:k]
        escaped = lucene_escape(text).strip()
        if not escaped:
            return []
        rows = self.q(FULLTEXT_MEMORIES if kind == "memory" else FULLTEXT_ENTITIES, text=escaped, k=int(k), fetch=int(fetch))
        return [(r["key"], float(r["score"])) for r in rows]

    def fulltext_memories(self, text: str, k: int, *, fetch: int = 500) -> list[tuple[str, float]]:
        return self.keyword_hits(text, k, "memory", fetch=fetch)

    def hydrate(self, scored: Sequence[tuple[str, float]], **extra: Any) -> list[dict[str, Any]]:
        """``[(key, score)]`` → memory item dicts in the same order (keys outside the scope are dropped)."""
        keys = [k for k, _ in scored]
        if not keys:
            return []
        score = dict(scored)
        out = []
        for r in self.q(HYDRATE, keys=keys):
            m = dict(r["memory"])
            item = {"type": "memory", "key": r["key"], "score": score.get(r["key"]), "retriever": self.name,
                    "history": self.history, **m, "reinforced": r["reinforced"],
                    "superseded_by": [x for x in r["superseded_by"] if x.get("key")],
                    "supersedes": [x for x in r["supersedes"] if x.get("key")],
                    "conflicts": [x for x in r["conflicts"] if x.get("key")],
                    "session": r["session"], "ts": r["ts"], "position": r["position"], **extra}
            item["cite"] = cite_id("memory", r["key"])
            out.append(item)
        return out

    def result(self, items: Sequence[Mapping[str, Any]], **metadata: Any) -> RawSearchResult:
        meta = {"scope": self.scope.source, "retriever": self.name, **metadata}
        if self.index_fallbacks:
            meta["index_fallbacks"] = self.index_fallbacks
        return RawSearchResult(records=_records(items), metadata=meta)


# =============================================================================================
# Hybrid (the fix notebook 25 pointed to)
# =============================================================================================


class HybridMemoryRetriever(MemoryRetriever):
    """A vector half and a keyword half over one user's memories, fused by reciprocal rank.
    ``HybridRetriever`` cannot be scoped and ``HybridCypherRetriever`` cuts before it filters (notebook 25 §4);
    here neither half can return another user's memory. By default the vector half scores every memory of
    the user exactly and the keyword half is BM25 over the user's own memories, so the ranking depends on
    this user's memory alone; ``vector_search="index"`` (``SEARCH`` with the scope in the index) and
    ``keyword_search="lucene"`` (the ``memory_text`` fulltext index) are the index-backed alternatives."""

    name = "hybrid"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, fetch: int = 50, rrf_k: int = 60,
                 text_weight: float = 1.0, **kw: Any) -> None:
        super().__init__(driver, scope, embedder, **kw)
        self.fetch, self.rrf_k, self.text_weight = fetch, rrf_k, text_weight

    def get_search_results(self, query_text: str, top_k: int = 10) -> RawSearchResult:
        """Search this user's memories by meaning and by keyword; ``top_k`` fused results."""
        self.calls.append({"query_text": query_text, "top_k": top_k})
        vec = self.vector_memories(self.embed(query_text), max(self.fetch, top_k))
        txt = self.fulltext_memories(query_text, max(self.fetch, top_k)) if self.text_weight else []
        fused = rrf([[k for k, _ in vec], [k for k, _ in txt]], k=self.rrf_k, weights=[1.0, self.text_weight])
        cos = dict(vec)
        ranked = sorted(fused, key=lambda k: (-fused[k], -cos.get(k, -1), self.tiebreak(k)))[:top_k]
        items = self.hydrate([(k, fused[k]) for k in ranked])
        for it in items:
            it["relevance"] = cos.get(it["key"])
        return self.result(items, vector_hits=len(vec), fulltext_hits=len(txt))


# =============================================================================================
# As of a date
# =============================================================================================


class AsOfRetriever(MemoryRetriever):
    """Memories true on a date (valid time) or believed on a date (transaction time), ranked by similarity,
    each rendered with the memories it replaced.

    ``as_of`` / ``until`` may be passed (an agent's tool call can set them); otherwise a ``date_parser``
    reads them from the question, and with no date in the question the default is "now" (the user's latest
    turn) in **transaction** time: what the agent currently believes. Valid time "now" would drop plans
    dated in the future, which are known but not yet true. A range keeps memories valid at some point in it.

    Why render the replaced memories: notebook 25 found that filtering to ``current`` loses the evidence a
    knowledge-update probe cites (the old value). The filter decides what is *true*; the history line keeps
    what it replaced in view, marked as such.
    """

    name = "as_of"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, date_parser: Optional[DateParser] = None,
                 pool: int = 0, **kw: Any) -> None:
        super().__init__(driver, scope, embedder, **kw)
        self.date_parser, self.pool = date_parser, pool

    def get_search_results(self, query_text: str, top_k: int = 10, as_of: Optional[str] = None,
                           until: Optional[str] = None, clock: Optional[str] = None) -> RawSearchResult:
        """Memories of this user true (``clock="valid"``) or known (``clock="known"``) on ``as_of``
        (YYYY-MM-DD), or at some point between ``as_of`` and ``until``; with no date, what is believed now."""
        self.calls.append({"query_text": query_text, "top_k": top_k, "as_of": as_of, "until": until, "clock": clock})
        window = "explicit" if as_of else "none"
        start = end = as_of
        if until:
            end = until
        if not as_of and self.date_parser is not None:
            w = self.date_parser.parse(query_text, self.last_date())
            if w.kind != "none":
                window, start, end = w.kind, w.start, w.end
        if not start:
            start = end = self.last_date()
            clock = clock or "known"
        clock = clock or "valid"
        rows = self.exact_memories(self.embed(query_text))
        if self.pool:
            rows = rows[: self.pool]
        keep = [r for r in rows if (valid_at(r, start, clock) if start == end else overlaps(r, start, end, clock))]
        items = self.hydrate([(r["key"], r["cosine"]) for r in keep[:top_k]], as_of=start, until=end, clock=clock)
        return self.result(items, as_of=start, until=end, clock=clock, window=window, n_true=len(keep), n_all=len(rows))


# =============================================================================================
# The standing profile
# =============================================================================================

PROFILE_KINDS = ("instruction", "preference", "decision", "goal", "commitment")


class ProfileRetriever(MemoryRetriever):
    """The user's standing profile: current instructions, preferences, decisions, goals and commitments.

    Ranked by ``w_reinforced × scaled log(1 + REINFORCES in-degree) + w_recency × recency`` (notebook 26's
    half-life recency) ``+ w_relevance × scaled similarity to the question``; instructions first when
    ``instructions_first``. With ``w_relevance = 0`` the block does not depend on the question: it is the
    always-on part of the context.
    """

    name = "profile"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, kinds: Sequence[str] = PROFILE_KINDS,
                 w_reinforced: float = 1.0, w_recency: float = 0.5, w_relevance: float = 0.0,
                 instructions_first: bool = True, **kw: Any) -> None:
        kw.setdefault("history", False)
        super().__init__(driver, scope, embedder, **kw)
        self.kinds, self.instructions_first = list(kinds), instructions_first
        self.w = (w_reinforced, w_recency, w_relevance)

    def get_search_results(self, query_text: str = "", top_k: int = 10) -> RawSearchResult:
        """The ``top_k`` standing memories of this user (the question only matters if relevance is weighted)."""
        self.calls.append({"query_text": query_text, "top_k": top_k})
        vector = self.embed(query_text) if (self.w[2] and query_text) else None
        rows = self.q(PROFILE, kinds=self.kinds, vector=vector)
        reinf = minmax({r["key"]: math.log1p(r["reinforced"]) for r in rows})
        sim = minmax({r["key"]: r["sim"] for r in rows}) if vector is not None else {}
        score = {r["key"]: self.w[0] * reinf.get(r["key"], 0) + self.w[1] * r["recency"] + self.w[2] * sim.get(r["key"], 0)
                 for r in rows}
        first = {r["key"]: (self.instructions_first and r["kind"] == "instruction") for r in rows}
        ranked = sorted(score, key=lambda k: (not first[k], -score[k], self.tiebreak(k)))[:top_k]
        return self.result(self.hydrate([(k, score[k]) for k in ranked]), candidates=len(rows))


# =============================================================================================
# Personalized PageRank (HippoRAG)
# =============================================================================================


_GRAPH_LOCKS: dict[str, threading.Lock] = {}
_GRAPH_LOCKS_GUARD = threading.Lock()


def _graph_lock(name: str) -> threading.Lock:
    with _GRAPH_LOCKS_GUARD:
        return _GRAPH_LOCKS.setdefault(name, threading.Lock())


class PersonalizedPageRankRetriever(MemoryRetriever):
    """HippoRAG-style retrieval on one user's memory graph (Gutiérrez et al. 2024).

    1. Seeds: the top ``n_seeds`` memories by vector and by fulltext, and the top ``n_entities`` entities
       by vector and by fulltext, each weighted by its scaled score.
    2. ``gds.page_rank.stream(G, source_nodes=[(node, weight), …])`` on the partition's Cypher projection
       (:data:`kgx.memory.analytics.MEMORY_GRAPH`: memories, entities, evidence turns, entity relations;
       projected once per retriever and reused). That projection filters on ``source`` only: in this series a
       partition holds one user, so it is the user's graph. Seeds and ranked memories are scoped to the user.
    3. Memories ranked by ``mode="ppr"``: PageRank alone, or ``mode="hybrid"``: cosine + ``beta`` ×
       PageRank / max (notebook 26 §7's form).

    ``gds`` is a ``GraphDataScience`` client; call :meth:`close` (or drop ``<prefix>_*`` graphs) when done.
    """

    name = "ppr"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, gds: Any = None, prefix: str = "nb27",
                 n_seeds: int = 5, n_entities: int = 5, mode: str = "ppr", beta: float = 0.25,
                 damping: float = 0.85, entity_weight: float = 1.0, **kw: Any) -> None:
        super().__init__(driver, scope, embedder, **kw)
        if gds is None:
            raise ValueError("PersonalizedPageRankRetriever needs a GraphDataScience client (gds=)")
        self.gds, self.prefix = gds, prefix
        self.n_seeds, self.n_entities, self.mode, self.beta = n_seeds, n_entities, mode, beta
        self.damping, self.entity_weight = damping, entity_weight
        self._G: Any = None
        self._mem_gid: dict[str, int] = {}

    def graph_name(self) -> str:
        return f"{self.prefix}_ppr_{re.sub(r'[^A-Za-z0-9]', '_', self.scope.source)}"

    def graph(self) -> Any:
        """The projection, made on first use: get-or-create under a lock, so concurrent first calls (or two
        retrievers with the same graph name) share one projection instead of failing or dropping each other's."""
        if self._G is None:
            with _graph_lock(self.graph_name()):
                if self._G is None:
                    from kgx.memory import analytics

                    name = self.graph_name()
                    if self.gds.graph.exists(name):
                        G = self.gds.graph.get(name)
                    else:
                        G = analytics.project_memory_graph(self.gds, self.scope.source, name)[0]
                    keys = [r["key"] for r in self.q("MATCH (m:Memory {source: $source, user_id: $user_id}) RETURN elementId(m) AS key")]
                    self._mem_gid = self.internal_ids(keys)
                    self._G = G
        return self._G

    def internal_ids(self, keys: Sequence[str]) -> dict[str, int]:
        return {r["key"]: int(r["gid"]) for r in self.q(INTERNAL_IDS, keys=list(keys))}

    def close(self) -> None:
        with _graph_lock(self.graph_name()):
            if self._G is not None:
                self.gds.graph.drop(self.graph_name(), fail_if_missing=False)
                self._G = None

    def seeds(self, query_text: str, vector: Sequence[float]) -> dict[str, float]:
        """Seed element id → personalization weight (max over the lists it appears in)."""
        lists: list[tuple[list[tuple[str, float]], float]] = []
        if self.n_seeds:
            lists.append((self.vector_memories(vector, self.n_seeds), 1.0))
            lists.append((self.fulltext_memories(query_text, self.n_seeds), 1.0))
        if self.n_entities:
            ents = None
            if self.vector_search == "index":
                try:
                    ents = self.q(VECTOR_ENTITIES, vector=list(vector), k=self.n_entities)
                except neo4j.exceptions.DatabaseError as e:  # the entity index raised on SEARCH in notebook 25 §2.2
                    self.index_failed(e)
                    ents = None
            if ents is None:
                ents = self.q(EXACT_ENTITIES, vector=list(vector), k=self.n_entities)
            lists.append(([(r["key"], to_cosine(r["score"])) for r in ents], self.entity_weight))
            lists.append((self.keyword_hits(query_text, self.n_entities, "entity"), self.entity_weight))
        out: dict[str, float] = {}
        for hits, w in lists:
            for k, v in minmax(dict(hits)).items():
                out[k] = max(out.get(k, 0.0), w * (0.5 + 0.5 * v))  # the weakest seed of a list still counts half
        return out

    def get_search_results(self, query_text: str, top_k: int = 10) -> RawSearchResult:
        """Memories of this user ranked by Personalized PageRank from the question's seeds."""
        self.calls.append({"query_text": query_text, "top_k": top_k})
        G = self.graph()
        vector = self.embed(query_text)
        seeds = self.seeds(query_text, vector)
        gid = self.internal_ids(list(seeds))
        source_nodes = sorted((gid[k], float(w)) for k, w in seeds.items() if k in gid)
        if not source_nodes:
            return self.result([], seeds=0)
        pr = self.gds.page_rank.stream(G, source_nodes=source_nodes, damping_factor=self.damping, concurrency=1)
        score_of = dict(zip(pr.nodeId.astype(int), pr.score.astype(float)))
        ppr = {k: score_of.get(g, 0.0) for k, g in self._mem_gid.items()}
        top = max(ppr.values(), default=0.0) or 1.0
        if self.mode == "hybrid":
            cos = {r["key"]: r["cosine"] for r in self.exact_memories(vector)}
            final = {k: cos.get(k, 0.0) + self.beta * ppr[k] / top for k in ppr}
        else:
            final = {k: ppr[k] / top for k in ppr}
        ranked = sorted(final, key=lambda k: (-final[k], self.tiebreak(k)))[:top_k]
        items = self.hydrate([(k, final[k]) for k in ranked])
        for it in items:
            it["ppr"] = ppr.get(it["key"], 0.0) / top
            it["seed"] = it["key"] in seeds
        return self.result(items, seeds=len(source_nodes), seed_memories=sum(k in self._mem_gid for k in seeds))


# =============================================================================================
# Prize-collecting Steiner tree
# =============================================================================================


class SteinerRetriever(MemoryRetriever):
    """A connected subgraph around the question: ``gds.prize_steiner_tree`` on a per-query projection of
    the user's memories and entities (notebook 26 §9's prizes).

    GDS returned no tree for 6 of 52 DolphinBench requests in notebook 26, five of them where a tree
    clearly exists (a two-edge repro). When the stream is empty this retriever falls back to the text
    top-``top_k`` and says so in ``metadata["fallback"]``; :attr:`fallbacks` counts them and :attr:`reasons`
    splits them by ``prize_steiner_tree.stats``: ``one-node tree`` (1 effective node, the documented case: the
    stream lists edges) or ``empty solution`` (0 effective nodes).
    Tree memories are ranked by prize (query similarity); the entities that connect them are listed in
    each item's ``via``.
    """

    name = "steiner"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, gds: Any = None, prefix: str = "nb27",
                 ntop: int = 20, scale: float = 4.0, pad: bool = False, **kw: Any) -> None:
        super().__init__(driver, scope, embedder, **kw)
        if gds is None:
            raise ValueError("SteinerRetriever needs a GraphDataScience client (gds=)")
        self.gds, self.prefix, self.ntop, self.scale, self.pad = gds, prefix, ntop, scale, pad
        self.fallbacks = 0
        self.searches = 0
        self.reasons: dict[str, int] = {}

    def get_search_results(self, query_text: str, top_k: int = 10) -> RawSearchResult:
        """Memories of this user on the prize-collecting Steiner tree around the question."""
        self.calls.append({"query_text": query_text, "top_k": top_k})
        self.searches += 1
        vector = self.embed(query_text)
        rows = self.exact_memories(vector)
        if not rows:
            return self.result([], fallback=False, tree_nodes=0)
        sims = [(1 + r["cosine"]) / 2 for r in rows]  # back on the (1 + cos) / 2 scale of vector.similarity.cosine
        t = sims[min(self.ntop, len(sims)) - 1]
        top1 = sims[0]
        scale = self.scale / max(top1 - t, 1e-6)
        name = f"{self.prefix}_pcst_{uuid.uuid4().hex[:8]}"
        G, _ = self.gds.graph.project.cypher(PCST_PROJECTION, source=self.scope.source, user_id=self.scope.user_id,
                                             graph=name, vector=list(vector), t=float(t), scale=float(scale))
        try:
            st = self.gds.prize_steiner_tree.stream(G, prize_property="prize", relationship_weight_property="cost")
            stats = self.gds.prize_steiner_tree.stats(G, prize_property="prize", relationship_weight_property="cost")
        finally:
            G.drop()
        gids = {int(x) for x in set(st.nodeId) | set(st.parentId)} if len(st) else set()
        cos = {r["key"]: r["cosine"] for r in rows}
        fallback = not gids
        # stats: 1 effective node = the documented one-node tree (the stream lists edges, so it is empty);
        # 0 = no solution at all although prizes exist (notebook 26 §9's repro).
        effective = int(stats.effective_node_count)
        reason = "" if not fallback else ("one-node tree" if effective == 1 else "empty solution")
        via: dict[str, list[str]] = {}
        if fallback:
            self.fallbacks += 1
            self.reasons[reason] = self.reasons.get(reason, 0) + 1
            keys = [r["key"] for r in rows[:top_k]]
        else:
            nodes = self.q("""UNWIND $gids AS g MATCH (n) WHERE id(n) = g AND n.source = $source
                              RETURN elementId(n) AS key, n:Memory AS memory, n.name AS name""", gids=sorted(gids))
            mem_keys = {r["key"] for r in nodes if r["memory"]}
            names = {r["key"]: r["name"] for r in nodes if not r["memory"]}
            if names:
                for r in self.q("""UNWIND $keys AS key MATCH (m:Memory)-[:ABOUT]->(e) WHERE elementId(m) = key AND elementId(e) IN $ents
                                   RETURN key, collect(e.name) AS via""", keys=sorted(mem_keys), ents=sorted(names)):
                    via[r["key"]] = sorted(r["via"])
            keys = sorted(mem_keys, key=lambda k: (-cos.get(k, -1), self.tiebreak(k)))[:top_k]
            if self.pad and len(keys) < top_k:
                keys += [r["key"] for r in rows if r["key"] not in set(keys)][: top_k - len(keys)]
        items = self.hydrate([(k, cos.get(k, 0.0)) for k in keys])
        for it in items:
            it["via"] = via.get(it["key"], [])
        return self.result(items, fallback=fallback, fallback_reason=reason, effective_nodes=effective, tree_nodes=len(gids),
                           tree_memories=0 if fallback else len(keys))


# =============================================================================================
# A time window
# =============================================================================================


class TimeWindowRetriever(MemoryRetriever):
    """Memories (and, with ``roles``, turns) inside the date window a question names, for event-ordering
    and temporal questions.

    The window comes from ``as_of``/``until`` or the ``date_parser`` (relative dates resolved against the
    user's latest turn); a question with no window gets the whole history. Inside it, items are ranked by
    similarity, then picked round-robin across sessions (``spread``) so that a question whose evidence is
    spread over sessions is not answered from one. ``order="time"`` returns the pick in conversation order
    (what a prompt wants); ``order="relevance"`` keeps the pick order (what a budget cut wants).

    A parsed window can be wrong in a way that empties it: "next Saturday" resolved against the user's
    latest turn is a day after the conversation ended. With fewer than ``min_in_window`` memories inside,
    the window is dropped (``metadata["window_dropped"]``) and the whole history is searched.
    """

    name = "time_window"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, date_parser: Optional[DateParser] = None,
                 spread_sessions: bool = True, roles: Sequence[str] = (), max_chars: int = 300,
                 min_cosine: Optional[float] = None, pool: int = 60, min_in_window: int = 0, order: str = "time", **kw: Any) -> None:
        super().__init__(driver, scope, embedder, **kw)
        self.date_parser, self.spread_sessions, self.roles = date_parser, spread_sessions, list(roles)
        self.min_in_window, self.order = min_in_window, order
        self.max_chars, self.min_cosine, self.pool = max_chars, min_cosine, pool

    def window(self, query_text: str, as_of: Optional[str], until: Optional[str]) -> tuple[str, str, str]:
        if as_of:
            return "explicit", as_of, until or as_of
        if self.date_parser is not None:
            w = self.date_parser.parse(query_text, self.last_date())
            if w.kind != "none":
                return w.kind, w.start, w.end
        return "none", "0000-01-01", "9999-12-31"

    def get_search_results(self, query_text: str, top_k: int = 10, as_of: Optional[str] = None,
                           until: Optional[str] = None, order: Optional[str] = None) -> RawSearchResult:
        """This user's memories in a date window (from the question, or ``as_of``…``until``), spread over sessions."""
        order = order or self.order
        self.calls.append({"query_text": query_text, "top_k": top_k, "as_of": as_of, "until": until, "order": order})
        kind, start, end = self.window(query_text, as_of, until)
        vector = self.embed(query_text)
        everything = self.exact_memories(vector)
        rows = [r for r in everything if in_window(r["observed_at"], start, end) or in_window(r["valid_from"], start, end)]
        dropped = kind != "none" and len(rows) < self.min_in_window
        if dropped:
            kind, start, end, rows = "none", "0000-01-01", "9999-12-31", everything
        if self.min_cosine is not None:
            rows = [r for r in rows if r["cosine"] >= self.min_cosine]
        rows = rows[: self.pool] if self.pool else rows
        mem = self.hydrate([(r["key"], r["cosine"]) for r in rows], window=[start, end])
        msgs: list[dict[str, Any]] = []
        if self.roles:
            for r in self.q(WINDOW_MESSAGES, roles=self.roles, start=start, end=end, vector=list(vector))[: self.pool]:
                msgs.append({"type": "message", "key": r["key"], "role": r["role"], "ts": r["ts"], "text": r["text"],
                             "session": r["session"], "position": r["position"], "score": to_cosine(r["score"]),
                             "max_chars": self.max_chars, "retriever": self.name,
                             "source": self.scope.source, "user_id": self.scope.user_id})
        pool = sorted(mem + msgs, key=lambda x: (-(x["score"] or 0), self.tiebreak(x["key"])))
        by_key = {x["key"]: x for x in pool}
        keys = [x["key"] for x in pool]
        picked = spread(keys, {k: by_key[k].get("session") for k in keys}, top_k) if self.spread_sessions else keys[:top_k]
        items = [by_key[k] for k in picked]
        if order == "time":
            items.sort(key=lambda x: (str(x.get("ts") or ""), x.get("position") or 0, x["key"]))
        return self.result(items, window=kind, start=start, end=end, in_window=len(rows), window_dropped=dropped,
                           sessions=len({by_key[k].get("session") for k in picked}))


# =============================================================================================
# Turns
# =============================================================================================

VECTOR_MESSAGES = """CYPHER 25
MATCH (x:Message)
SEARCH x IN (VECTOR INDEX message_embedding FOR $vector WHERE x.source = $source AND x.user_id = $user_id LIMIT $k) SCORE AS score
RETURN x.id AS key, x.role AS role, x.ts AS ts, x.text AS text, x.session AS session, x.position AS position, score
ORDER BY score DESC, key"""

EXACT_MESSAGES = """
MATCH (x:Message {source: $source, user_id: $user_id}) WHERE x.embedding IS NOT NULL
RETURN x.id AS key, x.role AS role, x.ts AS ts, x.text AS text, x.session AS session, x.position AS position,
       vector.similarity.cosine(x.embedding, $vector) AS score ORDER BY score DESC, key LIMIT $k"""


class MessageSearchRetriever(MemoryRetriever):
    """Conversation turns by vector search (exact over the user's turns, or ``SEARCH`` with the scope in the
    index), as ``type="message"`` items
    (so the assembler files them under evidence, not facts). ``max_chars`` truncates the rendered text;
    the default keeps whole turns, as notebook 25's message retriever does."""

    name = "messages"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, max_chars: Optional[int] = None, **kw: Any) -> None:
        super().__init__(driver, scope, embedder, **kw)
        self.max_chars = max_chars

    def get_search_results(self, query_text: str, top_k: int = 10) -> RawSearchResult:
        """Turns of this user's conversations closest to the question."""
        self.calls.append({"query_text": query_text, "top_k": top_k})
        vector = list(self.embed(query_text))
        rows = None
        if self.vector_search == "index":
            try:
                rows = self.q(VECTOR_MESSAGES, vector=vector, k=int(top_k))
            except neo4j.exceptions.DatabaseError as e:  # the empty-filter DatabaseError (notebook 25 §2.2): exact scan instead
                self.index_failed(e)
                rows = None
        if rows is None:
            rows = self.q(EXACT_MESSAGES, vector=vector, k=int(top_k))
        items = [{"type": "message", "key": r["key"], "role": r["role"], "ts": r["ts"], "text": r["text"], "session": r["session"],
                  "position": r["position"], "score": to_cosine(r["score"]), "max_chars": self.max_chars, "retriever": self.name,
                  "source": self.scope.source, "user_id": self.scope.user_id} for r in rows]
        return self.result(items)


# =============================================================================================
# Topics
# =============================================================================================


class TopicRetriever(MemoryRetriever):
    """Notebook 26's ``TopicSummary`` communities: the ``topics`` summaries closest to the question, each
    followed by its most similar memories (``top_k`` memories in all, split across the topics).

    Topic summaries are embedded once per retriever with ``embedder`` (label + summary); nothing is written
    to the graph. A topic header item covers no turns: only rendered memories do.
    """

    name = "topic"

    def __init__(self, driver: Any, scope: Scope, embedder: Any = None, *, topics: int = 2, **kw: Any) -> None:
        super().__init__(driver, scope, embedder, **kw)
        self.n_topics = topics
        self._topics: Optional[list[dict[str, Any]]] = None

    def topic_rows(self) -> list[dict[str, Any]]:
        if self._topics is None:
            rows = self.q(TOPICS)
            for r in rows:
                r["vector"] = self.embed(f"{r['label']}: {r['summary']}")
            self._topics = rows
        return self._topics

    def get_search_results(self, query_text: str, top_k: int = 10, topics: Optional[int] = None) -> RawSearchResult:
        """The topic summaries of this user closest to the question, with their most relevant memories."""
        self.calls.append({"query_text": query_text, "top_k": top_k, "topics": topics})
        n = topics or self.n_topics
        vector = self.embed(query_text)
        rows = self.topic_rows()
        if not rows:
            return self.result([], topics=0)

        def cos(a: Sequence[float], b: Sequence[float]) -> float:
            na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
            return sum(x * y for x, y in zip(a, b)) / (na * nb or 1.0)

        ranked = sorted(rows, key=lambda r: (-cos(vector, r["vector"]), r["community"]))[:n]
        per = max(1, math.ceil(top_k / len(ranked)))
        items: list[dict[str, Any]] = []
        for t in ranked:
            members = self.q(TOPIC_MEMBERS, community=t["community"], vector=list(vector), k=per)
            mem = self.hydrate([(r["key"], to_cosine(r["score"])) for r in members], topic=t["label"])
            items.append({"type": "topic", "key": t["key"], "label": t["label"], "summary": t["summary"],
                          "score": cos(vector, t["vector"]), "retriever": self.name, "covers": [],
                          "source": self.scope.source, "user_id": self.scope.user_id})
            items += mem
        return self.result(items, topics=[t["label"] for t in ranked])


# =============================================================================================
# Fusion
# =============================================================================================


def _item_dict(item: RetrieverResultItem) -> dict[str, Any]:
    return {"content": item.content, **(item.metadata or {})}


class FusionRetriever(MemoryRetriever):
    """Reciprocal rank fusion over any graphrag retrievers bound to the same scope.

    Each member is called with ``query_text`` and ``top_k = fetch_k``; items are identified by
    ``metadata["key"]`` (the first member to return an item supplies its text). Then, optionally:

    * ``ga_weights=(relevance, recency, importance)``: rescore with :func:`ga_score`, relevance being the
      scaled RRF score and recency / importance notebook 26's properties (non-memory items get 0.5);
    * ``mmr_lambda``: diversify with :func:`mmr` on the memories' statement embeddings.
    """

    name = "fusion"

    def __init__(self, driver: Any, scope: Scope, members: Mapping[str, Retriever], *, weights: Optional[Mapping[str, float]] = None,
                 fetch_k: int = 20, rrf_k: int = 60, ga_weights: Optional[Sequence[float]] = None,
                 mmr_lambda: Optional[float] = None, name: Optional[str] = None, **kw: Any) -> None:
        super().__init__(driver, scope, None, **kw)
        self.members, self.weights = dict(members), dict(weights or {})
        self.fetch_k, self.rrf_k, self.ga_weights, self.mmr_lambda = fetch_k, rrf_k, ga_weights, mmr_lambda
        if name:
            self.name = name

    def member_items(self, query_text: str) -> dict[str, list[dict[str, Any]]]:
        out = {}
        for name, r in self.members.items():
            items = r.search(query_text=query_text, top_k=self.fetch_k).items
            out[name] = [_item_dict(i) for i in items if (i.metadata or {}).get("key")]
        return out

    def get_search_results(self, query_text: str, top_k: int = 10) -> RawSearchResult:
        """Fused results of every member retriever for this user."""
        self.calls.append({"query_text": query_text, "top_k": top_k})
        lists = self.member_items(query_text)
        names = list(lists)
        fused = rrf([[x["key"] for x in lists[n]] for n in names], k=self.rrf_k,
                    weights=[self.weights.get(n, 1.0) for n in names])
        first: dict[str, dict[str, Any]] = {}
        found_by: dict[str, list[str]] = defaultdict(list)
        for n in names:
            for x in lists[n]:
                first.setdefault(x["key"], x)
                found_by[x["key"]].append(n)
        score = dict(fused)
        if self.ga_weights is not None:
            rel = minmax(fused)
            score = {k: ga_score(rel[k], first[k].get("recency", 0.5) if first[k].get("type") == "memory" else 0.5,
                                 first[k].get("importance", 0.5) if first[k].get("type") == "memory" else 0.5,
                                 self.ga_weights) for k in fused}
        order = sorted(score, key=lambda k: (-score[k], str(first[k].get("statement") or first[k].get("content") or ""),
                                             str(first[k].get("observed_at") or ""), k))
        if self.mmr_lambda is not None:
            import numpy as np

            pool = order[: max(top_k * 3, top_k)]
            emb = self.embeddings([k for k in pool if first[k].get("type") == "memory"])
            norm = minmax({k: score[k] for k in pool})
            keys = [k for k in pool if k in emb]
            pos = {k: i for i, k in enumerate(keys)}
            mat = np.array([emb[k] for k in keys], dtype=float) if keys else np.zeros((0, 0))
            sims = mat @ mat.T if keys else mat

            def sim(a: str, b: str) -> float:
                ia, ib = pos.get(a), pos.get(b)
                return 0.0 if ia is None or ib is None else float(sims[ia, ib])

            order = mmr(pool, norm, sim, lam=self.mmr_lambda, top_k=top_k)
        items = []
        for k in order[:top_k]:
            it = dict(first[k])
            it.update(score=score[k], found_by=found_by[k], retriever=self.name, member=it.get("retriever"))
            items.append(it)
        return self.result(items, members=names)

    def embeddings(self, keys: Sequence[str]) -> dict[str, list[float]]:
        if not keys:
            return {}
        out = {}
        for r in self.q(MEMORY_EMBEDDINGS, keys=list(keys)):
            v = r["embedding"] or []
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out[r["key"]] = [x / n for x in v]
        return out


# =============================================================================================
# Routing
# =============================================================================================

#: The question types the router chooses between: BEAM's ten abilities plus DolphinBench's task requests.
QUESTION_TYPES = ("abstention", "contradiction_resolution", "event_ordering", "information_extraction",
                  "instruction_following", "knowledge_update", "multi_session_reasoning", "preference_following",
                  "summarization", "temporal_reasoning", "dolphin_task")

QUESTION_TYPE_HELP = {
    "abstention": "asks about a detail that may never have come up (the right answer may be 'I don't know')",
    "contradiction_resolution": "asks whether something is true when the user may have said both yes and no ('have I ever…')",
    "event_ordering": "asks for the order in which things came up or happened across conversations",
    "information_extraction": "asks for one specific detail the user or assistant said (a time, an amount, a choice)",
    "instruction_following": "asks for advice or information where a standing instruction about how to answer applies",
    "knowledge_update": "asks for the current value of something that changed over time (a budget, a time, a plan)",
    "multi_session_reasoning": "combines details from several conversations (counting, comparing, adding up)",
    "preference_following": "asks for suggestions or recommendations that should fit the user's preferences",
    "summarization": "asks for a summary of how something developed over the conversations",
    "temporal_reasoning": "asks about dates or durations (how many days between, when did X happen)",
    "dolphin_task": "asks the assistant to do something in an app (send a message, create a document or event, file a ticket)",
}


class RouteChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_type: Literal[QUESTION_TYPES]  # type: ignore[valid-type]


ROUTER_SYSTEM = """You route a user's message to their personal assistant to the right kind of memory lookup.
Choose the one type that best describes what the message needs from the assistant's memory of past conversations:
{types}"""


class QuestionRouter:
    """Question → one of :data:`QUESTION_TYPES`, by one strict-JSON call (the ``Literal`` enum is the
    choice set, so the answer is always a valid label). Memoised per question."""

    def __init__(self, llm: Any, types: Sequence[str] = QUESTION_TYPES) -> None:
        self.llm, self.types = llm, tuple(types)
        self.memo: dict[str, str] = {}
        self.errors: list[str] = []

    def messages(self, question: str) -> list[dict[str, str]]:
        types = "\n".join(f"- {t}: {QUESTION_TYPE_HELP[t]}" for t in self.types)
        return [{"role": "system", "content": ROUTER_SYSTEM.format(types=types)}, {"role": "user", "content": question}]

    def route(self, question: str) -> str:
        if question not in self.memo:
            try:
                resp = self.llm.invoke(self.messages(question), response_format=RouteChoice)
                self.memo[question] = RouteChoice.model_validate_json(resp.content).question_type
            except Exception as e:  # noqa: BLE001 — recorded; an unrouted question gets the default route
                self.errors.append(f"{type(e).__name__}: {e}"[:200])
                self.memo[question] = ""
        return self.memo[question]


class RoutedRetriever(MemoryRetriever):
    """Route the question (:class:`QuestionRouter`), then search with the retriever for that type
    (``routes[type]``, else ``routes["default"]``). The chosen type is in ``metadata["route"]``."""

    name = "routed"

    def __init__(self, driver: Any, scope: Scope, router: QuestionRouter, routes: Mapping[str, Retriever], **kw: Any) -> None:
        super().__init__(driver, scope, None, **kw)
        if "default" not in routes:
            raise ValueError("routes needs a 'default' entry")
        self.router, self.routes = router, dict(routes)

    def get_search_results(self, query_text: str, top_k: int = 10) -> RawSearchResult:
        """Search this user's memory with the retriever suited to the kind of question."""
        self.calls.append({"query_text": query_text, "top_k": top_k})
        route = self.router.route(query_text)
        r = self.routes.get(route) or self.routes["default"]
        items = [_item_dict(i) for i in r.search(query_text=query_text, top_k=top_k).items]
        for it in items:
            it.setdefault("member", it.get("retriever"))
            it["retriever"] = self.name
        return self.result(items, route=route or "default")
