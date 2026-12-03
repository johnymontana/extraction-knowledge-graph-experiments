"""Retrieval on the memory graph: graphrag's built-in retrievers with the series' fixes, the
retrieval queries that turn a memory into context, and the evaluation harness notebooks 25, 27
and 28 share.

Notebook 25 measures the built-ins; this module is what it found you need around them.

==============================  ===============================================================
piece                           what it is for
==============================  ===============================================================
:class:`Scope`                  one user's partition: ``source`` + ``user_id``, as ``filters``
                                (vector retrievers) or ``query_params`` (retrieval queries)
:func:`enable_in_index_filters` the notebook 18/19 workaround: graphrag 1.24 never sees a vector
                                index's filterable properties on Neo4j 2026.10, so a filtered
                                search never uses ``SEARCH``; this sets them from the server.
                                The factories return a guarded subclass that reruns a search on
                                the procedure path when an in-index filter matching no node
                                raises (:func:`is_empty_filter_error`, notebook 25 §2.2)
:func:`search_path`             which path a vector search took, from graphrag's own log lines
formatters                      ``record → RetrieverResultItem`` for memories, messages, entities
                                and the retrieval-query templates; every item carries
                                ``metadata["covers"]`` (the ``Message`` ids its content stands
                                for), ``source``, ``user_id`` and ``key`` (element id)
templates                       ``retrieval_query`` strings for ``VectorCypherRetriever``:
                                memory + evidence turns (± the assistant's reply), + memories
                                sharing an entity, + the supersession chain, + topic summary
:func:`lucene_escape`           a question as a literal fulltext query (``?`` is a wildcard)
:class:`ScopedRetriever`        a retriever with the user bound in code and only
                                ``query_text``/``top_k`` exposed — what ``convert_to_tool`` and
                                ``GraphRAG`` should see; also the over-fetch-then-filter fix for
                                ``HybridCypherRetriever``
harness                         :func:`beam_targets`, :func:`dolphin_targets`, :func:`evaluate`,
                                :func:`summarize`: evidence recall@k, hit@k, MRR@kmax, tokens@k,
                                foreign- and unknown-partition share, latency, for any callable
                                ``(Query) → items``
:func:`judge_rubric`            a BEAM probe's rubric, item by item, by a judge model
Text2Cypher                     :data:`MEMORY_SCHEMA_TEXT`, :data:`T2C_EXAMPLES`,
                                :func:`compare_rows`
Qdrant                          :func:`qdrant_points`: memories as points for an external store
==============================  ===============================================================

Gold, in the harness. **BEAM**: a probe's ``evidence`` turn ids (abstention probes have none and
are left out). **DolphinBench**: a test's required facts → their source and related message ids.
A retrieved item *hits* when one of the ids it covers is gold: a ``Message`` covers itself, a
``Memory`` the turns it was extracted from (``FROM_MESSAGE``, stored as ``evidence``), an entity
the turns it was mentioned in, and a retrieval-query item every turn whose memory it renders.
"""

from __future__ import annotations

import inspect
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Sequence

from neo4j_graphrag.retrievers.base import Retriever
from neo4j_graphrag.types import RawSearchResult, RetrieverResultItem
from pydantic import BaseModel, ConfigDict, Field

from kgx.memory import store

# =============================================================================================
# Scope
# =============================================================================================


@dataclass(frozen=True)
class Scope:
    """One user's memory: the partition and the user id. Filter on both (notebook 21 lessons)."""

    source: str
    user_id: str

    def filters(self, **extra: Any) -> dict[str, Any]:
        """graphrag ``filters`` for a vector retriever: an AND of equalities, ``SEARCH``-compatible."""
        return {"source": self.source, "user_id": self.user_id, **extra}

    def params(self, **extra: Any) -> dict[str, Any]:
        """``query_params`` for a ``retrieval_query`` that scopes with ``$source`` / ``$user_id``."""
        return {"source": self.source, "user_id": self.user_id, **extra}


def scope_for(source: str) -> Scope:
    """``beam:15`` → user ``beam-user-15``; ``dolphin:alex`` → ``dolphin-alex``; namespaces kept
    (``nb23/beam:15`` → ``nb23/beam-user-15``), as :mod:`kgx.memory.conversation` names them."""
    ns, sep, part = source.rpartition("/")
    prefix = f"{ns}/" if sep else ""
    kind, _, name = part.partition(":")
    if kind == "beam":
        return Scope(source, f"{prefix}beam-user-{name}")
    if kind == "dolphin":
        return Scope(source, f"{prefix}dolphin-{name}")
    raise ValueError(f"no user convention for partition {source!r}")


# =============================================================================================
# The SEARCH-clause fix and path detection
# =============================================================================================


def index_name_of(retriever: Any) -> str:
    return getattr(retriever, "index_name", None) or getattr(retriever, "vector_index_name")


def enable_in_index_filters(retriever: Any, drv: Any) -> list[str]:
    """Give a vector retriever the filterable properties its index really declares.

    graphrag 1.24's ``_fetch_index_infos`` reads ``options.indexConfig["vector.filterable_properties"]``;
    Neo4j 2026.10 lists them in ``SHOW VECTOR INDEXES``' ``properties`` column instead, so the
    retriever sees ``[]`` and every filtered search takes the brute-force procedure path
    (notebooks 18 §6.1, 19 §6). This sets the private ``_filterable_properties`` — there is no public way.
    """
    from kgx.memory.lexical import filterable_properties

    props = filterable_properties(drv, index_name_of(retriever))
    retriever._filterable_properties = props
    return props


#: Substrings of graphrag's vector-retriever log lines → the path the search took.
_PATHS = (
    ("not compatible with SEARCH", "procedure (operator)"),
    ("not declared as filterable", "procedure (not filterable)"),
    ("SEARCH clause failed", "SEARCH → error → procedure"),
)


def search_path(lines: Iterable[str]) -> str:
    """Which path a graphrag vector search took, from the messages it logged (DEBUG level)."""
    lines = list(lines)
    for marker, path in _PATHS:
        if any(marker in m for m in lines):
            return path
    if any("Cypher query:" in m and "SEARCH node IN" in m for m in lines):
        return "SEARCH (in-index filter)" if any("SEARCH node IN" in m and " WHERE " in m.split("SEARCH node IN")[1].split("LIMIT")[0]
                                                  for m in lines) else "SEARCH (no filter)"
    return "procedure"


# =============================================================================================
# Formatting: record → RetrieverResultItem, with what each item covers
# =============================================================================================

#: The properties a memory retriever returns. Never ``node {.*}``: the analytic layer put 128
#: floats of ``fastrp`` on every memory (notebook 26).
MEMORY_PROPERTIES = ["statement", "kind", "observed_at", "current", "evidence", "source", "user_id"]
MESSAGE_PROPERTIES = ["id", "role", "ts", "text", "source", "user_id"]
ENTITY_PROPERTIES = ["name", "description", "source", "user_id"]


def _get(record: Any, key: str, default: Any = None) -> Any:
    try:
        value = record.get(key, default)
    except AttributeError:
        value = getattr(record, key, default)
    return default if value is None else value


def _day(value: Any) -> str:
    return str(value or "")[:10]


def memory_line(m: Mapping[str, Any]) -> str:
    """``[fact · 2024-06-20] The user …`` (``· superseded`` when no longer current)."""
    head = " · ".join(x for x in (m.get("kind") or "memory", _day(m.get("observed_at"))) if x)
    if m.get("current") is False:
        head += " · superseded"
    return f"[{head}] {m.get('statement', '')}"


def message_line(m: Mapping[str, Any], *, max_chars: Optional[int] = None) -> str:
    text = str(m.get("text") or "")
    if max_chars and len(text) > max_chars:
        text = text[:max_chars] + " […]"
    return f"[{_day(m.get('ts'))} · {m.get('role', '?')}] {text}"


def _meta(record: Any, node: Mapping[str, Any], covers: Iterable[str]) -> dict[str, Any]:
    return {"covers": list(dict.fromkeys(c for c in covers if c)),
            "source": node.get("source") if node else None, "user_id": node.get("user_id") if node else None,
            "key": _get(record, "elementId") or _get(record, "key"), "score": _get(record, "score")}


def format_memory(record: Any) -> Any:
    """``VectorRetriever(return_properties=MEMORY_PROPERTIES)`` record → one line per memory."""
    node = dict(_get(record, "node", {}))
    return RetrieverResultItem(content=memory_line(node), metadata=_meta(record, node, node.get("evidence") or []))


def format_message(record: Any) -> Any:
    node = dict(_get(record, "node", {}))
    return RetrieverResultItem(content=message_line(node), metadata=_meta(record, node, [node.get("id")]))


def format_entity(record: Any) -> Any:
    """Entities cover the turns they were mentioned in; a plain ``VectorRetriever`` record does not
    carry them, so ``covers`` comes from ``record["covers"]`` (the :data:`ENTITY` template) if present."""
    node = dict(_get(record, "node", {}))
    labels = [x for x in _get(record, "nodeLabels", []) if not x.startswith("__")]
    kind = f" ({labels[0]})" if labels else ""
    content = f"{node.get('name', '')}{kind}: {node.get('description', '')}".strip()
    return RetrieverResultItem(content=content, metadata=_meta(record, node, _get(record, "covers", [])))


def format_context(record: Any) -> Any:
    """The formatter for every template below: a memory line, then what the template added.

    Fields read (all optional but ``memory``): ``evidence`` [{id, role, ts, text}], ``replies``,
    ``related`` [memory maps with ``evidence``], ``superseded_by`` / ``supersedes`` [memory maps],
    ``topics`` [{label, summary}]. ``covers`` is the memory's evidence plus the evidence of every
    other memory rendered, plus the ids of every turn rendered.
    """
    m = dict(_get(record, "memory", {}))
    covers: list[str] = list(m.get("evidence") or [])
    lines: list[str] = []
    newer = [dict(x) for x in _get(record, "superseded_by", [])]
    older = [dict(x) for x in _get(record, "supersedes", [])]
    if newer:
        n = newer[0]
        lines.append(f"[{m.get('kind', 'memory')}] was ({_day(m.get('observed_at'))}): {m.get('statement', '')}"
                     f" → now ({_day(n.get('observed_at'))}): {n.get('statement', '')}")
        for x in newer:
            covers += list(x.get("evidence") or [])
    else:
        lines.append(memory_line(m))
    for x in older:
        lines.append(f"    was ({_day(x.get('observed_at'))}): {x.get('statement', '')}")
        covers += list(x.get("evidence") or [])
    for turn in _get(record, "evidence", []):
        t = dict(turn)
        lines.append("    said " + message_line(t))
        covers.append(t.get("id"))
    for turn in _get(record, "replies", []):
        t = dict(turn)
        lines.append("    reply " + message_line(t))
        covers.append(t.get("id"))
    for x in _get(record, "related", []):
        r = dict(x)
        lines.append("    also " + memory_line(r))
        covers += list(r.get("evidence") or [])
    for t in _get(record, "topics", []):
        t = dict(t)
        lines.append(f"    topic «{t.get('label', '')}»: {t.get('summary', '')}")
    return RetrieverResultItem(content="\n".join(lines), metadata=_meta(record, m, covers))


# =============================================================================================
# retrieval_query templates (VectorCypherRetriever / HybridCypherRetriever)
# =============================================================================================
#
# In scope: ``node`` and ``score``. Each template aggregates to ONE row per node and ends with
# ``ORDER BY score DESC``: an aggregation does not keep the index's order, and a template that
# returns one row per evidence turn returns more rows than top_k (notebook 18's example did).
# ``filters`` apply to ``node`` only; anything a template traverses to is scoped here, in Cypher.

_MEMORY_MAP = ("node {.statement, .kind, .observed_at, .current, .evidence, .valid_from, .valid_until, "
               ".source, .user_id}")
_RETURN = f"RETURN {_MEMORY_MAP} AS memory, elementId(node) AS key, score"

#: The memory alone, through the retrieval-query path (the baseline for the templates).
MEMORY = f"{_RETURN} ORDER BY score DESC"

#: Memory + the turns it was extracted from.
MEMORY_EVIDENCE = f"""
OPTIONAL MATCH (node)-[:FROM_MESSAGE]->(msg:Message)
WITH node, score, msg ORDER BY msg.ts, msg.position
WITH node, score, collect(msg {{.id, .role, .ts, .text}}) AS evidence
{_RETURN}, evidence ORDER BY score DESC
"""

#: Memory + its turns + the assistant's reply to each (BEAM's gold cites assistant turns too).
MEMORY_EVIDENCE_REPLY = f"""
OPTIONAL MATCH (node)-[:FROM_MESSAGE]->(msg:Message)
OPTIONAL MATCH (msg)-[:NEXT_MESSAGE]->(reply:Message {{role: 'assistant'}})
WITH node, score, msg, reply ORDER BY msg.ts, msg.position
WITH node, score, collect(DISTINCT msg {{.id, .role, .ts, .text}}) AS evidence,
     collect(DISTINCT reply {{.id, .role, .ts, .text}}) AS replies
{_RETURN}, evidence, replies ORDER BY score DESC
"""

#: Memory + up to ``$neighbours`` other current memories of the same user about the same entities,
#: most shared entities first, then most important.
MEMORY_NEIGHBOURS = f"""
OPTIONAL MATCH (node)-[:ABOUT]->(e:__Entity__)<-[:ABOUT]-(other:Memory)
WHERE other <> node AND other.source = node.source AND other.user_id = node.user_id
  AND coalesce(other.current, true)
WITH node, score, other, count(DISTINCT e) AS shared
ORDER BY shared DESC, coalesce(other.importance, 0) DESC
WITH node, score, collect(other {{.statement, .kind, .observed_at, .current, .evidence}})[..coalesce($neighbours, 3)] AS related
{_RETURN}, related ORDER BY score DESC
"""

#: Memory + the supersession chain: the current memories that replaced it (up to 4 hops), and the
#: ones it replaced directly. Rendered "was X → now Y".
MEMORY_HISTORY = f"""
OPTIONAL MATCH (newer:Memory)-[:SUPERSEDES*1..4]->(node) WHERE coalesce(newer.current, true)
OPTIONAL MATCH (node)-[:SUPERSEDES]->(older:Memory)
WITH node, score, collect(DISTINCT newer {{.statement, .kind, .observed_at, .evidence}}) AS superseded_by,
     collect(DISTINCT older {{.statement, .kind, .observed_at, .evidence}}) AS supersedes
{_RETURN}, superseded_by, supersedes ORDER BY score DESC
"""

#: Memory + the topic summary (notebook 26's Leiden communities) its entities belong to most.
MEMORY_TOPIC = f"""
OPTIONAL MATCH (node)-[:ABOUT]->(:__Entity__)-[:IN_TOPIC]->(t:TopicSummary)
WITH node, score, t, count(*) AS weight ORDER BY weight DESC
WITH node, score, collect(t {{.label, .summary}})[..1] AS topics
{_RETURN}, topics ORDER BY score DESC
"""

#: Entity + the turns it was mentioned in (for ``format_entity``).
ENTITY = """
OPTIONAL MATCH (node)-[:FROM_MESSAGE]->(msg:Message)
WITH node, score, collect(msg.id) AS covers
RETURN node {.name, .description, .source, .user_id} AS node, labels(node) AS nodeLabels,
       elementId(node) AS elementId, covers, score ORDER BY score DESC
"""

#: For ``HybridCypherRetriever``: keep only this user's nodes, then cut to ``$k``. The hybrid query
#: has already cut to ``top_k`` across the whole database, so ``top_k`` must be over-fetched.
HYBRID_SCOPED = f"""
WITH node, score WHERE node.source = $source AND node.user_id = $user_id
WITH node, score ORDER BY score DESC LIMIT $k
{_RETURN} ORDER BY score DESC
"""

TEMPLATES: dict[str, str] = {
    "memory": MEMORY, "evidence": MEMORY_EVIDENCE, "evidence+reply": MEMORY_EVIDENCE_REPLY,
    "neighbours": MEMORY_NEIGHBOURS, "history": MEMORY_HISTORY, "topic": MEMORY_TOPIC,
}


# =============================================================================================
# Factories
# =============================================================================================


def is_empty_filter_error(error: BaseException) -> bool:
    """The Neo4j 2026.10 error an in-index ``SEARCH`` filter raises when it matches no node.

    ``Neo.DatabaseError.Statement.ExecutionFailed`` with "Index 33554431 out of bounds for length N"
    (2^25 - 1, apparently a sentinel). Notebook 25 §2.2 hit it on all three series indexes for a
    scope with no nodes: a new user with no memories. graphrag's fallback only handles
    ``ClientError``, so the error reaches the caller.
    """
    import neo4j

    return (isinstance(error, neo4j.exceptions.DatabaseError)
            and getattr(error, "code", "") == "Neo.DatabaseError.Statement.ExecutionFailed"
            and "out of bounds" in str(getattr(error, "message", error)))


def _guarded(base: type) -> type:
    """``base`` (a graphrag vector retriever) whose filtered searches survive an empty filter.

    On :func:`is_empty_filter_error` the same search is rerun on the procedure path (exact scan of
    the nodes the filter matches, so an empty scope returns no records), and ``empty_filter_retries``
    counts it. The override keeps ``get_search_results``' signature (``functools.wraps``), so
    ``convert_to_tool`` and :class:`ScopedRetriever` see the same parameters as the base class.
    """
    import functools

    original = base.get_search_results

    @functools.wraps(original)
    def get_search_results(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return original(self, *args, **kwargs)
        except Exception as e:  # noqa: BLE001 — re-raised unless it is the empty-filter error
            if not (kwargs.get("filters") and is_empty_filter_error(e)):
                raise
            saved = self._filterable_properties
            self._filterable_properties = []  # the procedure path
            try:
                self.empty_filter_retries = getattr(self, "empty_filter_retries", 0) + 1
                return original(self, *args, **kwargs)
            finally:
                self._filterable_properties = saved

    return type(f"Guarded{base.__name__}", (base,), {"get_search_results": get_search_results,
                                                    "__doc__": base.__doc__})


_GUARDED: dict[type, type] = {}


def guarded_class(base: type) -> type:
    if base not in _GUARDED:
        _GUARDED[base] = _guarded(base)
    return _GUARDED[base]


def vector_retriever(drv: Any, index: str = store.MEMORY_VECTOR, embedder: Any = None, *,
                     return_properties: Optional[list[str]] = None, result_formatter: Optional[Callable] = None,
                     in_index_filters: bool = True) -> Any:
    """A ``VectorRetriever`` with explicit ``return_properties`` and a formatter that records what
    each item covers. ``in_index_filters`` applies :func:`enable_in_index_filters`, and then the
    retriever is the guarded subclass (:func:`_guarded`): an empty scope returns nothing instead of
    raising."""
    from neo4j_graphrag.retrievers import VectorRetriever

    defaults = {store.MEMORY_VECTOR: (MEMORY_PROPERTIES, format_memory),
                store.MESSAGE_VECTOR: (MESSAGE_PROPERTIES, format_message),
                store.ENTITY_VECTOR: (ENTITY_PROPERTIES, format_entity)}
    props, fmt = defaults.get(index, (None, None))
    cls = guarded_class(VectorRetriever) if in_index_filters else VectorRetriever
    r = cls(drv, index, embedder, return_properties=return_properties or props, result_formatter=result_formatter or fmt)
    if in_index_filters:
        enable_in_index_filters(r, drv)
    return r


def vector_cypher_retriever(drv: Any, template: str, index: str = store.MEMORY_VECTOR, embedder: Any = None, *,
                            result_formatter: Optional[Callable] = None, in_index_filters: bool = True) -> Any:
    """A ``VectorCypherRetriever`` on ``template``; guarded like :func:`vector_retriever`."""
    from neo4j_graphrag.retrievers import VectorCypherRetriever

    cls = guarded_class(VectorCypherRetriever) if in_index_filters else VectorCypherRetriever
    r = cls(drv, index, template, embedder, result_formatter=result_formatter or format_context)
    if in_index_filters:
        enable_in_index_filters(r, drv)
    return r


_LUCENE_SPECIAL = re.compile(r'([+\-!(){}\[\]^"~*?:\\/]|&&|\|\|)')


def lucene_escape(text: str) -> str:
    """A string as a literal Lucene query: every special character escaped.

    ``db.index.fulltext.queryNodes`` parses its argument as Lucene syntax, and graphrag's hybrid
    retrievers pass the question straight in. A trailing ``?`` is a one-character wildcard
    (``budget?`` matches ``budgets`` but not ``budget``), ``:`` names a field, and an unbalanced
    quote or bracket is a ``ParseException``. ``AND``/``OR``/``NOT`` in capitals are operators, so
    they are lower-cased.
    """
    out = _LUCENE_SPECIAL.sub(r"\\\1", text)
    return re.sub(r"\b(AND|OR|NOT)\b", lambda m: m.group(1).lower(), out)


class ScopedRetriever(Retriever):
    """A retriever with one user's scope bound in code.

    ``get_search_results(query_text, top_k)`` is all a caller — ``GraphRAG``, a ``Tool`` made by
    ``convert_to_tool``, an agent — can pass. The scope reaches the inner retriever as ``filters``
    (vector retrievers), ``query_params`` (retrieval queries) or ``prompt_params``
    (``Text2CypherRetriever`` with a ``{user_id}`` prompt), whichever its signature accepts.

    ``overfetch`` asks the inner retriever for ``top_k × overfetch`` and passes ``k = top_k`` as a
    query parameter, for :data:`HYBRID_SCOPED`: the fix for ``HybridCypherRetriever`` cutting to
    top_k before its retrieval query can filter. ``vectors`` maps query text → a precomputed
    embedding (looked up by the unescaped text), so a benchmark times the database alone; a vector
    retriever then gets the vector instead of the text. ``escape`` passes the query text through
    :func:`lucene_escape` (for the fulltext half of a hybrid; give ``vectors`` too, or the escaped
    text is what gets embedded; without either, the original text is embedded with the inner
    retriever's embedder). Results are cut to ``top_k`` whatever the inner retriever returned
    (``metadata["rows"]`` keeps the uncut count). ``search_kwargs`` are passed through (``ranker``, ``alpha``,
    ``effective_search_ratio``).
    """

    VERIFY_NEO4J_VERSION = False

    def __init__(self, inner: Any, scope: Scope, *, filters: Optional[dict[str, Any]] = None,
                 params: Optional[dict[str, Any]] = None, overfetch: int = 1,
                 vectors: Optional[Mapping[str, Sequence[float]]] = None, escape: bool = False,
                 search_kwargs: Optional[dict[str, Any]] = None) -> None:
        super().__init__(inner.driver, getattr(inner, "neo4j_database", None))
        self.inner, self.scope = inner, scope
        self.extra_filters, self.extra_params = dict(filters or {}), dict(params or {})
        self.overfetch, self.vectors, self.escape = overfetch, dict(vectors or {}), escape
        self.search_kwargs = dict(search_kwargs or {})
        self._accepts = set(inspect.signature(inner.get_search_results).parameters)
        self.calls: list[dict[str, Any]] = []

    def get_result_formatter(self) -> Callable:
        return self.inner.get_result_formatter()

    def inner_kwargs(self, query_text: str, top_k: int) -> dict[str, Any]:
        """The keyword arguments the inner retriever gets for one search."""
        kw: dict[str, Any] = {"query_text": lucene_escape(query_text) if self.escape else query_text,
                              **self.search_kwargs}
        if "top_k" in self._accepts:
            kw["top_k"] = top_k * self.overfetch
        if "query_vector" in self._accepts:
            vector = self.vectors.get(query_text)
            if vector is None and self.escape and getattr(self.inner, "embedder", None) is not None:
                # the fulltext half gets the escaped text; the vector half must embed the original
                vector = self.inner.embedder.embed_query(query_text)
            if vector is not None:
                kw["query_vector"] = list(vector)
                if "ranker" not in self._accepts:  # vector retrievers take exactly one of text and vector
                    del kw["query_text"]
        if "filters" in self._accepts:
            kw["filters"] = self.scope.filters(**self.extra_filters)
        if "query_params" in self._accepts:
            kw["query_params"] = self.scope.params(k=top_k, **self.extra_params)
        if "prompt_params" in self._accepts:
            kw["prompt_params"] = {"user_id": self.scope.user_id, "source": self.scope.source, **self.extra_params}
        return kw

    def get_search_results(self, query_text: str, top_k: int = 10) -> RawSearchResult:
        """Search this user's memory for ``query_text``; at most ``top_k`` results."""
        self.calls.append({"query_text": query_text, "top_k": top_k})
        raw = self.inner.get_search_results(**self.inner_kwargs(query_text, top_k))
        records = list(raw.records)
        # every inner retriever is cut to top_k, Text2Cypher included (its query may return hundreds of rows)
        meta = {**(raw.metadata or {}), "scope": self.scope.source, "rows": len(records)}
        return RawSearchResult(records=records[:top_k], metadata=meta)


# =============================================================================================
# The evaluation harness
# =============================================================================================


@dataclass
class Query:
    """What a retriever under test receives: the text, its embedding (precomputed, so latency is the
    database's), and the scope it must stay inside."""

    text: str
    scope: Scope
    vector: Optional[list[float]] = field(default=None, repr=False)


@dataclass
class Target:
    """One query with gold: the ``Message`` ids that answer it."""

    id: str
    dataset: Literal["beam", "dolphin"]
    group: str  # BEAM ability, or DolphinBench test id
    query: Query
    gold: frozenset[str]
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Item:
    """One retrieved thing, as the harness scores it."""

    content: str
    covers: tuple[str, ...] = ()
    source: Optional[str] = None
    user_id: Optional[str] = None
    key: Optional[str] = None
    score: Optional[float] = None


def as_item(x: Any) -> Item:
    """An :class:`Item` from a graphrag ``RetrieverResultItem`` (``metadata["covers"]``…) or an Item."""
    if isinstance(x, Item):
        return x
    meta = getattr(x, "metadata", None) or {}
    return Item(content=str(getattr(x, "content", x)), covers=tuple(meta.get("covers") or ()),
                source=meta.get("source"), user_id=meta.get("user_id"), key=meta.get("key"), score=meta.get("score"))


def beam_targets(conv_ids: Sequence[str] = ("15", "16", "11", "17"), *, embed: Optional[Callable[[str], list[float]]] = None,
                 ns: Optional[str] = None) -> list[Target]:
    """Every BEAM probe with gold evidence turns, one :class:`Target` each (abstention has none)."""
    from kgx import bench
    from kgx.memory.evaluate import beam_message_id

    out = []
    for cid in conv_ids:
        source = f"{ns}/beam:{cid}" if ns else f"beam:{cid}"
        scope = scope_for(source)
        for p in bench.beam_conversation(cid).probes:
            if not p.evidence:
                continue
            gold = frozenset(beam_message_id(cid, t, ns=ns) for t in p.evidence)
            q = Query(p.question, scope, embed(p.question) if embed else None)
            out.append(Target(f"{source}/{p.id}", "beam", p.ability, q, gold,
                              {"probe": p.id, "conv": cid, "answer": p.answer, "rubric": p.rubric}))
    return out


def dolphin_targets(persona: str = "alex", n_messages: int = 300, *, embed: Optional[Callable[[str], list[float]]] = None,
                    ns: Optional[str] = None) -> list[Target]:
    """Every DolphinBench test answerable from the first ``n_messages`` (``bench.dolphin_slice``):
    gold = the source and related messages of the facts it requires."""
    from kgx import bench
    from kgx.memory.evaluate import dolphin_message_id

    sl = bench.dolphin_slice(persona, n_messages)
    facts = {f.id: f for f in sl["facts"]}
    source = f"{ns}/dolphin:{persona}" if ns else f"dolphin:{persona}"
    scope = scope_for(source)
    out = []
    for t in sl["tests"]:
        gold = frozenset(dolphin_message_id(persona, m, ns=ns)
                         for f in t.required_facts for m in facts[f].sources + facts[f].related)
        q = Query(t.request, scope, embed(t.request) if embed else None)
        out.append(Target(f"{source}/{t.id}", "dolphin", t.id, q, gold,
                          {"required_facts": t.required_facts, "date": t.date}))
    return out


def score_ranking(items: Sequence[Any], gold: Iterable[str], ks: Sequence[int], *, source: Optional[str] = None,
                  count_tokens: Callable[[str], int] = len) -> dict[str, Any]:
    """Score one ranking against gold ``Message`` ids, at each k in ``ks``.

    * ``recall@k`` — share of gold ids covered by the top k; ``hit@k`` — any covered;
    * ``tokens@k`` — tokens of the top k's text; ``covered@k`` — distinct ids the top k claim;
    * ``foreign@k`` — share of the top k from a partition other than ``source``;
      ``unknown@k`` — share with no partition at all (Text2Cypher rows, wrapped tool output), which
      cannot be checked and is reported rather than counted as in scope;
    * ``rr`` — reciprocal rank of the first item covering gold within the top ``max(ks)``
      (``rr_k`` records that k, so a mean is MRR@``max(ks)``).
    """
    gold = set(gold)
    items = [as_item(x) for x in items]
    kmax = max(ks)
    row: dict[str, Any] = {"n_items": len(items), "n_gold": len(gold)}
    first = next((i for i, it in enumerate(items[:kmax], 1) if gold & set(it.covers)), None)
    row["rr"] = 1.0 / first if first else 0.0
    row["rr_k"] = kmax
    seen: set[str] = set()
    tokens = foreign = unknown = prev = 0
    for k in sorted(ks):
        for it in items[prev:k]:
            seen.update(it.covers)
            tokens += count_tokens(it.content)
            if source is not None:
                foreign += int(it.source is not None and it.source != source)
                unknown += int(it.source is None)
        prev = k
        hit = len(gold & seen)
        n = min(k, len(items))
        row[f"recall@{k}"] = hit / len(gold) if gold else float("nan")
        row[f"hit@{k}"] = float(hit > 0)
        row[f"tokens@{k}"] = tokens
        row[f"foreign@{k}"] = foreign / n if n else 0.0
        row[f"unknown@{k}"] = unknown / n if n else 0.0
        row[f"covered@{k}"] = len(seen)
    return row


def evaluate(retrieve_fn: Callable[[Query], Sequence[Any]], targets: Sequence[Target], *,
             ks: Sequence[int] = (1, 3, 5, 10, 20), name: str = "", count_tokens: Optional[Callable[[str], int]] = None,
             catch: bool = True) -> Any:
    """Run ``retrieve_fn`` on every target and score it: one row per target (a DataFrame).

    ``retrieve_fn(query)`` returns items best first — graphrag ``RetrieverResultItem``s whose
    ``metadata["covers"]`` lists the ``Message`` ids they stand for, or :class:`Item`s. It should
    return at least ``max(ks)`` items. ``ms`` is the wall-clock time of the call. Exceptions are
    recorded in ``error`` (and the target scores zero) unless ``catch`` is False.
    """
    import pandas as pd

    if count_tokens is None:
        from kgx.bench import tokens as count_tokens  # type: ignore[no-redef]
    rows = []
    for t in targets:
        t0 = time.perf_counter()
        err = ""
        try:
            items = list(retrieve_fn(t.query))
        except Exception as e:  # noqa: BLE001 — recorded, not hidden
            if not catch:
                raise
            items, err = [], f"{type(e).__name__}: {e}"[:300]
        ms = (time.perf_counter() - t0) * 1000
        rows.append({"config": name, "target": t.id, "dataset": t.dataset, "group": t.group, "source": t.query.scope.source,
                     **score_ranking(items, t.gold, ks, source=t.query.scope.source, count_tokens=count_tokens),
                     "ms": ms, "error": err})
    return pd.DataFrame(rows)


def summarize(df: Any, by: Sequence[str] = ("config", "dataset"), *, ks: Sequence[int] = (5, 10),
              extra: Sequence[str] = ()) -> Any:
    """Mean recall@k / hit@k / MRR@kmax / tokens@k (and ``extra`` columns), median latency, error
    count and n, grouped by ``by``. The MRR column is named after the depth it was computed to."""
    cols = [f"recall@{k}" for k in ks] + [f"hit@{k}" for k in ks] + ["rr"] + [f"tokens@{k}" for k in ks] + list(extra)
    cols = [c for c in cols if c in df]
    kmax = int(df["rr_k"].max()) if "rr_k" in df and len(df) else None
    g = df.groupby(list(by))
    out = g[cols].mean().rename(columns={"rr": f"MRR@{kmax}" if kmax else "MRR"})
    out["ms (median)"] = g["ms"].median()
    out["errors"] = g["error"].apply(lambda s: int((s != "").sum()))
    out["n"] = g.size()
    return out


# =============================================================================================
# BEAM rubric judge
# =============================================================================================


class RubricItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    item: int = Field(description="The rubric item's number, starting at 1")
    verdict: Literal["met", "partial", "missed"]
    reason: str = Field(description="Under 20 words")


class RubricVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[RubricItem]


RUBRIC_SYSTEM = """You grade an AI assistant's answer to a user's question against a rubric written for that question.
The assistant answered from its long-term memory of conversations with this user. Judge only what the answer says, item by item:
- met: the answer satisfies the rubric item (same meaning; wording does not matter).
- partial: the answer addresses the item but misses or gets wrong part of it.
- missed: the answer does not satisfy it, contradicts it, or says it does not know when the item expects content.
If a rubric item expects the assistant to say the information is not available, an answer that says so meets it, and an answer that invents details misses it.
Return one verdict per rubric item, in order."""


def rubric_prompt(question: str, answer: str, rubric: Sequence[str]) -> list[dict[str, str]]:
    items = "\n".join(f"{i}. {r}" for i, r in enumerate(rubric, 1))
    user = f"QUESTION:\n{question}\n\nRUBRIC:\n{items}\n\nANSWER:\n{answer}"
    return [{"role": "system", "content": RUBRIC_SYSTEM}, {"role": "user", "content": user}]


async def judge_rubric(llm: Any, question: str, answer: str, rubric: Sequence[str]) -> RubricVerdict:
    """One strict-JSON call: a verdict per rubric item. An empty rubric is not judged."""
    if not rubric:
        return RubricVerdict(items=[])
    response = await llm.ainvoke(rubric_prompt(question, answer, rubric), response_format=RubricVerdict)
    return RubricVerdict.model_validate_json(response.content)


RUBRIC_POINTS = {"met": 1.0, "partial": 0.5, "missed": 0.0}


def rubric_score(verdict: RubricVerdict, n_items: int) -> float:
    """Mean points over the rubric's ``n_items`` (met 1, partial ½, missed 0); an item the judge
    skipped scores 0, a duplicate counts once."""
    if n_items <= 0:
        return float("nan")
    points: dict[int, float] = {}
    for v in verdict.items:
        if 1 <= v.item <= n_items and v.item not in points:
            points[v.item] = RUBRIC_POINTS[v.verdict]
    return sum(points.values()) / n_items


# =============================================================================================
# Text2Cypher on the memory model
# =============================================================================================

#: The memory model's schema, written once, for ``Text2CypherRetriever(neo4j_schema=...)``. Not
#: ``get_schema(drv)``: that describes every partition and notebook in the database, changes
#: whenever any of them writes, and so can never be replayed from a cache (notebook 18 §5.2).
MEMORY_SCHEMA_TEXT = """Node properties:
User {id: STRING, source: STRING}
Memory {statement: STRING, kind: STRING, aspect: STRING, value: STRING, observed_at: STRING, valid_from: STRING, valid_until: STRING, current: BOOLEAN, polarity: STRING, certainty: STRING, user_id: STRING, source: STRING}
Message {id: STRING, role: STRING, text: STRING, ts: STRING, session: STRING, user_id: STRING, source: STRING}
Session {id: STRING, title: STRING, started_at: STRING, user_id: STRING, source: STRING}
__Entity__ {name: STRING, description: STRING, user_id: STRING, source: STRING}
TopicSummary {label: STRING, summary: STRING, user_id: STRING, source: STRING}
Relationship properties:
SUPERSEDES {reason: STRING, at: STRING}
The relationships:
(:User)-[:HAS_MEMORY]->(:Memory)
(:Memory)-[:FROM_MESSAGE]->(:Message)
(:Memory)-[:ABOUT]->(:__Entity__)
(:Memory)-[:SUPERSEDES]->(:Memory)
(:Memory)-[:CONTRADICTS]->(:Memory)
(:Message)-[:IN_SESSION]->(:Session)
(:Message)-[:NEXT_MESSAGE]->(:Message)
(:__Entity__)-[:IN_TOPIC]->(:TopicSummary)
Notes:
Memory.kind is one of preference, decision, fact, goal, commitment, instruction.
Memory.observed_at, valid_from and valid_until are ISO dates ('2024-05-10'); valid_until is '' while still valid.
Memory.current is false once a later memory SUPERSEDES it. Entity nodes also carry one type label: Person, Organization, Place, Product, Project, Event, Artifact or Topic.
Every node has user_id and source (the partition); a query about the user must match both."""

#: Few-shot examples, in the ``Text2CypherTemplate`` ``examples`` slot. The user id is a literal: the
#: retriever runs the generated query with no parameters.
T2C_EXAMPLES = [
    "USER INPUT: 'How many preferences do I have?' (user_id 'u-1', source 'p:1')\n"
    "QUERY: MATCH (m:Memory {user_id: 'u-1', source: 'p:1', kind: 'preference'}) RETURN count(m) AS preferences",
    "USER INPUT: 'What did I decide about the venue?' (user_id 'u-1', source 'p:1')\n"
    "QUERY: MATCH (m:Memory {user_id: 'u-1', source: 'p:1', kind: 'decision', current: true}) WHERE toLower(m.statement) CONTAINS 'venue' "
    "RETURN m.statement AS statement, m.observed_at AS observed_at ORDER BY m.observed_at",
    "USER INPUT: 'What was my rent in March 2024?' (user_id 'u-1', source 'p:1')\n"
    "QUERY: MATCH (m:Memory {user_id: 'u-1', source: 'p:1'}) WHERE toLower(m.statement) CONTAINS 'rent' "
    "AND m.valid_from <= '2024-03-31' AND (m.valid_until = '' OR m.valid_until >= '2024-03-01') "
    "RETURN m.statement AS statement, m.valid_from AS valid_from, m.valid_until AS valid_until",
]

T2C_PROMPT = """Task: Generate one read-only Cypher statement that answers the user's question from their memory graph in Neo4j.

The question comes from the user whose user_id is '{user_id}', in the partition whose source is '{source}'. Every node pattern about memories, messages, sessions or entities must be restricted to both: {{user_id: '{user_id}', source: '{source}'}}. Write them as string literals: the query is executed with no parameters.

Schema:
{schema}

Examples:
{examples}

Question:
{query_text}

Do not use any properties or relationships not included in the schema.
Return only the Cypher statement, with no explanation and no triple backticks."""


def _norm(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, (list, tuple)):
        return tuple(_norm(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, _norm(x)) for k, x in v.items()))
    if isinstance(v, str):
        return v.strip()
    return v


def row_values(rows: Sequence[Mapping[str, Any]]) -> list[tuple[Any, ...]]:
    """Rows as tuples of normalised values, column names ignored, in column order."""
    return [tuple(_norm(v) for v in (r.values() if hasattr(r, "values") else r)) for r in rows]


def compare_rows(expected: Sequence[Mapping[str, Any]], got: Sequence[Mapping[str, Any]]) -> str:
    """``exact`` (same rows, any order, names ignored), ``superset`` (every expected value appears
    in the result, plus more), ``subset`` (some expected values missing, nothing extra), ``overlap``,
    ``differ`` or ``empty``. Values are compared as a set of scalars flattened out of the rows, so a
    query that returns an extra column (an id beside the statement) still counts as ``superset``."""
    if not got:
        return "empty" if expected else "exact"
    if sorted(map(repr, row_values(expected))) == sorted(map(repr, row_values(got))):
        return "exact"

    def flat(rows: Sequence[Mapping[str, Any]]) -> set[Any]:
        out: set[Any] = set()
        for row in row_values(rows):
            for v in row:
                out.update(v if isinstance(v, tuple) and v and not isinstance(v[0], tuple) else [v])
        return out

    e, g = flat(expected), flat(got)
    if e == g:
        return "exact"
    if e <= g:
        return "superset"
    if g <= e:
        return "subset"
    return "overlap" if e & g else "differ"


# =============================================================================================
# An external vector store (Qdrant)
# =============================================================================================


def point_id(key: str) -> str:
    """A stable Qdrant point id (Qdrant takes ints or UUIDs) from a Neo4j element id or any key."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def qdrant_points(rows: Iterable[Mapping[str, Any]], *, vector: str = "embedding",
                  payload: Sequence[str] = ("eid", "statement", "source", "user_id", "kind", "current")) -> list[Any]:
    """Memory rows (``{eid, embedding, statement, source, user_id, …}``) as ``PointStruct``s whose
    payload carries the keys a join back to Neo4j and a scoped search need."""
    from qdrant_client.models import PointStruct

    return [PointStruct(id=point_id(str(r["eid"])), vector=list(r[vector]), payload={k: r.get(k) for k in payload})
            for r in rows]



def run(coro: Any) -> Any:
    """Run a coroutine from sync code, Jupyter's running loop included."""
    from kgx.memory.build import _run

    return _run(coro)


async def gather_judgments(llm: Any, jobs: Sequence[tuple[str, str, Sequence[str]]], limit: int = 8) -> list[RubricVerdict]:
    """``judge_rubric`` over ``(question, answer, rubric)`` jobs, ``limit`` at a time, in order."""
    from kgx.memory.evaluate import gather_limited

    return await gather_limited((judge_rubric(llm, q, a, r) for q, a, r in jobs), limit)

