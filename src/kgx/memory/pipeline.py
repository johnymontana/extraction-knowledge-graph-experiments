"""The memory write path on neo4j-graphrag's 1.x orchestrator (notebook 24).

``neo4j_graphrag.experimental.pipeline.Pipeline`` is the task-graph orchestrator behind
``SimpleKGPipeline`` and ``PipelineRunner`` configs. Its own docstring in 1.24 says it is
"scheduled for removal in 2.0" (``neo4j_graphrag.pipeline``'s module docstring), and #555 says
pipelines from config files will not be in 2.0 either. Notebook 29 moved the series' write path
to the dataflow DSL; this module is the same write path as a component graph, built the way the
orchestrator wants it, so the orchestrator can be measured on the whole thing::

    chunker ─┬─ memory_extractor ─┐
             └─ tool_extractor ───┴─ merger ─ embedder ─ [user_node] ─ [pruner] ─ writer
                                                     ─ link_users ─ resolver ─ supersession

==============================  ===============================================================
piece                           what it is
==============================  ===============================================================
:class:`EpisodeLoader`          a JSON episode file → an episode (for pipelines run from config)
:class:`EpisodeChunker`         an episode → ``TextChunks`` (one per turn), ``DocumentInfo``,
                                the tool calls by turn, and the scope (source, user, session)
:class:`PipelineMemoryExtractor`  ``MemoryExtractor`` that validates its inputs (the orchestrator
                                passes every upstream result as a ``model_dump()`` dict),
                                coerces config-file numbers, and reports each window as a
                                ``TASK_PROGRESS`` event through ``run_with_context``
:class:`ToolCallBranch`         ``ToolCallExtractor`` with the tool calls as a run input
:class:`GraphMerger`            fan-in: two ``Neo4jGraph`` results → one, de-duplicated
:class:`UserNode`               an in-graph ``(:User)-[:HAS_MEMORY]->`` (what graphrag's own
                                extractor produces), for the pruning demonstration
:class:`LinkUsers`              checks the writer's status (a ``FAILURE`` is returned as a value,
                                notebook 29) and turns it into an exception; then
                                ``store.link_users``
:class:`ResolveEntities`        notebook 22's ``VectorCandidateResolver``, scoped to the episode's
                                partition and user, run after every write
:class:`SupersedeMemories`      notebook 23's ``SupersessionResolver`` on the memories the write
                                added
:func:`memory_write_pipeline`   the components above, wired; :func:`pipeline_inputs` builds the
                                ``run`` data; :func:`run_episodes` runs it episode by episode
:func:`to_mermaid`              a flowchart generated from a pipeline's own graph and parameter
                                mapping (``draw()`` needs neo4j-viz and writes an ~8 MB page)
:class:`EventLog` / :func:`timeline`  an event callback and per-task start/end rows from it
:class:`ScopedMemoryWriter`, :class:`SpeakerTurnSplitter`, :class:`SpeakerAwareTemplate`
                                what ``SimpleKGPipeline`` needs to write into a partition
:class:`CachedOpenAILLM`, :class:`CachedBatchEmbeddings`  ``kgx.glm``-cached classes a config
                                file can name in ``class_``
:class:`LocalParquetDestination`, :func:`parquet_rows`, :func:`load_parquet`  ``ParquetWriter``
                                to a local directory, and back into Neo4j
==============================  ===============================================================
"""

from __future__ import annotations

import asyncio
import contextvars
import json
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from neo4j_graphrag.components.base import Component, DataModel, RunContext
from neo4j_graphrag.components.graph_pruning import GraphPruning
from neo4j_graphrag.components.kg_writer import KGWriterModel, ParquetWriter
from neo4j_graphrag.components.types import (
    DocumentInfo,
    LexicalGraphConfig,
    Neo4jGraph,
    Neo4jNode,
    Neo4jRelationship,
    TextChunk,
    TextChunks,
)
from neo4j_graphrag.generation.prompts import ERExtractionTemplate
from neo4j_graphrag.llm import OpenAILLM
from pydantic import validate_call

from kgx.memory import conversation as cv
from kgx.memory import store
from kgx.memory.extract import (
    CONVERSATION_LEXICAL_GRAPH,
    AtomicMemoryWriter,
    BatchOpenAIEmbeddings,
    CallRecord,
    GraphEmbedder,
    MemoryExtractor,
    MemoryWriter,
    ToolCallExtractor,
)
from kgx.memory.temporal import TemporalStats

LEXICAL_LABELS = {CONVERSATION_LEXICAL_GRAPH.document_node_label, CONVERSATION_LEXICAL_GRAPH.chunk_node_label}


# =============================================================================================
# Episodes in
# =============================================================================================


def episode_of(value: Any) -> cv.Episode:
    """An :class:`~kgx.memory.conversation.Episode`, from one or from its JSON form (``lexical``)."""
    from kgx.memory.lexical import episode_from_dict

    if isinstance(value, cv.Episode):
        return value
    if isinstance(value, Mapping):
        return episode_from_dict(dict(value))
    raise TypeError(f"expected an Episode or its dict form, got {type(value).__name__}")


class EpisodeData(DataModel):
    episode: dict[str, Any]


class EpisodeLoader(Component):
    """Read an episode written by ``kgx.memory.lexical.write_episode_json``."""

    async def run(self, filepath: str) -> EpisodeData:
        from kgx.memory.lexical import episode_from_dict, episode_to_dict

        ep = episode_from_dict(json.loads(Path(filepath).read_text()))
        return EpisodeData(episode=episode_to_dict(ep))


class EpisodeChunks(DataModel):
    """One episode, ready for the extractors: the chunks, the session, the tool calls, the scope."""

    chunks: TextChunks
    document_info: DocumentInfo
    tools: dict[str, list[dict[str, Any]]]
    scope: dict[str, str]


class EpisodeChunker(Component):
    """An episode (object or JSON dict) → one ``TextChunk`` per turn, plus what the rest needs.

    ``scope`` carries the partition (``source``), the user and the session id, so every later
    component can scope its reads and writes without being told again.
    """

    def __init__(self, roles: Sequence[str] | str = ("user", "assistant")) -> None:
        self.roles = tuple(roles.split(",")) if isinstance(roles, str) else tuple(roles)

    async def run(self, episode: Any) -> EpisodeChunks:
        ep = episode_of(episode)
        tools = {u.id: [{"name": t.name, "arguments": t.arguments, "result": t.result} for t in u.tool_uses]
                 for u in ep.utterances if u.tool_uses}
        return EpisodeChunks(chunks=cv.episode_chunks(ep, roles=self.roles), document_info=ep.document_info(),
                             tools=tools, scope={"source": ep.source, "user_id": ep.user_id, "session": ep.id})


# =============================================================================================
# Extraction branches
# =============================================================================================

#: The ``RunContext`` of the task currently running, so code deep inside a component can notify.
_RUN_CONTEXT: contextvars.ContextVar[RunContext | None] = contextvars.ContextVar("kgx_run_context", default=None)


async def notify(message: str, data: dict[str, Any]) -> None:
    """Send a ``TASK_PROGRESS`` event for the task running in this context (no-op outside one)."""
    ctx = _RUN_CONTEXT.get()
    if ctx is not None:
        await ctx.notify(message=message, data=data)


def _int(value: Any) -> int:
    """Config files turn every number into a float (``ParamConfig`` is ``float | str | ...``)."""
    return int(value) if isinstance(value, (int, float)) and float(value).is_integer() else value


class PipelineMemoryExtractor(MemoryExtractor):
    """``MemoryExtractor`` for the orchestrator.

    * Validates its inputs: a component downstream of another receives that component's result
      as a ``model_dump()`` dict, and ``MemoryExtractor.run`` reads ``chunks.chunks``.
    * Accepts config-file values: ``targets_per_call: 4`` arrives as ``4.0``, and a role list can
      only be written as a string (``"user"`` or ``"user,assistant"``). (``on_error: RAISE`` arrives
      as the string ``"RAISE"``; ``MemoryExtractor`` itself converts it since notebook 24.)
    * Implements ``run_with_context``, and sends one ``TASK_PROGRESS`` event per window.
    """

    def __init__(self, llm: Any, *, targets_per_call: Any = 4, context_turns: Any = 2,
                 target_roles: Sequence[str] | str = ("user",), context_chars: Any = 600, target_chars: Any = 4000,
                 max_concurrency: Any = 8, **kwargs: Any) -> None:
        roles = tuple(target_roles.split(",")) if isinstance(target_roles, str) else tuple(target_roles)
        super().__init__(llm, targets_per_call=_int(targets_per_call), context_turns=_int(context_turns),
                         target_roles=roles, context_chars=_int(context_chars), target_chars=_int(target_chars),
                         max_concurrency=_int(max_concurrency), **kwargs)

    async def extract_window(self, context: list[TextChunk], window: list[TextChunk]) -> CallRecord:
        record = await super().extract_window(context, window)
        result = record.result
        await notify("window extracted", {
            "targets": [t.rsplit(":", 1)[-1] for t in record.targets],
            "memories": len(result.memories) if result else 0,
            "entities": len(result.entities) if result else 0,
            "error": record.error,
        })
        return record

    @validate_call
    async def run_with_context(  # type: ignore[override]
        self,
        context_: RunContext,
        chunks: TextChunks,
        document_info: Optional[DocumentInfo] = None,
        lexical_graph_config: Optional[LexicalGraphConfig] = None,
    ) -> Neo4jGraph:
        token = _RUN_CONTEXT.set(context_)
        try:
            return await MemoryExtractor.run(self, chunks, document_info=document_info,
                                             lexical_graph_config=lexical_graph_config)
        finally:
            _RUN_CONTEXT.reset(token)

    @validate_call
    async def run(  # type: ignore[override]
        self,
        chunks: TextChunks,
        document_info: Optional[DocumentInfo] = None,
        lexical_graph_config: Optional[LexicalGraphConfig] = None,
        **kwargs: Any,
    ) -> Neo4jGraph:
        return await MemoryExtractor.run(self, chunks, document_info=document_info,
                                         lexical_graph_config=lexical_graph_config)


class ToolCallBranch(Component):
    """``ToolCallExtractor`` for a pipeline that runs many episodes: the tool calls are a run input.

    ``ToolCallExtractor`` takes an episode's tool calls in its constructor, which ties one
    instance to one episode. Here they arrive with the chunks. No lexical graph is built: the
    memory branch builds it, and :class:`GraphMerger` would only de-duplicate a second copy.
    """

    @validate_call
    async def run(self, chunks: TextChunks, tools: dict[str, list[dict[str, Any]]],
                  document_info: Optional[DocumentInfo] = None) -> Neo4jGraph:
        episode_tools = {uid: [cv.ToolUse(t["name"], t.get("arguments") or {}, t.get("result")) for t in uses]
                         for uid, uses in tools.items()}
        ex = ToolCallExtractor(episode_tools, create_lexical_graph=False)
        return await ex.run(chunks, document_info=document_info, lexical_graph_config=CONVERSATION_LEXICAL_GRAPH)


def merge_graphs(*graphs: Neo4jGraph | None) -> Neo4jGraph:
    """Concatenate graphs, keeping the first node per id and one relationship per (start, type, end)."""
    out = Neo4jGraph()
    seen_nodes: set[str] = set()
    seen_rels: set[tuple[str, str, str]] = set()
    for g in graphs:
        if g is None:
            continue
        for n in g.nodes:
            if n.id not in seen_nodes:
                seen_nodes.add(n.id)
                out.nodes.append(n)
        for r in g.relationships:
            key = (r.start_node_id, r.type, r.end_node_id)
            if key not in seen_rels:
                seen_rels.add(key)
                out.relationships.append(r)
    return out


class GraphMerger(Component):
    """Fan-in: the memory branch's graph and the tool branch's graph, as one."""

    @validate_call
    async def run(self, first: Neo4jGraph, second: Optional[Neo4jGraph] = None) -> Neo4jGraph:
        return merge_graphs(first, second)


class UserNode(Component):
    """Add one ``(:User)`` node and a ``HAS_MEMORY`` edge to every memory in the graph.

    This is the shape graphrag's own extractor produces (one user node per chunk, notebook 21),
    kept here to show what ``GraphPruning`` does to it. ``with_id=False`` leaves the node without
    properties, which the pruner removes whatever the schema says (``NO_PROPERTY_LEFT``), taking
    every ``HAS_MEMORY`` edge with it. The series' pipeline does not write this node: users are
    merged after the write by :class:`LinkUsers`, because the writer only ``CREATE``s.
    """

    def __init__(self, with_id: bool = True) -> None:
        self.with_id = with_id

    @validate_call
    async def run(self, graph: Neo4jGraph, scope: dict[str, str]) -> Neo4jGraph:
        uid = f"user:{scope.get('user_id', '')}"
        props: dict[str, Any] = {"id": scope.get("user_id", "")} if self.with_id else {}
        out = graph.model_copy(deep=True)
        out.nodes.append(Neo4jNode(id=uid, label=store.USER, properties=props))
        for n in graph.nodes:
            if n.label in MemoryWriter.MEMORY_LABEL_SET:
                out.relationships.append(Neo4jRelationship(start_node_id=uid, end_node_id=n.id, type=store.HAS_MEMORY))
        return out


# =============================================================================================
# After the write
# =============================================================================================


class WriteFailed(RuntimeError):
    """The writer returned ``status="FAILURE"``; the orchestrator would have carried on."""

    def __init__(self, session: str, error: str) -> None:
        super().__init__(f"write failed for {session}: {error}")
        self.session, self.error = session, error


class LinkResult(DataModel):
    write_status: str
    nodes_written: int = 0
    relationships_written: int = 0
    users: int = 0
    memories: int = 0


class LinkUsers(Component):
    """Check the writer's status, then hang the partition's memories off its ``User`` node.

    ``Neo4jWriter`` (and ``AtomicMemoryWriter``) catch a ``ClientError`` and return
    ``status="FAILURE"``: the task succeeds, and everything downstream runs on a write that did not
    happen. This component turns that value back into an exception.
    """

    def __init__(self, driver: Any, *, link: bool = True) -> None:
        self.driver = driver
        self.link = link

    @validate_call
    async def run(self, status: str, scope: dict[str, str], metadata: Optional[dict[str, Any]] = None) -> LinkResult:
        if status != "SUCCESS":
            raise WriteFailed(scope.get("session", "?"), str((metadata or {}).get("error", ""))[:500])
        stats = (metadata or {}).get("statistics") or {}
        out = LinkResult(write_status=status, nodes_written=int(stats.get("node_count", 0)),
                         relationships_written=int(stats.get("relationship_count", 0)))
        if self.link:
            res = await asyncio.to_thread(store.link_users, self.driver, scope["source"])
            out.users, out.memories = int(res["users"]), int(res["memories"])
        return out


class ResolutionResult(DataModel):
    source: str
    method: str = ""
    entities_before: int = 0
    entities_after: int = 0
    mentions_stamped: int = 0
    pairs: int = 0
    llm_pairs: int = 0
    llm_failed: int = 0
    merges: int = 0
    identity_links: int = 0
    llm_usd: float = 0.0
    seconds: float = 0.0


class ResolveEntities(Component):
    """Notebook 22's resolver, after every write, on the episode's partition and user only.

    Stamps the mention layer for the new entity nodes (``resolve.stamp_mentions``), runs a fresh
    ``VectorCandidateResolver`` (scoped by ``source`` and ``user_id``; the vector candidates come
    from ``SEARCH`` with an in-index ``WHERE``), then links entities that are the user
    (``link_user_identity``). ``after`` exists only to order this task after another one.
    """

    def __init__(self, driver: Any, llm: Any = None, **resolver_kwargs: Any) -> None:
        self.driver, self.llm, self.kwargs = driver, llm, resolver_kwargs

    @validate_call
    async def run_with_context(self, context_: RunContext, scope: dict[str, str], after: Any = None) -> ResolutionResult:  # type: ignore[override]
        from kgx.memory import resolve

        started = time.perf_counter()
        source, user = scope["source"], scope.get("user_id")
        before = await asyncio.to_thread(resolve.entity_count, self.driver, source)
        stamped = await asyncio.to_thread(resolve.stamp_mentions, self.driver, source)
        await context_.notify(message="mentions stamped", data={"source": source, "mentions": stamped, "entities": before})
        resolver = resolve.VectorCandidateResolver(self.driver, source, user_id=user, llm=self.llm, **self.kwargs)
        await resolver.run()
        last = resolver.last
        await context_.notify(message="resolved", data={k: v for k, v in last.items() if isinstance(v, (int, float, str))})
        identity = await asyncio.to_thread(resolve.link_user_identity, self.driver, source, None, user_id=user)
        after_n = await asyncio.to_thread(resolve.entity_count, self.driver, source)
        return ResolutionResult(source=source, method=resolver.method, entities_before=before, entities_after=after_n,
                                mentions_stamped=stamped, pairs=int(last.get("pairs", 0)),
                                llm_pairs=int(last.get("llm_pairs", 0)), llm_failed=int(last.get("llm_failed", 0)),
                                merges=int(last.get("merges", 0)), identity_links=len(identity),
                                llm_usd=float(last.get("llm_usd", 0.0)), seconds=round(time.perf_counter() - started, 3))

    async def run(self, scope: dict[str, str], after: Any = None) -> ResolutionResult:
        return await self.run_with_context(RunContext(run_id="direct", task_name="resolver"), scope, after)


class SupersedeMemories(Component):
    """Notebook 23's ``SupersessionResolver`` on the memories not yet checked in the partition.

    A new resolver per run: ``SupersessionResolver`` caches the partition's embeddings on first
    use, so an instance kept across runs would not see the memories a later write adds.
    """

    def __init__(self, driver: Any, llm: Any = None, verifier: Any = None, **kwargs: Any) -> None:
        self.driver, self.llm, self.verifier, self.kwargs = driver, llm, verifier, kwargs

    @validate_call
    async def run_with_context(self, context_: RunContext, scope: dict[str, str], after: Any = None) -> TemporalStats:  # type: ignore[override]
        from kgx.memory import temporal

        resolver = temporal.SupersessionResolver(self.driver, self.llm, verifier=self.verifier, **self.kwargs)
        stats = await resolver.run(scope["source"])
        await context_.notify(message="superseded", data={"processed": stats.processed, "supersedes": stats.supersedes,
                                                          "closed": stats.closed})
        return stats

    async def run(self, scope: dict[str, str], after: Any = None) -> TemporalStats:
        return await self.run_with_context(RunContext(run_id="direct", task_name="supersession"), scope, after)


# =============================================================================================
# The pipeline
# =============================================================================================


def memory_write_pipeline(
    drv: Any,
    *,
    extractor: Any,
    embedder: Any = None,
    tools: bool = True,
    user_node: Optional[str] = None,
    pruning: bool = False,
    writer: Any = None,
    link: bool = True,
    resolver: Any = None,
    supersession: Any = None,
    callback: Any = None,
    result_store: Any = None,
) -> Any:
    """The series' memory write path as a ``neo4j_graphrag.experimental.pipeline.Pipeline``.

    ``extractor``: a :class:`PipelineMemoryExtractor`. ``embedder``: a ``BatchOpenAIEmbeddings``
    (``None`` skips embedding). ``tools``: add the tool-call branch and the merger.
    ``user_node``: ``"bare"`` or ``"id"`` adds a :class:`UserNode` before pruning. ``pruning``:
    add ``GraphPruning`` (its schema is a run input, see :func:`pipeline_inputs`). ``writer``:
    defaults to ``AtomicMemoryWriter`` (never the stock writer: notebook 29); ``False`` ends the
    pipeline before writing. ``link``: run ``store.link_users`` after a successful write.
    ``resolver`` / ``supersession``: :class:`ResolveEntities` / :class:`SupersedeMemories`, run in
    that order after the users are linked.
    """
    from neo4j_graphrag.experimental.pipeline import Pipeline

    pipe = Pipeline(store=result_store, callback=callback)
    pipe.add_component(EpisodeChunker(), "chunker")
    pipe.add_component(extractor, "memory_extractor")
    pipe.connect("chunker", "memory_extractor", {"chunks": "chunker.chunks", "document_info": "chunker.document_info"})
    upstream = "memory_extractor"
    if tools:
        pipe.add_component(ToolCallBranch(), "tool_extractor")
        pipe.connect("chunker", "tool_extractor", {"chunks": "chunker.chunks", "document_info": "chunker.document_info",
                                                    "tools": "chunker.tools"})
        pipe.add_component(GraphMerger(), "merger")
        pipe.connect("memory_extractor", "merger", {"first": "memory_extractor"})
        pipe.connect("tool_extractor", "merger", {"second": "tool_extractor"})
        upstream = "merger"
    if embedder is not None:
        pipe.add_component(GraphEmbedder(embedder), "embedder")
        pipe.connect(upstream, "embedder", {"graph": upstream})
        upstream = "embedder"
    if user_node is not None:
        pipe.add_component(UserNode(with_id=user_node == "id"), "user_node")
        pipe.connect(upstream, "user_node", {"graph": upstream, "scope": "chunker.scope"})
        upstream = "user_node"
    graph_ref = upstream
    if pruning:
        pipe.add_component(GraphPruning(), "pruner")
        pipe.connect(upstream, "pruner", {"graph": upstream})
        upstream, graph_ref = "pruner", "pruner.graph"
    if writer is False:
        return pipe
    pipe.add_component(writer if writer is not None else AtomicMemoryWriter(drv), "writer")
    pipe.connect(upstream, "writer", {"graph": graph_ref})
    pipe.add_component(LinkUsers(drv, link=link), "link_users")
    pipe.connect("writer", "link_users", {"status": "writer.status", "metadata": "writer.metadata", "scope": "chunker.scope"})
    last = "link_users"
    for name, comp in (("resolver", resolver), ("supersession", supersession)):
        if comp is not None:
            pipe.add_component(comp, name)
            pipe.connect(last, name, {"scope": "chunker.scope", "after": last})
            last = name
    return pipe


def pipeline_inputs(pipe: Any, episode: Any, *, schema: Any = None,
                    lexical_graph_config: LexicalGraphConfig = CONVERSATION_LEXICAL_GRAPH) -> dict[str, Any]:
    """The ``run`` data for :func:`memory_write_pipeline`: a fresh dict every call.

    ``Pipeline.run`` writes upstream results *into* the dict it is given (``component_inputs`` is
    the caller's own sub-dict), so a dict reused for a second run carries the first run's
    results, and the orchestrator warns that "user input will be ignored".
    """
    names = set(pipe._nodes)
    data: dict[str, Any] = {"chunker": {"episode": episode}}
    for name in ("memory_extractor", "writer", "pruner"):
        if name in names:
            data[name] = {"lexical_graph_config": lexical_graph_config}
    if "pruner" in names:
        data["pruner"]["schema"] = schema
    if "writer" in names and isinstance(pipe._nodes["writer"].component, ParquetWriter):
        data["writer"]["schema"] = schema
    return data


def session_exists(drv: Any, session_id: str) -> bool:
    return bool(store.query(drv, f"MATCH (s:{store.SESSION} {{id: $id}}) RETURN count(s) AS n", id=session_id)[0]["n"])


async def task_results(pipe: Any, run_id: str, names: Iterable[str] | None = None) -> dict[str, Any]:
    """Every task's stored result for one run (the result store keeps them all, not just leaves)."""
    out = {}
    for name in names or pipe._nodes:
        out[name] = await pipe.store.get_result_for_component(run_id, name)
    return out


async def run_episodes(pipe: Any, drv: Any, episodes: Iterable[Any], *, skip_existing: bool = True,
                       schema: Any = None) -> list[dict[str, Any]]:
    """Run the pipeline once per episode, in order. The orchestrator has no "already written"
    check, so the loop has one: an episode whose ``Session`` exists is skipped."""
    rows = []
    for ep in episodes:
        e = episode_of(ep)
        if skip_existing and drv is not None and session_exists(drv, e.id):
            rows.append({"episode": e.id, "run_id": None, "skipped": True})
            continue
        t0 = time.perf_counter()
        res = await pipe.run(pipeline_inputs(pipe, ep, schema=schema))
        rows.append({"episode": e.id, "run_id": res.run_id, "skipped": False, "seconds": round(time.perf_counter() - t0, 3)})
    return rows


# =============================================================================================
# Reading a pipeline: mermaid from its own structure
# =============================================================================================


def _mid(name: str) -> str:
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name)


def to_mermaid(pipe: Any, *, direction: str = "LR", run_data: Mapping[str, Iterable[str]] | None = None,
               show_ancestor_inputs: bool = True) -> str:
    """A mermaid ``flowchart`` generated from a pipeline's components, edges and parameter mapping.

    Solid arrows are edges that carry data, labelled with the inputs they fill (``out→in`` when
    the names differ); dotted ``order`` arrows are edges with no ``input_config``; dashed arrows are
    inputs read from an ancestor that is not a direct parent (``"chunker.scope"`` on the edge
    ``writer → link_users``). ``run_data`` adds the inputs supplied to ``run()``, per component.
    """
    pipe.validate_parameter_mapping()
    lines = [f"flowchart {direction}"]
    for name, node in pipe._nodes.items():
        lines.append(f'    {_mid(name)}["{name}<br/><i>{type(node.component).__name__}</i>"]')
    edges = {(e.start, e.end) for e in pipe._edges}
    labels: dict[tuple[str, str], list[str]] = defaultdict(list)
    for dst, params in pipe.param_mapping.items():
        for param, m in params.items():
            src, out = m["component"], m.get("param")
            labels[(src, dst)].append(param if not out or out == param else f"{out}→{param}")
    for e in pipe._edges:
        key = (e.start, e.end)
        if key in labels:
            lines.append(f'    {_mid(e.start)} -->|"{", ".join(sorted(labels[key]))}"| {_mid(e.end)}')
        else:
            lines.append(f"    {_mid(e.start)} -. order .-> {_mid(e.end)}")
    if show_ancestor_inputs:
        for (src, dst), ps in sorted(labels.items()):
            if (src, dst) not in edges:
                lines.append(f'    {_mid(src)} -.->|"{", ".join(sorted(ps))}"| {_mid(dst)}')
    for name, keys in (run_data or {}).items():
        keys = sorted(keys)
        if keys and name in pipe._nodes:
            label = ", ".join(keys) if len(keys) <= 3 else f"{', '.join(keys[:2])}, … ({len(keys)} fields)"
            lines.append(f'    in_{_mid(name)}(["run data: {label}"]) --> {_mid(name)}')
    return "\n".join(lines)


# =============================================================================================
# Events
# =============================================================================================


def _size(payload: Any) -> int:
    if payload is None:
        return 0
    return len(json.dumps(payload, default=str))


@dataclass
class EventLog:
    """A ``callback`` for ``Pipeline(callback=...)``: keeps every event as a row.

    ``payload_bytes`` is the JSON size of the event's payload: ``TASK_STARTED`` carries the task's
    inputs and ``TASK_FINISHED`` its result's ``model_dump()``, embeddings included.
    """

    events: list[dict[str, Any]] = field(default_factory=list)
    keep_payloads: bool = False

    async def __call__(self, event: Any) -> None:
        row = {"perf": time.perf_counter(), "ts": event.timestamp, "event": event.event_type.value,
               "run_id": event.run_id, "task": getattr(event, "task_name", None), "message": event.message,
               "payload_bytes": _size(event.payload)}
        if self.keep_payloads:
            row["payload"] = event.payload
        self.events.append(row)

    def frame(self) -> Any:
        import pandas as pd

        return pd.DataFrame(self.events)


def timeline(events: Sequence[Mapping[str, Any]]) -> Any:
    """Per (run, task): start and end in seconds from the run's ``PIPELINE_STARTED``, and progress counts."""
    import pandas as pd

    starts: dict[str, float] = {}
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for e in events:
        rid = e["run_id"]
        if e["event"] == "PIPELINE_STARTED":
            starts[rid] = e["perf"]
        t0 = starts.get(rid, e["perf"])
        if e["task"] is None:
            continue
        r = rows.setdefault((rid, e["task"]), {"run_id": rid, "task": e["task"], "start": None, "end": None,
                                               "progress": 0, "in_bytes": 0, "out_bytes": 0})
        if e["event"] == "TASK_STARTED":
            r["start"], r["in_bytes"] = e["perf"] - t0, e["payload_bytes"]
        elif e["event"] == "TASK_FINISHED":
            r["end"], r["out_bytes"] = e["perf"] - t0, e["payload_bytes"]
        elif e["event"] == "TASK_PROGRESS":
            r["progress"] += 1
    df = pd.DataFrame(list(rows.values()))
    if not df.empty:
        df["seconds"] = df["end"] - df["start"]
    return df


# =============================================================================================
# SimpleKGPipeline pieces
# =============================================================================================


class ScopedMemoryWriter(AtomicMemoryWriter):
    """``AtomicMemoryWriter`` that stamps a partition (``source``, ``user_id``) on every node it writes.

    ``SimpleKGPipeline`` builds its own chunks and its own extractor, neither of which knows the
    series' partitions, and the writer is the one component it lets you replace that sees every
    node. Nodes that already carry a ``source`` keep it.
    """

    def __init__(self, driver: Any, source: str = "", user_id: str = "", **kwargs: Any) -> None:
        super().__init__(driver, **kwargs)
        self.source, self.user_id = source, user_id

    @validate_call
    async def run(self, graph: Neo4jGraph, lexical_graph_config: LexicalGraphConfig = LexicalGraphConfig()) -> KGWriterModel:  # type: ignore[override]
        for n in graph.nodes:
            if self.source:
                n.properties.setdefault("source", self.source)
            if self.user_id:
                n.properties.setdefault("user_id", self.user_id)
        return await AtomicMemoryWriter.run(self, graph, lexical_graph_config)


class SpeakerTurnSplitter(cv.TurnSplitter):
    """``TurnSplitter`` (one chunk per turn of a rendered transcript) that writes the speaker and the
    date into each chunk's text: ``User (2024-03-12): …``.

    graphrag's extractor prompt contains ``chunk.text`` and nothing else, so without this the
    model never sees who spoke or when (notebook 20 §4). The format is notebook 21's
    ``user_chunks``. ``roles`` defaults to user turns only, the turns a memory extractor targets.
    """

    def __init__(self, window: Any = 1, stride: Any = None, roles: Sequence[str] | str = ("user",),
                 speaker_prefix: bool = True) -> None:
        roles = tuple(roles.split(",")) if isinstance(roles, str) else tuple(roles)
        super().__init__(window=_int(window), stride=_int(stride) if stride is not None else None, roles=roles)
        self.speaker_prefix = speaker_prefix

    def iter_chunks(self, text: str):  # type: ignore[override]
        for chunk in super().iter_chunks(text):
            meta = chunk.metadata or {}
            if self.speaker_prefix and self.window == 1 and meta.get("role"):
                chunk = TextChunk(text=f"{meta['role'].capitalize()} ({str(meta.get('ts', ''))[:10]}): {chunk.text}",
                                  index=chunk.index, metadata=meta, uid=chunk.uid)
            yield chunk


class SpeakerAwareTemplate(ERExtractionTemplate):
    """Notebook 21 §2's speaker-aware extraction prompt, verbatim (so its cached calls are reused)."""

    DEFAULT_TEMPLATE = """You extract a knowledge graph of what a personal assistant should remember about its user.

The input is ONE message from a conversation between a user and an assistant. The speaker is named before the colon.
- "User" is the person the assistant serves. Represent them as one node with id "user" and label "User".
- The user's preferences, decisions, facts, goals, commitments and instructions are nodes with those labels,
  linked from the user with HAS_MEMORY and to what they are about with ABOUT. Fill their properties so the meaning
  survives on its own: what was preferred over what, what changed, whether it is negated or tentative.
- Named people, organizations, places, products, projects, events, artifacts and topics are entity nodes.

Use only the following node types, relationship types and patterns:
{schema}

Assign a unique ID (string) to each node, and reuse it to define relationships.
Return the result as JSON:
{{"nodes": [{{"id": "0", "label": "Person", "properties": {{"name": "John"}}}}],
"relationships": [{{"type": "KNOWS", "start_node_id": "0", "end_node_id": "1", "properties": {{}}}}]}}
Return only the JSON object, without backticks.

Examples:
{examples}

Input message:

{text}
"""


# =============================================================================================
# Classes a config file can name
# =============================================================================================


class CachedOpenAILLM(OpenAILLM):
    """graphrag's ``OpenAILLM`` for one of ``kgx.glm``'s roles, with the cache underneath.

    The same object ``glm.llm(role)`` returns, as a class a ``PipelineRunner`` config can name:
    ``{class_: kgx.memory.pipeline.CachedOpenAILLM, params_: {role: extract}}``.
    """

    def __init__(self, role: str = "extract", model_name: Optional[str] = None, **model_params: Any) -> None:
        from kgx import glm

        params = {**glm.ROLE_PARAMS.get(role, {}), **model_params}
        super().__init__(model_name=model_name or glm.MODELS[role], model_params=params, api_key=glm._api_key())
        glm.wrap(self)


class CachedBatchEmbeddings(BatchOpenAIEmbeddings):
    """``BatchOpenAIEmbeddings`` with the ``kgx.glm`` cache, nameable from a config file."""

    def __init__(self, model: Optional[str] = None) -> None:
        from kgx import glm

        super().__init__(model=model or glm.MODELS["embed"], api_key=glm._api_key())
        glm.wrap(self)


# =============================================================================================
# Parquet out, and back in
# =============================================================================================


class LocalParquetDestination:
    """A ``ParquetOutputDestination`` (graphrag ships the protocol, not an implementation) for a
    local directory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    @property
    def output_path(self) -> str:
        return str(self.path)

    async def write(self, data: bytes, filename: str) -> None:
        (self.path / filename).write_bytes(data)


def parquet_writer(root: str | Path, *, prefix: str = "", clear: bool = True) -> ParquetWriter:
    """``ParquetWriter`` writing node files to ``root/nodes`` and relationship files to ``root/relationships``.

    ``FilenameCollisionHandler`` counts names in a *class-level* dict, so a second write of
    ``Fact.parquet`` to the same directory in one process becomes ``Fact_1.parquet``, even from a
    new writer instance. ``clear`` deletes the old files and resets that counter first.
    """
    from neo4j_graphrag.components.filename_collision_handler import FilenameCollisionHandler

    root = Path(root)
    if clear:
        for sub in ("nodes", "relationships"):
            for f in (root / sub).glob("*.parquet") if (root / sub).exists() else []:
                f.unlink()
        FilenameCollisionHandler.reset()
    return ParquetWriter(nodes_dest=LocalParquetDestination(root / "nodes"),
                         relationships_dest=LocalParquetDestination(root / "relationships"),
                         collision_handler=FilenameCollisionHandler(), prefix=prefix)


def parquet_rows(file_path: str | Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(str(file_path)).to_pylist()


def memory_labels(label: str) -> list[str]:
    """The labels ``MemoryWriter`` would give a node of this graphrag label."""
    if label in MemoryWriter.MEMORY_LABEL_SET:
        return [label, store.MEMORY]
    if label in LEXICAL_LABELS or label == "ToolCall":
        return [label]
    return [label, "__Entity__"]


def load_parquet(drv: Any, files: Sequence[Mapping[str, Any]], *, batch: int = 500) -> dict[str, int]:
    """Load ``ParquetWriter`` output (its ``metadata["files"]``) into Neo4j.

    Node rows carry ``__id__`` and a ``labels`` column; ``ParquetWriter`` labels every
    non-lexical node ``[label, "__Entity__"]``, memories included, so labels are recomputed the
    way ``MemoryWriter`` does (``:Memory`` for memories, no ``__Entity__`` on memories or tool
    calls). Relationship rows join on the key each file declares (``start_node_primary_keys``:
    ``id`` for ``Message`` under the memory schema's KEY, ``__id__`` otherwise). Everything runs in
    one transaction, so a failed load leaves nothing behind.
    """
    from neo4j_graphrag.components.parquet_formatter import INTERNAL_ID_PROPERTY

    token = f"pq-{time.time_ns()}"
    node_rows: list[dict[str, Any]] = []
    for f in files:
        if not f.get("is_node"):
            continue
        for row in parquet_rows(f["file_path"]):
            label = row.pop("labels")[0]
            nid = row.pop(INTERNAL_ID_PROPERTY)
            props = {k: v for k, v in row.items() if v is not None}
            node_rows.append({"labels": memory_labels(label), "id": nid, "props": props})
    rel_groups: list[tuple[str, str, str, str, list[dict[str, Any]]]] = []
    for f in files:
        if f.get("is_node"):
            continue
        skey = (f.get("start_node_primary_keys") or [INTERNAL_ID_PROPERTY])[0]
        ekey = (f.get("end_node_primary_keys") or [INTERNAL_ID_PROPERTY])[0]
        head, tail = f.get("start_node_source") or "", f.get("end_node_source") or ""
        rows = []
        for row in parquet_rows(f["file_path"]):
            props = {k: v for k, v in row.items() if k not in ("from", "to", "from_label", "to_label", "type") and v is not None}
            rows.append({"from": row["from"], "to": row["to"], "type": row["type"], "props": props})
        rel_groups.append((head, tail, skey, ekey, rows))

    def work(tx: Any) -> dict[str, int]:
        n = r = 0
        for i in range(0, len(node_rows), batch):
            res = tx.run("""CYPHER 25 UNWIND $rows AS row
                CREATE (n:$(row.labels)) SET n = row.props, n.__pq_id = row.id, n.__pq_batch = $token
                RETURN count(n) AS c""", rows=node_rows[i:i + batch], token=token).single()
            n += res["c"]
        for head, tail, skey, ekey, rows in rel_groups:
            s = "__pq_id" if skey == INTERNAL_ID_PROPERTY else skey
            e = "__pq_id" if ekey == INTERNAL_ID_PROPERTY else ekey
            # Each relationship file has one head and one tail label: a labelled lookup on the join key
            # (an index lookup for Message.id, which has a uniqueness constraint), not a scan of every node.
            hl, tl = (f":`{x.replace('`', '')}`" if x else "" for x in (head, tail))
            for i in range(0, len(rows), batch):
                res = tx.run(f"""CYPHER 25 UNWIND $rows AS row
                    MATCH (a{hl} {{`{s}`: row.from}}) WHERE a.__pq_batch = $token
                    MATCH (b{tl} {{`{e}`: row.to}}) WHERE b.__pq_batch = $token
                    CREATE (a)-[rel:$(row.type)]->(b) SET rel = row.props
                    RETURN count(rel) AS c""", rows=rows[i:i + batch], token=token).single()
                r += res["c"]
        tx.run("MATCH (n {__pq_batch: $token}) REMOVE n.__pq_id, n.__pq_batch", token=token).consume()
        return {"nodes": n, "relationships": r}

    with drv.session() as session:
        return session.execute_write(work)


# =============================================================================================
# Comparing partitions
# =============================================================================================


def supersedes_pairs(drv: Any, source: str) -> Counter[tuple[str, str]]:
    """``(new memory key, old memory key)`` for every ``SUPERSEDES`` edge, namespace-free."""
    from kgx.memory.temporal import memory_key

    rows = store.query(drv, """
        MATCH (n:Memory {source: $s})-[:SUPERSEDES]->(o:Memory)
        RETURN n.evidence AS ne, n.statement AS ns, o.evidence AS oe, o.statement AS os""", s=source)
    return Counter((memory_key(r["ne"] or [], r["ns"] or ""), memory_key(r["oe"] or [], r["os"] or "")) for r in rows)
