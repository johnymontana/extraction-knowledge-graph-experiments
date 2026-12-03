"""The memory write path as a neo4j-graphrag dataflow pipeline (notebook 29).

graphrag 1.21 added a second ``Pipeline``: :mod:`neo4j_graphrag.pipeline`, a lazily evaluated
dataflow DSL over a stream of elements, which the 2.0 plan keeps while the component-graph
orchestrator (``neo4j_graphrag.experimental.pipeline.Pipeline``) is "scheduled for removal in
2.0". This module expresses :func:`kgx.memory.extract.ingest` — episode → chunks → extract →
embed → write → link users — in the new DSL::

    EpisodeSource ─filter(pending)─ map(chunks) ─map_async_chunked_safe(extract)─
        map_async_chunked_safe(embed) ─ on_error ─ to_sink(MemoryWriterSink)

**The element is the episode.** Extraction concurrency is at the window level inside each
element (``MemoryExtractor.run`` gathers its windows), but failure is at the episode level: an
episode is written whole or not at all. That is the property idempotent re-ingestion needs —
:func:`pending` skips any session already in the graph, so a session written with a hole
where a failed window should be would never be repaired.

**An ``Err`` carries the exception and nothing else.** The DSL does not keep the input item
that failed, so every stage here re-raises as :class:`EpisodeFailed`, which names the episode
and the stage.

**Async stages run one ``asyncio.run`` per chunk.** ``LocalInterpreter`` gives every chunk of
``map_batch_size`` items a fresh event loop, so an async HTTP client must not outlive its
chunk: the extract stage builds its extractor (and its ``AsyncOpenAI`` client) per episode, from
``extractor_for``, and closes it before the loop ends. And because ``asyncio.run`` refuses to
start inside a running loop, :func:`run_sync` moves evaluation to a worker thread when called
from Jupyter.

**Writes are safe on a shared database only with**
:class:`~kgx.memory.extract.AtomicMemoryWriter` (in ``kgx.memory.extract``, re-exported here).
graphrag's ``Neo4jWriter`` clears every ``__tmp_internal_id`` in the database after each write, so
a concurrent writer's relationships are never created while it reports ``SUCCESS`` (notebook 29
§3.5). :class:`MemoryWriterSink` and :func:`orchestrator_pipeline` default to it, as
``extract.ingest`` does; both accept the stock ``MemoryWriter`` instead.

The module also carries what notebook 29 compares the DSL against — a minimal 1.x
orchestrator pipeline (:func:`orchestrator_pipeline`) — and the measuring tools:
:class:`StageTimer` (a ``StageObserver``), :func:`poison` (inject a dropped connection),
:func:`delay` (put live-call latency back on a cache hit), :func:`describe` / :func:`mermaid`
(read a pipeline definition) and :func:`partition_signature` (graph equality across namespaces).
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

from neo4j_graphrag.components.types import Neo4jGraph, TextChunks
from neo4j_graphrag.pipeline import (
    Err,
    LocalInterpreter,
    Pipeline,
    ResultPipeline,
    Sink,
    Source,
    StageObserver,
)
from neo4j_graphrag.pipeline.operators import Operator

from kgx.memory import conversation as cv
from kgx.memory import store
from kgx.memory.extract import (
    AtomicMemoryWriter,
    CONVERSATION_LEXICAL_GRAPH,
    GraphEmbedder,
    IngestStats,
    MemoryWriter,
)
from kgx.memory.schema import ENTITY_TYPES

T = TypeVar("T")

# =============================================================================================
# What flows through the stages
# =============================================================================================


@dataclass
class EpisodeWork:
    """One episode on its way through the write path; each stage fills in one more field."""

    episode: cv.Episode
    chunks: TextChunks | None = None
    graph: Neo4jGraph | None = None
    seconds: dict[str, float] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.episode.id


class EpisodeFailed(RuntimeError):
    """A stage failed for one episode. ``Err.exception`` is this, so the failure has a name."""

    def __init__(self, episode_id: str, stage: str, cause: BaseException) -> None:
        super().__init__(f"{stage} failed for {episode_id}: {type(cause).__name__}: {cause}")
        self.episode_id = episode_id
        self.stage = stage
        self.cause = cause


# =============================================================================================
# Source
# =============================================================================================


def source_kind(source: str) -> str:
    """``nb29/dsl/beam:15`` → ``beam``; ``dolphin:alex`` → ``dolphin``."""
    return source.rsplit("/", 1)[-1].split(":", 1)[0]


class EpisodeSource(Source[cv.Episode]):
    """Episodes as a DSL ``Source``.

    ``read`` is called each time the pipeline is evaluated and only then, so a source built
    with :meth:`benchmark` loads nothing until the pipeline runs.
    """

    def __init__(self, episodes: Sequence[cv.Episode] | Callable[[], Iterable[cv.Episode]]) -> None:
        self._episodes = episodes
        self.reads = 0

    def read(self) -> Iterator[cv.Episode]:
        self.reads += 1
        episodes = self._episodes() if callable(self._episodes) else self._episodes
        yield from episodes

    @classmethod
    def benchmark(
        cls,
        *,
        beam: Sequence[str] = ("15", "16"),
        dolphin_days: int = 30,
        persona: str = "alex",
        n_messages: int = 300,
        ns: str | None = None,
    ) -> EpisodeSource:
        """Every session of the BEAM conversations, then the first ``dolphin_days`` days.

        With ``ns`` every id, partition *and user id* is namespaced (``nb29/dsl/beam-user-15``),
        so a copy never links its memories to a canonical ``User``. The extraction prompts do
        not contain the namespace, so a copy of a canonical episode is a cache hit.
        """

        def load() -> list[cv.Episode]:
            from kgx import bench
            from kgx.memory import build

            out: list[cv.Episode] = []
            for conv_id in beam:
                conv = bench.beam_conversation(conv_id)
                out.extend(cv.beam_episodes(conv, ns=ns))  # namespaces the user id too
            if dolphin_days:
                out.extend(build.dolphin_episodes(persona, n_messages, ns=ns)[:dolphin_days])
            return out

        return cls(load)


# =============================================================================================
# Stages
# =============================================================================================


def pending(drv: Any) -> Callable[[cv.Episode], bool]:
    """A ``filter`` predicate: True for an episode whose ``Session`` is not yet in the graph."""

    def is_pending(ep: cv.Episode) -> bool:
        rows = store.query(drv, f"MATCH (s:{store.SESSION} {{id: $id}}) RETURN count(s) AS n", id=ep.id)
        return rows[0]["n"] == 0

    return is_pending


def to_chunks(ep: cv.Episode) -> EpisodeWork:
    """Episode → one graphrag ``TextChunk`` per turn (:func:`kgx.memory.conversation.episode_chunks`)."""
    return EpisodeWork(ep, cv.episode_chunks(ep))


async def aclose_llm(llm: Any) -> None:
    """Close an LLM's HTTP clients inside the loop that used them."""
    for attr, is_async in (("async_client", True), ("client", False)):
        client = getattr(llm, attr, None)
        inner = getattr(client, "_inner", client)
        if inner is None or not hasattr(inner, "close"):
            continue
        try:
            result = inner.close()
            if is_async and asyncio.iscoroutine(result):
                await result
        except Exception:  # noqa: BLE001 — best effort
            pass


def make_extract(extractor_for: Callable[[cv.Episode], Any]) -> Callable[[EpisodeWork], Any]:
    """The extract stage: a fresh extractor per episode, run on the episode's chunks.

    ``extractor_for(episode)`` is called *inside* the stage's event loop, so the extractor's
    async client belongs to that loop and is closed before it ends.
    """

    async def extract(work: EpisodeWork) -> EpisodeWork:
        ex = extractor_for(work.episode)
        t0 = time.perf_counter()
        try:
            work.graph = await ex.run(work.chunks, document_info=work.episode.document_info(),
                                      lexical_graph_config=CONVERSATION_LEXICAL_GRAPH)
        except Exception as e:
            raise EpisodeFailed(work.id, "extract", e) from e
        finally:
            await aclose_llm(getattr(ex, "llm", None))
        work.seconds["extract"] = time.perf_counter() - t0
        return work

    return extract


def make_embed(embedder: Any) -> Callable[[EpisodeWork], Any]:
    """The embed stage: :class:`~kgx.memory.extract.GraphEmbedder` on the episode's graph."""
    component = GraphEmbedder(embedder)

    async def embed(work: EpisodeWork) -> EpisodeWork:
        t0 = time.perf_counter()
        try:
            work.graph = await component.run(work.graph)
        except Exception as e:
            raise EpisodeFailed(work.id, "embed", e) from e
        work.seconds["embed"] = time.perf_counter() - t0
        return work

    return embed


class MemoryWriterSink(Sink[EpisodeWork]):
    """Writes each episode's graph, then links users.

    The writer defaults to :class:`AtomicMemoryWriter`, which is safe when something else writes
    to the same database; pass ``writer=MemoryWriter(drv)`` for graphrag's stock behaviour.

    A ``Sink`` is fatal by design: an exception from ``write`` ends the run. ``Neo4jWriter``
    returns a database error as ``status="FAILURE"`` instead of raising, so the sink raises on
    it — otherwise a failed write would look like a written episode.
    """

    def __init__(self, drv: Any, *, writer: Any = None, link_users: bool = True) -> None:
        self.drv = drv
        self.writer = writer if writer is not None else AtomicMemoryWriter(drv)
        self.link_users = link_users
        self.written: list[IngestStats] = []
        self.seconds = 0.0

    def write(self, element: EpisodeWork) -> None:
        t0 = time.perf_counter()
        result = asyncio.run(self.writer.run(element.graph, lexical_graph_config=CONVERSATION_LEXICAL_GRAPH))
        if getattr(result, "status", "SUCCESS") != "SUCCESS":
            raise RuntimeError(f"write failed for {element.id}: {getattr(result, 'metadata', None)}")
        if self.link_users:
            store.link_users(self.drv, element.episode.source)
        element.seconds["write"] = time.perf_counter() - t0
        self.seconds += element.seconds["write"]
        g = element.graph
        self.written.append(IngestStats(
            episode=element.id, nodes=len(g.nodes), relationships=len(g.relationships),
            memories=sum(n.label in MemoryWriter.MEMORY_LABEL_SET for n in g.nodes),
            entities=sum(n.label in ENTITY_TYPES for n in g.nodes),
        ))


# =============================================================================================
# The pipeline
# =============================================================================================


def memory_pipeline(
    source: Source[cv.Episode],
    *,
    extractor_for: Callable[[cv.Episode], Any],
    embedder: Any = None,
    drv: Any = None,
    map_batch_size: int = 8,
    skip_existing: bool = True,
) -> ResultPipeline[EpisodeWork]:
    """The write path up to the sink, as a builder: nothing runs until it is evaluated.

    ``skip_existing`` (needs ``drv``) adds the :func:`pending` filter; ``embedder=None`` drops
    the embed stage. The caller decides what happens to failures (``on_error``) and where the
    graphs go (``to_sink``).
    """
    p: Pipeline[Any] = Pipeline.from_source(source, label="episodes")
    if skip_existing:
        if drv is None:
            raise ValueError("skip_existing needs drv")
        p = p.filter(pending(drv), label="pending")
    r = p.map(to_chunks, label="chunks").map_async_chunked_safe(
        make_extract(extractor_for), map_batch_size=map_batch_size, label="extract")
    if embedder is not None:
        r = r.map_async_chunked_safe(make_embed(embedder), map_batch_size=map_batch_size, label="embed")
    return r


@dataclass
class DataflowReport:
    written: list[IngestStats]
    failures: list[EpisodeFailed]
    timer: StageTimer
    wall_s: float
    sink_s: float

    def summary(self) -> dict[str, Any]:
        return {"written": len(self.written), "failed": len(self.failures), "wall_s": round(self.wall_s, 2),
                "nodes": sum(s.nodes for s in self.written), "relationships": sum(s.relationships for s in self.written),
                "memories": sum(s.memories for s in self.written), "entities": sum(s.entities for s in self.written)}


def run_sync(fn: Callable[[], T]) -> T:
    """Call ``fn`` here, or in a worker thread if this thread is running an event loop.

    ``LocalInterpreter`` evaluates async stages with ``asyncio.run``, which refuses to start
    inside a running loop (Jupyter's). The context is copied, so ``glm.tag`` still applies.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return fn()
    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(ctx.run, fn).result()


def ingest_all(
    drv: Any,
    source: Source[cv.Episode],
    *,
    extractor_for: Callable[[cv.Episode], Any],
    embedder: Any = None,
    map_batch_size: int = 8,
    skip_existing: bool = True,
    observers: Sequence[StageObserver[Any]] = (),
    sink: MemoryWriterSink | None = None,
) -> DataflowReport:
    """Build the pipeline, evaluate it into a :class:`MemoryWriterSink`, report what happened."""
    sink = sink or MemoryWriterSink(drv)
    timer = next((o for o in observers if isinstance(o, StageTimer)), None) or StageTimer()
    failures: list[EpisodeFailed] = []

    def on_error(err: Err) -> None:
        exc = err.exception
        failures.append(exc if isinstance(exc, EpisodeFailed) else EpisodeFailed("?", "?", exc))

    pipe = memory_pipeline(source, extractor_for=extractor_for, embedder=embedder, drv=drv,
                           map_batch_size=map_batch_size, skip_existing=skip_existing).on_error(on_error, label="failures")
    interpreter = LocalInterpreter(observers=[timer, *[o for o in observers if o is not timer]])
    t0 = time.perf_counter()
    run_sync(lambda: pipe.to_sink(sink, label="write", interpreter=interpreter))
    return DataflowReport(sink.written, failures, timer, time.perf_counter() - t0, sink.seconds)


# =============================================================================================
# Observing
# =============================================================================================


class StageTimer(StageObserver[Any]):
    """Per-stage item counts, captured failures and time.

    A pull-based chain nests: while stage *i* is producing an item, every stage before it runs
    inside that interval. So ``inclusive`` (time spent inside ``next()`` on the stage's
    stream) includes all upstream work, and a stage's own time is its inclusive time minus
    that of the stage before it. Valid for a linear chain, which is all the DSL builds.
    """

    def __init__(self) -> None:
        self.order: list[str] = []
        self.inclusive: dict[str, float] = defaultdict(float)
        self.items: Counter[str] = Counter()
        self.errors: Counter[str] = Counter()

    def wrap(self, op: Operator, stream: Iterator[Any]) -> Iterator[Any]:
        # Not a generator itself: the interpreter calls wrap() source-first while it builds the
        # chain, so the stage order is recorded then, before anything runs.
        if op.name not in self.order:
            self.order.append(op.name)
        return self._timed(op.name, stream)

    def _timed(self, name: str, stream: Iterator[Any]) -> Iterator[Any]:
        it = iter(stream)
        while True:
            t0 = time.perf_counter()
            try:
                item = next(it)
            except StopIteration:
                self.inclusive[name] += time.perf_counter() - t0
                return
            self.inclusive[name] += time.perf_counter() - t0
            self.items[name] += 1
            yield item

    def on_error(self, op: Operator, error: Exception) -> None:
        self.errors[op.name] += 1

    def rows(self) -> list[dict[str, Any]]:
        out, prev = [], 0.0
        for name in self.order:
            inc = self.inclusive[name]
            out.append({"stage": name, "items": self.items[name], "errors": self.errors[name],
                        "inclusive_s": round(inc, 3), "self_s": round(max(inc - prev, 0.0), 3)})
            prev = inc
        return out


# =============================================================================================
# The 1.x orchestrator, minimally (notebook 24 covers it in depth)
# =============================================================================================


#: Kept for notebook 29's first draft: ``GraphEmbedder.run`` now validates its input itself, so it
#: accepts the dict the 1.x orchestrator hands it.
ValidatingGraphEmbedder = GraphEmbedder


def orchestrator_pipeline(drv: Any, extractor: Any, embedder: Any = None, writer: Any = None) -> Any:
    """extractor → embedder → writer as a ``neo4j_graphrag.experimental.pipeline.Pipeline``.

    One run per episode: the orchestrator's unit is a document, and these components take one.
    ``writer`` defaults to :class:`AtomicMemoryWriter`, as in :class:`MemoryWriterSink`.
    """
    from neo4j_graphrag.experimental.pipeline import Pipeline as OrchestratorPipeline

    pipe = OrchestratorPipeline()
    pipe.add_component(extractor, "extractor")
    upstream = "extractor"
    if embedder is not None:
        pipe.add_component(GraphEmbedder(embedder), "embedder")
        pipe.connect("extractor", "embedder", input_config={"graph": "extractor"})
        upstream = "embedder"
    pipe.add_component(writer if writer is not None else AtomicMemoryWriter(drv), "writer")
    pipe.connect(upstream, "writer", input_config={"graph": upstream})
    return pipe


async def orchestrator_ingest(
    drv: Any,
    episodes: Iterable[cv.Episode],
    *,
    extractor_for: Callable[[cv.Episode], Any],
    embedder: Any = None,
    kind: Callable[[cv.Episode], str] = lambda ep: source_kind(ep.source),
    done: list[tuple[str, str, str | None]] | None = None,
) -> list[tuple[str, str, str | None]]:
    """Run the 1.x pipeline once per episode, one pipeline per extractor kind.

    Returns ``(episode id, writer status, writer error)`` per episode run; pass ``done`` to keep the list
    when the loop raises. No try/except: an episode that fails raises out of ``Pipeline.run``
    and ends the loop, which is what the orchestrator does when nobody catches it. There is no
    "already written" check either — the 1.x pipeline has no notion of one.
    """
    pipes: dict[str, Any] = {}
    done = [] if done is None else done
    try:
        for ep in episodes:
            k = kind(ep)
            if k not in pipes:
                ex = extractor_for(ep)
                pipes[k] = (orchestrator_pipeline(drv, ex, embedder), ex)
            pipe, _ = pipes[k]
            result = await pipe.run({
                "extractor": {"chunks": cv.episode_chunks(ep), "document_info": ep.document_info(),
                              "lexical_graph_config": CONVERSATION_LEXICAL_GRAPH},
                "writer": {"lexical_graph_config": CONVERSATION_LEXICAL_GRAPH},
            })
            store.link_users(drv, ep.source)
            writer = result.result.get("writer") or {}
            done.append((ep.id, writer.get("status", "?"), (writer.get("metadata") or {}).get("error")))
    finally:
        for _, ex in pipes.values():
            await aclose_llm(getattr(ex, "llm", None))
    return done


# =============================================================================================
# Failure injection
# =============================================================================================


class _PoisonedCompletions:
    def __init__(self, inner: Any, needles: Sequence[str], is_async: bool) -> None:
        self._inner, self._needles, self._async = inner, tuple(needles), is_async

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _hit(self, kwargs: dict[str, Any]) -> bool:
        text = " ".join(str(m.get("content", "")) for m in kwargs.get("messages", []) if isinstance(m, dict))
        return any(n in text for n in self._needles)

    @staticmethod
    def _error() -> Exception:
        import httpx
        import openai

        return openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"))

    def create(self, **kwargs: Any) -> Any:
        if not self._hit(kwargs):
            return self._inner.create(**kwargs)
        if self._async:
            async def fail() -> Any:
                raise self._error()
            return fail()
        raise self._error()


class _Chat:
    def __init__(self, inner: Any, completions: Any) -> None:
        self._inner, self.completions = inner, completions

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _PoisonedClient:
    def __init__(self, inner: Any, needles: Sequence[str], is_async: bool) -> None:
        self._inner = inner
        self.chat = _Chat(inner.chat, _PoisonedCompletions(inner.chat.completions, needles, is_async))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def poison(llm: Any, needles: Sequence[str]) -> Any:
    """Make ``llm``'s requests fail like a dropped connection when a message contains a needle.

    The failure is an ``openai.APIConnectionError`` raised at the client, under graphrag's
    ``OpenAILLM`` — the kind of failure notebook 21 found ``on_error=IGNORE`` does not cover.
    Nothing is sent and nothing is cached for a poisoned request.
    """
    for attr, is_async in (("client", False), ("async_client", True)):
        inner = getattr(llm, attr, None)
        if inner is not None:
            setattr(llm, attr, _PoisonedClient(inner, needles, is_async))
    return llm


class _DelayedCompletions:
    def __init__(self, inner: Any, seconds: Callable[[dict[str, Any]], float]) -> None:
        self._inner, self._seconds = inner, seconds

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    async def _call(self, kwargs: dict[str, Any]) -> Any:
        await asyncio.sleep(self._seconds(kwargs))
        return await self._inner.create(**kwargs)

    def create(self, **kwargs: Any) -> Any:
        return self._call(kwargs)


class _DelayedClient:
    def __init__(self, inner: Any, seconds: Callable[[dict[str, Any]], float]) -> None:
        self._inner = inner
        self.chat = _Chat(inner.chat, _DelayedCompletions(inner.chat.completions, seconds))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def delay(llm: Any, seconds: float | Callable[[dict[str, Any]], float]) -> Any:
    """Add latency to ``llm``'s async requests: a cache hit that takes as long as a live call.

    ``seconds`` is a constant or a function of the request kwargs (so a replay can draw a
    deterministic latency per request).
    """
    fn = seconds if callable(seconds) else (lambda _kw: float(seconds))
    if getattr(llm, "async_client", None) is not None:
        llm.async_client = _DelayedClient(llm.async_client, fn)
    return llm


# =============================================================================================
# Reading a pipeline definition
# =============================================================================================


def describe(pipeline: Pipeline[Any] | ResultPipeline[Any]) -> list[dict[str, Any]]:
    """The operator chain as rows, read from ``pipeline_operators`` without running anything."""
    rows = []
    for op in pipeline.pipeline_operators:
        func = getattr(op, "func", None) or getattr(op, "predicate", None) or getattr(op, "handler", None)
        rows.append({"stage": op.name, "operator": type(op).__name__,
                     "function": getattr(func, "__name__", None) if func else None,
                     "map_batch_size": getattr(op, "map_batch_size", None),
                     "result stream": type(op).__name__.startswith("Try") or type(op).__name__ in ("MapOk", "FlattenOk")})
    return rows


def mermaid(pipeline: Pipeline[Any] | ResultPipeline[Any]) -> str:
    """A ``flowchart LR`` of the operator chain (for checking a hand-drawn diagram against)."""
    lines = ["flowchart LR"]
    ops = pipeline.pipeline_operators
    for i, op in enumerate(ops):
        extra = f"<br/>batch {op.map_batch_size}" if getattr(op, "map_batch_size", None) else ""
        lines.append(f'    s{i}["{op.name}<br/><i>{type(op).__name__}</i>{extra}"]')
    for i in range(1, len(ops)):
        lines.append(f"    s{i - 1} --> s{i}")
    return "\n".join(lines)


# =============================================================================================
# Graph equality across namespaces
# =============================================================================================


def strip_ns(value: str, ns: str | None) -> str:
    """``nb29/dsl/beam15:t62`` → ``beam15:t62`` for ``ns="nb29/dsl"``; unchanged otherwise."""
    if ns and isinstance(value, str) and value.startswith(ns + "/"):
        return value[len(ns) + 1:]
    return value


def node_signature(row: dict[str, Any], ns: str | None) -> str:
    """A namespace-free identity for a written node.

    The writer does not store graphrag's node ids (``__tmp_internal_id`` is cleared after the
    write), so memories and entities are identified by what they say and where they came from.
    """
    labels = sorted(lb for lb in row["labels"] if not lb.startswith("__"))
    p = row["props"]
    s = lambda v: strip_ns(v, ns)
    if store.SESSION in labels or store.MESSAGE in labels or store.USER in labels:
        kind = next(lb for lb in (store.SESSION, store.MESSAGE, store.USER) if lb in labels)
        return f"{kind}|{s(p.get('id'))}"
    if store.MEMORY in labels:
        ev = ",".join(sorted(s(e) for e in (p.get("evidence") or [])))
        return f"Memory:{p.get('kind')}|{p.get('statement')}|{ev}"
    targets = ",".join(sorted(s(t) for t in row.get("targets") or []))
    return f"{'+'.join(labels)}|{p.get('name')}|{p.get('first_seen', '')}|{targets}"


def partition_signature(drv: Any, source: str, ns: str | None = None,
                        sessions: Iterable[str] | None = None) -> tuple[Counter[str], Counter[str]]:
    """(node signatures, relationship signatures) of one partition, namespace stripped.

    ``sessions`` restricts the partition to those sessions' messages, what was extracted from
    them, and their users — how a 30-day copy is compared with the 129-day canonical partition.
    """
    sess = list(sessions) if sessions is not None else None
    rows = store.query(drv, f"""
        MATCH (n {{source: $source}})
        WHERE $sessions IS NULL
           OR (n:{store.SESSION} AND n.id IN $sessions)
           OR (n:{store.MESSAGE} AND n.session IN $sessions)
           OR EXISTS {{ MATCH (n)-[:{store.FROM_MESSAGE}]->(m:{store.MESSAGE}) WHERE m.session IN $sessions }}
        WITH collect(n) AS ns
        CALL (ns) {{
          UNWIND ns AS x MATCH (u:{store.USER})-[:{store.HAS_MEMORY}]->(x) RETURN collect(DISTINCT u) AS us
        }}
        UNWIND ns + us AS n
        OPTIONAL MATCH (n)-[:{store.FROM_MESSAGE}]->(t:{store.MESSAGE})
        WITH n, collect(t.id) AS targets
        RETURN elementId(n) AS eid, labels(n) AS labels,
               n {{.id, .kind, .statement, .evidence, .name, .first_seen}} AS props, targets
    """, source=source, sessions=sess)
    sig = {r["eid"]: node_signature(r, ns) for r in rows}
    rels = store.query(drv, """
        MATCH (a)-[r]->(b) WHERE elementId(a) IN $ids AND elementId(b) IN $ids
        RETURN elementId(a) AS a, type(r) AS type, elementId(b) AS b
    """, ids=list(sig))
    return Counter(sig.values()), Counter(f"{sig[r['a']]} -[{r['type']}]-> {sig[r['b']]}" for r in rels)


def label_counts(signatures: Counter[str]) -> Counter[str]:
    """Node signatures → counts by kind (``Message``, ``Memory:fact``, ``Person`` …)."""
    out: Counter[str] = Counter()
    for s, n in signatures.items():
        out[s.split("|", 1)[0]] += n
    return out


def rel_type_counts(signatures: Counter[str]) -> Counter[str]:
    out: Counter[str] = Counter()
    for s, n in signatures.items():
        out[s.split(" -[", 1)[1].split("]-> ", 1)[0]] += n
    return out
