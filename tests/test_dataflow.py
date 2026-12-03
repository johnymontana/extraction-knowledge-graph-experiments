"""kgx.memory.dataflow with fakes: no network, no database."""

from __future__ import annotations

import asyncio
from collections import Counter
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest
from neo4j_graphrag.components.types import Neo4jGraph, Neo4jNode, Neo4jRelationship
from neo4j_graphrag.pipeline import Pipeline

from kgx.memory import conversation as cv
from kgx.memory import dataflow as df


def _episode(i: int, ns: str | None = None) -> cv.Episode:
    ts = datetime(2023, 3, 5 + i)
    utts = [cv.Utterance(cv._ns(ns, f"dolphin-alex:m{i}{j}"), "user", f"turn {i}.{j}", ts) for j in range(3)]
    return cv.Episode(cv._ns(ns, f"dolphin-alex:2023-03-0{5 + i}"), cv._ns(ns, "dolphin:alex"), "dolphin-alex", utts, "alex")


class FakeLLM:
    def __init__(self) -> None:
        self.closed = False
        self.async_client = SimpleNamespace(close=self._close)

    async def _close(self) -> None:
        self.closed = True


class FakeExtractor:
    """Stands in for MemoryExtractor: one Memory node per episode, linked to its first turn."""

    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.llm = FakeLLM()

    async def run(self, chunks: Any, document_info: Any = None, lexical_graph_config: Any = None) -> Neo4jGraph:
        if self.fail:
            raise ConnectionError("dropped")
        first = chunks.chunks[0]
        nodes = [Neo4jNode(id=c.uid, label="Message", properties={"text": c.text}) for c in chunks.chunks]
        nodes.append(Neo4jNode(id=f"{document_info.uid}:m0", label="Fact", properties={"statement": first.text}))
        rels = [Neo4jRelationship(start_node_id=f"{document_info.uid}:m0", end_node_id=first.uid, type="FROM_MESSAGE")]
        return Neo4jGraph(nodes=nodes, relationships=rels)


class FakeEmbedder:
    model = "fake-embed"

    def embed_many(self, texts: list[str], batch: int = 128) -> list[list[float]]:
        return [[float(len(t)), 1.0] for t in texts]


class FakeWriter:
    def __init__(self, status: str = "SUCCESS") -> None:
        self.status = status
        self.graphs: list[Neo4jGraph] = []

    async def run(self, graph: Neo4jGraph, lexical_graph_config: Any = None) -> Any:
        self.graphs.append(graph)
        return SimpleNamespace(status=self.status, metadata={"error": "boom"} if self.status != "SUCCESS" else {})


def _run(episodes, fail_ids=(), writer=None, **kw):
    built: list[FakeExtractor] = []

    def extractor_for(ep: cv.Episode) -> FakeExtractor:
        built.append(FakeExtractor(fail=ep.id in fail_ids))
        return built[-1]

    sink = df.MemoryWriterSink(None, writer=writer or FakeWriter(), link_users=False)
    report = df.ingest_all(None, df.EpisodeSource(episodes), extractor_for=extractor_for, embedder=FakeEmbedder(),
                           skip_existing=False, sink=sink, **kw)
    return report, built, sink


def test_pipeline_is_data_until_evaluated():
    src = df.EpisodeSource([_episode(0), _episode(1)])
    pipe = df.memory_pipeline(src, extractor_for=lambda ep: FakeExtractor(), embedder=FakeEmbedder(), skip_existing=False)
    assert src.reads == 0
    rows = df.describe(pipe)
    assert [r["stage"] for r in rows] == ["episodes", "chunks", "extract", "embed"]
    assert [r["operator"] for r in rows] == ["SourceOp", "Map", "TryMapAsyncChunked", "TryMapOkAsyncChunked"]
    assert rows[2]["map_batch_size"] == 8 and rows[2]["result stream"]
    assert "s2 --> s3" in df.mermaid(pipe)
    assert src.reads == 0


def test_skip_existing_needs_a_driver():
    with pytest.raises(ValueError):
        df.memory_pipeline(df.EpisodeSource([]), extractor_for=lambda ep: FakeExtractor(), skip_existing=True)


def test_a_failed_episode_is_a_named_err_and_the_rest_are_written():
    eps = [_episode(i) for i in range(3)]
    report, built, sink = _run(eps, fail_ids={eps[1].id})
    assert [s.episode for s in report.written] == [eps[0].id, eps[2].id]
    assert len(report.failures) == 1
    f = report.failures[0]
    assert f.episode_id == eps[1].id and f.stage == "extract" and isinstance(f.cause, ConnectionError)
    assert report.timer.errors["extract"] == 1
    # every extractor was built per episode and closed in its own loop
    assert len(built) == 3 and all(ex.llm.closed for ex in built)
    # the embed stage ran: messages and the memory carry an embedding
    g = sink.writer.graphs[0]
    assert all(n.embedding_properties for n in g.nodes)
    assert report.summary()["written"] == 2 and report.summary()["memories"] == 2


def test_sink_raises_when_the_writer_reports_failure():
    with pytest.raises(RuntimeError, match="write failed"):
        _run([_episode(0)], writer=FakeWriter(status="FAILURE"))


def test_stage_timer_order_counts_and_self_times():
    eps = [_episode(i) for i in range(4)]
    report, _, _ = _run(eps, fail_ids={eps[0].id}, map_batch_size=2)
    rows = report.timer.rows()
    assert [r["stage"] for r in rows] == ["episodes", "chunks", "extract", "embed", "failures", "write"]
    by = {r["stage"]: r for r in rows}
    assert by["episodes"]["items"] == 4 and by["extract"]["items"] == 4  # the Err is an item too
    assert by["failures"]["items"] == 3 and by["write"]["items"] == 3
    assert all(r["self_s"] >= 0 for r in rows)
    incl = [r["inclusive_s"] for r in rows]
    assert incl == sorted(incl)


def test_run_sync_works_inside_a_running_loop():
    async def double(x: int) -> int:
        return 2 * x

    pipe = Pipeline([1, 2, 3]).map_async_chunked(double, map_batch_size=2)

    async def inside() -> tuple[str | None, list[int]]:
        err = None
        try:
            pipe.collect()
        except RuntimeError as e:
            err = str(e)  # keep the message, not the traceback that holds the un-awaited coroutine
        return err, df.run_sync(pipe.collect)

    import gc
    import warnings

    with warnings.catch_warnings():
        # the chunk coroutine asyncio.run refused is never awaited; collect it here, quietly
        warnings.simplefilter("ignore", RuntimeWarning)
        err, out = asyncio.run(inside())
        gc.collect()
    assert err is not None and "running event loop" in err
    assert out == [2, 4, 6]


class _FakeCompletions:
    def __init__(self, is_async: bool) -> None:
        self.is_async, self.calls = is_async, 0

    def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        if self.is_async:
            async def ok() -> str:
                return "ok"
            return ok()
        return "ok"


def _fake_llm():
    return SimpleNamespace(
        client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions(False))),
        async_client=SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions(True))),
    )


def test_poison_fails_only_requests_that_contain_a_needle():
    import openai

    llm = df.poison(_fake_llm(), ["turn 1.0"])
    bad = {"messages": [{"role": "user", "content": "... turn 1.0 ..."}]}
    good = {"messages": [{"role": "user", "content": "turn 2.0"}]}
    with pytest.raises(openai.APIConnectionError):
        llm.client.chat.completions.create(**bad)
    with pytest.raises(openai.APIConnectionError):
        asyncio.run(llm.async_client.chat.completions.create(**bad))
    assert llm.client.chat.completions.create(**good) == "ok"
    assert asyncio.run(llm.async_client.chat.completions.create(**good)) == "ok"
    assert llm.client.chat.completions._inner.calls == 1  # the poisoned request was never sent


def test_delay_waits_then_calls():
    import time

    llm = df.delay(_fake_llm(), lambda kw: 0.05)
    t0 = time.perf_counter()
    assert asyncio.run(llm.async_client.chat.completions.create(messages=[])) == "ok"
    assert time.perf_counter() - t0 >= 0.05


def test_graph_embedder_accepts_the_orchestrators_dict():
    from kgx.memory.extract import GraphEmbedder

    assert df.ValidatingGraphEmbedder is GraphEmbedder  # the alias left after the fix moved into extract
    g = Neo4jGraph(nodes=[Neo4jNode(id="m1", label="Message", properties={"text": "hi"})])
    out = asyncio.run(GraphEmbedder(FakeEmbedder()).run(g.model_dump()))
    assert isinstance(out, Neo4jGraph) and out.nodes[0].embedding_properties == {"embedding": [2.0, 1.0]}


def test_namespace_free_signatures():
    assert df.strip_ns("nb29/dsl/beam15:t62", "nb29/dsl") == "beam15:t62"
    assert df.strip_ns("beam15:t62", "nb29/dsl") == "beam15:t62"
    assert df.source_kind("nb29/dsl/beam:15") == "beam" and df.source_kind("dolphin:alex") == "dolphin"
    ns = "nb29/x"
    mem = {"labels": ["Fact", "Memory", "__KGBuilder__"],
           "props": {"kind": "fact", "statement": "S", "evidence": ["nb29/x/b:t2", "nb29/x/b:t1"]}}
    assert df.node_signature(mem, ns) == "Memory:fact|S|b:t1,b:t2"
    msg = {"labels": ["Message", "__KGBuilder__"], "props": {"id": "nb29/x/b:t1"}}
    assert df.node_signature(msg, ns) == "Message|b:t1"
    ent = {"labels": ["Person", "__Entity__", "__KGBuilder__"], "props": {"name": "Kyle", "first_seen": "2024-01-02"},
           "targets": ["nb29/x/b:t3"]}
    assert df.node_signature(ent, ns) == "Person|Kyle|2024-01-02|b:t3"
    nodes = Counter({"Message|b:t1": 2, "Memory:fact|S|b:t1": 1})
    assert df.label_counts(nodes) == Counter({"Message": 2, "Memory:fact": 1})
    rels = Counter({"Memory:fact|S|b:t1 -[FROM_MESSAGE]-> Message|b:t1": 3})
    assert df.rel_type_counts(rels) == Counter({"FROM_MESSAGE": 3})


class _FakeTx:
    def __init__(self, log: list) -> None:
        self.log = log

    def run(self, query: str, **params: Any) -> Any:
        self.log.append((query, params))
        return SimpleNamespace(consume=lambda: None)


class _FakeSession:
    def __init__(self, log: list) -> None:
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute_write(self, work):
        self.log.append(("BEGIN", {}))
        work(_FakeTx(self.log))
        self.log.append(("COMMIT", {}))


class _FakeDriver:
    def __init__(self) -> None:
        self.log: list = []
        self._pool = SimpleNamespace(pool_config=SimpleNamespace(user_agent=""))

    def session(self, **kw):
        return _FakeSession(self.log)

    def execute_query(self, query, *a, **kw):
        self.log.append(("AUTOCOMMIT", {"query": query}))


def test_atomic_writer_runs_nodes_relationships_and_a_scoped_cleanup_in_one_transaction(monkeypatch):
    import neo4j_graphrag.components.kg_writer as kw

    from kgx.memory.extract import CONVERSATION_LEXICAL_GRAPH, AtomicMemoryWriter

    monkeypatch.setattr(kw, "get_version", lambda driver, db=None: ((2026, 10, 2), False, False))
    drv = _FakeDriver()
    seen = []
    assert df.AtomicMemoryWriter is AtomicMemoryWriter
    w = AtomicMemoryWriter(drv, on_nodes_written=lambda tx: seen.append(len(drv.log)))
    g = Neo4jGraph(nodes=[Neo4jNode(id="s", label="Session"), Neo4jNode(id="m", label="Message")],
                   relationships=[Neo4jRelationship(start_node_id="m", end_node_id="s", type="IN_SESSION")])
    res = asyncio.run(w.run(g, lexical_graph_config=CONVERSATION_LEXICAL_GRAPH))
    assert res.status == "SUCCESS"
    tx = [q for q, _ in drv.log[drv.log.index(("BEGIN", {})) + 1: drv.log.index(("COMMIT", {}))]]
    assert len(tx) == 3 and "CREATE (n:__KGBuilder__" in tx[0] and "MATCH (start:__KGBuilder__" in tx[1]
    assert "UNWIND $ids" in tx[2] and "SET n.__tmp_internal_id = NULL" in tx[2]
    cleanup_params = drv.log[drv.log.index(("COMMIT", {})) - 1][1]
    assert cleanup_params == {"ids": ["s", "m"]}  # only this graph's ids, never the whole database
    assert seen == [drv.log.index(("BEGIN", {})) + 2]  # the hook ran after the node write, inside the transaction
    assert not any("IN TRANSACTIONS" in str(p) for _, p in drv.log)  # no database-wide cleanup


def test_ingest_raises_when_the_write_fails(monkeypatch):
    from kgx.memory import extract

    class FailingWriter:
        def __init__(self, drv):
            pass

        async def run(self, graph, lexical_graph_config=None):
            return SimpleNamespace(status="FAILURE", metadata={"error": "constraint"})

    monkeypatch.setattr(extract.store, "query", lambda drv, q, **kw: [{"n": 0}])
    monkeypatch.setattr(extract.store, "link_users", lambda *a, **k: pytest.fail("linked users after a failed write"))
    monkeypatch.setattr(extract, "AtomicMemoryWriter", FailingWriter)
    with pytest.raises(RuntimeError, match="write failed"):
        asyncio.run(extract.ingest(None, _episode(0), FakeExtractor(), None))


def test_stage_timer_attributes_time_to_the_slow_stage():
    import time as _time

    def slow(x):
        _time.sleep(0.03)
        return x

    timer = df.StageTimer()
    out = list(df.LocalInterpreter(observers=[timer]).evaluate(
        Pipeline(range(5), label="src").map(lambda x: x + 1, label="fast").map(slow, label="slow").map(str, label="after")))
    assert out == ["1", "2", "3", "4", "5"]
    by = {r["stage"]: r for r in timer.rows()}
    assert by["slow"]["self_s"] >= 0.14            # 5 × 30 ms belong to the slow stage
    assert by["fast"]["self_s"] < 0.05 and by["after"]["self_s"] < 0.05
    assert by["after"]["inclusive_s"] >= by["slow"]["inclusive_s"]
