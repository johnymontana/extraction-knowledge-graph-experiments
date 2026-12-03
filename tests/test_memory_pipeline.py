"""kgx.memory.pipeline without a database or an LLM: components, wiring, mermaid, events, Parquet."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from typing import Any

import pytest
from neo4j_graphrag.components.base import Component, DataModel, RunContext
from neo4j_graphrag.components.entity_relation_extractor import OnError
from neo4j_graphrag.components.kg_writer import KGWriterModel
from neo4j_graphrag.components.types import LexicalGraphConfig, Neo4jGraph, Neo4jNode, Neo4jRelationship
from neo4j_graphrag.experimental.pipeline import Pipeline
from pydantic import validate_call

from kgx.memory import conversation as cv
from kgx.memory import pipeline as mp
from kgx.memory.extract import CONVERSATION_LEXICAL_GRAPH
from kgx.memory.lexical import episode_to_dict
from kgx.memory.schema import Entity, MemoryExtraction, MemoryItem


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def _episode() -> cv.Episode:
    ts = datetime(2024, 3, 12)
    utts = [
        cv.Utterance("nbX/state-travel-1:m0", "user", "Please move my flight BK-1000 to Friday.", ts),
        cv.Utterance("nbX/state-travel-1:m1", "assistant", "Done.", ts,
                     tool_uses=[cv.ToolUse("change_flight", {"booking": "BK-1000"}, {"order": "ORD-6014"})]),
        cv.Utterance("nbX/state-travel-1:m2", "user", "I always prefer aisle seats.", ts),
    ]
    return cv.Episode("nbX/state-travel:1", "nbX/state:travel", "nbX/user_001", utts, "test")


class FakeLLM:
    supports_structured_output = True
    model_name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    async def ainvoke(self, messages: Any, response_format: Any = None) -> Any:
        self.calls += 1
        out = MemoryExtraction(
            entities=[Entity(name="Aisle seat", type="Product", description="a seat type")],
            memories=[MemoryItem(kind="preference", statement="The user prefers aisle seats.", subject="user",
                                 aspect="seat", value="aisle", polarity="positive", certainty="stated",
                                 valid_from="", valid_until="", about=["Aisle seat"], evidence=["m2"])],
            relations=[])

        class R:
            content = out.model_dump_json()
            usage = None
        return R()


# ---------------------------------------------------------------------------------------------


def test_chunker_accepts_episode_or_dict_and_carries_scope_and_tools():
    ep = _episode()
    for value in (ep, episode_to_dict(ep)):
        out = run(mp.EpisodeChunker().run(value))
        assert [c.uid for c in out.chunks.chunks] == [u.id for u in ep.utterances]
        assert out.scope == {"source": "nbX/state:travel", "user_id": "nbX/user_001", "session": "nbX/state-travel:1"}
        assert list(out.tools) == ["nbX/state-travel-1:m1"]
        assert out.tools["nbX/state-travel-1:m1"][0]["name"] == "change_flight"


def test_tool_branch_builds_calls_and_artifacts_without_lexical_graph():
    ep = _episode()
    c = run(mp.EpisodeChunker().run(ep))
    g = run(mp.ToolCallBranch().run(c.chunks.model_dump(), c.tools, c.document_info.model_dump()))
    labels = sorted(n.label for n in g.nodes)
    assert labels == ["Artifact", "Artifact", "ToolCall"]
    assert {r.type for r in g.relationships} == {"CALLED", "USED", "RETURNED"}


def test_merge_graphs_dedupes_nodes_and_relationships():
    a = Neo4jGraph(nodes=[Neo4jNode(id="x", label="A"), Neo4jNode(id="y", label="A")],
                   relationships=[Neo4jRelationship(start_node_id="x", end_node_id="y", type="R")])
    b = Neo4jGraph(nodes=[Neo4jNode(id="y", label="B"), Neo4jNode(id="z", label="B")],
                   relationships=[Neo4jRelationship(start_node_id="x", end_node_id="y", type="R"),
                                  Neo4jRelationship(start_node_id="y", end_node_id="z", type="R")])
    m = run(mp.GraphMerger().run(a.model_dump(), b.model_dump()))
    assert [n.id for n in m.nodes] == ["x", "y", "z"] and m.nodes[1].label == "A"
    assert len(m.relationships) == 2
    assert len(run(mp.GraphMerger().run(a)).nodes) == 2


def test_user_node_with_and_without_id():
    g = Neo4jGraph(nodes=[Neo4jNode(id="m", label="Preference", properties={"statement": "s"}),
                          Neo4jNode(id="e", label="Product", properties={"name": "x"})])
    for with_id, props in ((True, {"id": "u1"}), (False, {})):
        out = run(mp.UserNode(with_id=with_id).run(g, {"user_id": "u1"}))
        user = [n for n in out.nodes if n.label == "User"][0]
        assert user.properties == props
        assert [(r.start_node_id, r.end_node_id, r.type) for r in out.relationships] == [("user:u1", "m", "HAS_MEMORY")]
    assert len(g.nodes) == 2  # the input is not modified


def test_link_users_turns_failure_into_an_exception():
    with pytest.raises(mp.WriteFailed) as e:
        run(mp.LinkUsers(None).run("FAILURE", {"session": "s1", "source": "x"}, {"error": "boom"}))
    assert e.value.session == "s1" and "boom" in e.value.error
    ok = run(mp.LinkUsers(None, link=False).run("SUCCESS", {"source": "x"}, {"statistics": {"node_count": 3}}))
    assert ok.nodes_written == 3 and ok.users == 0


def test_extractor_coerces_config_values():
    ex = mp.PipelineMemoryExtractor(FakeLLM(), targets_per_call=8.0, context_turns=2.0, target_roles="user,assistant",
                                    max_concurrency=4.0, on_error="RAISE")
    assert ex.targets_per_call == 8 and isinstance(ex.targets_per_call, int)
    assert ex.target_roles == ("user", "assistant")
    assert ex.on_error is OnError.RAISE


def test_extractor_validates_dicts_and_reports_progress_per_window():
    ep = _episode()
    c = run(mp.EpisodeChunker().run(ep))
    events: list[tuple[str, dict]] = []

    async def notifier(message: str, data: dict) -> None:
        events.append((message, data))

    ex = mp.PipelineMemoryExtractor(FakeLLM(), targets_per_call=1)
    ctx = RunContext(run_id="r", task_name="memory_extractor", notifier=notifier)
    g = run(ex.run_with_context(ctx, c.chunks.model_dump(), c.document_info.model_dump(), CONVERSATION_LEXICAL_GRAPH))
    assert sum(n.label == "Preference" for n in g.nodes) == 2      # two user turns, one window each
    assert [m for m, _ in events] == ["window extracted", "window extracted"]
    assert events[0][1]["memories"] == 1
    # outside a run there is no context, and nothing is sent
    run(ex.run(c.chunks, document_info=c.document_info))
    assert len(events) == 2


class Out(DataModel):
    v: int = 0


class A(Component):
    async def run(self, x: int = 0) -> Out:
        return Out()


class FakeWriter(Component):
    @validate_call
    async def run(self, graph: Neo4jGraph, lexical_graph_config: LexicalGraphConfig = LexicalGraphConfig()) -> KGWriterModel:
        return KGWriterModel(status="SUCCESS", metadata={"statistics": {"node_count": len(graph.nodes)}})


def _fake_pipeline() -> Pipeline:
    return mp.memory_write_pipeline(None, extractor=mp.PipelineMemoryExtractor(FakeLLM()), writer=FakeWriter(), link=False)


def test_memory_write_pipeline_runs_end_to_end_with_fakes():
    pipe = _fake_pipeline()
    log = mp.EventLog()
    pipe.event_notifier.add_callback(log)
    data = mp.pipeline_inputs(pipe, _episode())
    res = run(pipe.run(data))
    assert res.result["link_users"]["write_status"] == "SUCCESS"
    assert res.result["link_users"]["nodes_written"] > 0
    tl = mp.timeline(log.events)
    assert set(tl.task) == {"chunker", "memory_extractor", "tool_extractor", "merger", "writer", "link_users"}
    assert (tl.seconds >= 0).all()
    stored = run(mp.task_results(pipe, res.run_id, ["merger"]))
    assert any(n["label"] == "ToolCall" for n in stored["merger"]["nodes"])
    # a fresh dict per run: the first run's results are not in the second run's data
    assert "chunks" not in mp.pipeline_inputs(pipe, _episode()).get("memory_extractor", {})


def test_to_mermaid_marks_data_order_and_ancestor_edges():
    pipe = _fake_pipeline()
    text = mp.to_mermaid(pipe, run_data={"chunker": ["episode"], "writer": ["a", "b", "c", "d"]})
    assert text.startswith("flowchart LR")
    assert 'memory_extractor -->|"first"| merger' in text
    assert 'chunker -.->|"scope"| link_users' in text
    assert 'in_chunker(["run data: episode"]) --> chunker' in text
    assert "… (4 fields)" in text
    p = Pipeline()
    p.add_component(A(), "a")
    p.add_component(A(), "b")
    p.connect("a", "b", {})
    assert "a -. order .-> b" in mp.to_mermaid(p)


def test_speaker_turn_splitter_matches_notebook_21_text():
    ep = _episode()
    chunks = run(mp.SpeakerTurnSplitter().run(cv.render(ep))).chunks
    assert [c.text for c in chunks] == [f"User (2024-03-12): {u.text}" for u in ep.utterances if u.role == "user"]
    raw = run(mp.SpeakerTurnSplitter(speaker_prefix=False, roles="user,assistant").run(cv.render(ep))).chunks
    assert [c.text for c in raw] == [u.text for u in ep.utterances]


def test_speaker_aware_template_formats():
    text = mp.SpeakerAwareTemplate().format(text="User (2024-01-01): hi", schema={"a": 1}, examples="")
    assert text.endswith("User (2024-01-01): hi\n") and '{"nodes": [{"id": "0"' in text


def test_parquet_writer_round_trip_rows_and_labels(tmp_path):
    g = Neo4jGraph(
        nodes=[Neo4jNode(id="s", label="Session", properties={"id": "s"}),
               Neo4jNode(id="t0", label="Message", properties={"id": "t0", "text": "hi"}),
               Neo4jNode(id="m", label="Fact", properties={"statement": "x", "evidence": ["t0"]},
                         embedding_properties={"embedding": [0.5, 0.25]}),
               Neo4jNode(id="e", label="Person", properties={"name": "Kyle"})],
        relationships=[Neo4jRelationship(start_node_id="t0", end_node_id="s", type="IN_SESSION"),
                       Neo4jRelationship(start_node_id="m", end_node_id="t0", type="FROM_MESSAGE"),
                       Neo4jRelationship(start_node_id="m", end_node_id="e", type="ABOUT")])
    w = mp.parquet_writer(tmp_path)
    res = run(w.run(g, CONVERSATION_LEXICAL_GRAPH))
    assert res.status == "SUCCESS"
    files = res.metadata["files"]
    fact = next(f for f in files if f["is_node"] and f["name"] == "Fact")
    rows = mp.parquet_rows(fact["file_path"])
    assert rows[0]["labels"] == ["Fact", "__Entity__"] and rows[0]["embedding"] == [0.5, 0.25]
    # writing again without clearing collides, by the class-level counter
    res2 = run(mp.parquet_writer(tmp_path, clear=False).run(g, CONVERSATION_LEXICAL_GRAPH))
    assert any(f["file_path"].endswith("Fact_1.parquet") for f in res2.metadata["files"])
    res3 = run(mp.parquet_writer(tmp_path).run(g, CONVERSATION_LEXICAL_GRAPH))
    assert not any("_1.parquet" in f["file_path"] for f in res3.metadata["files"])


def test_memory_labels_follow_memory_writer():
    assert mp.memory_labels("Fact") == ["Fact", "Memory"]
    assert mp.memory_labels("Message") == ["Message"]
    assert mp.memory_labels("ToolCall") == ["ToolCall"]
    assert mp.memory_labels("Person") == ["Person", "__Entity__"]


def test_event_log_and_timeline_from_synthetic_events():
    from neo4j_graphrag.experimental.pipeline.notification import EventType, PipelineEvent, TaskEvent

    log = mp.EventLog()

    async def go() -> None:
        await log(PipelineEvent(event_type=EventType.PIPELINE_STARTED, run_id="r", payload={"a": 1}))
        await log(TaskEvent(event_type=EventType.TASK_STARTED, run_id="r", task_name="t", payload={"x": [1.0] * 10}))
        await log(TaskEvent(event_type=EventType.TASK_PROGRESS, run_id="r", task_name="t", message="m", payload={}))
        await log(TaskEvent(event_type=EventType.TASK_FINISHED, run_id="r", task_name="t", payload=None))

    run(go())
    tl = mp.timeline(log.events)
    row = tl.iloc[0]
    assert row.task == "t" and row.progress == 1 and row.in_bytes == len(json.dumps({"x": [1.0] * 10}))
    assert row.out_bytes == 0 and row.seconds >= 0


def test_scoped_writer_stamps_only_missing_scope():
    class W(mp.ScopedMemoryWriter):
        def __init__(self) -> None:  # no driver: test the stamping alone
            self.source, self.user_id = "nbX/skg", "u9"

    g = Neo4jGraph(nodes=[Neo4jNode(id="a", label="Person", properties={"name": "x"}),
                          Neo4jNode(id="b", label="Person", properties={"name": "y", "source": "keep"})])
    captured = {}

    async def fake_super_run(self: Any, graph: Neo4jGraph, cfg: Any) -> Any:
        captured["g"] = graph
        return KGWriterModel(status="SUCCESS")

    import kgx.memory.extract as ex
    orig = ex.AtomicMemoryWriter.run
    ex.AtomicMemoryWriter.run = fake_super_run  # type: ignore[method-assign]
    try:
        run(W().run(g))
    finally:
        ex.AtomicMemoryWriter.run = orig  # type: ignore[method-assign]
    props = [n.properties for n in captured["g"].nodes]
    assert props[0]["source"] == "nbX/skg" and props[0]["user_id"] == "u9"
    assert props[1]["source"] == "keep"
