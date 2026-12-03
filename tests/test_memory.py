"""kgx.memory without a database or an LLM: conversation shaping, windows, graph conversion."""

from __future__ import annotations

import asyncio
from datetime import datetime

import pytest

from kgx.memory import conversation as cv
from neo4j_graphrag.components.entity_relation_extractor import OnError

from kgx.memory.extract import (
    CONVERSATION_LEXICAL_GRAPH,
    CallRecord,
    MemoryExtractor,
    MemoryWriter,
    ToolCallExtractor,
    norm,
)
from kgx.memory.schema import Entity, MemoryExtraction, MemoryItem, Relation, graph_schema


def _episode() -> cv.Episode:
    ts = datetime(2024, 3, 12)
    turns = [
        ("user", "I'm Darryl. I prefer black sneakers."),
        ("assistant", "Noted! Black goes with everything."),
        ("user", "My friend Kyle works at Finish Line."),
        ("assistant", "Great, he might get you a discount."),
        ("user", "I'll visit Foot Locker on Saturday at 3 PM."),
    ]
    utts = [cv.Utterance(f"beam99:t{i}", role, text, ts) for i, (role, text) in enumerate(turns)]
    return cv.Episode("beam99:s0", "beam:99", "u1", utts, "test")


class FakeLLM:
    supports_structured_output = True


def test_episode_chunks_carry_ids_and_scope():
    chunks = cv.episode_chunks(_episode()).chunks
    assert [c.uid for c in chunks] == [f"beam99:t{i}" for i in range(5)]
    meta = chunks[2].metadata
    assert meta["role"] == "user" and meta["user_id"] == "u1" and meta["source"] == "beam:99"
    assert meta["ts"].startswith("2024-03-12")


def test_turn_splitter_round_trip():
    ep = _episode()
    chunks = list(cv.TurnSplitter().iter_chunks(cv.render(ep)))
    assert [c.text for c in chunks] == [u.text for u in ep.utterances]
    assert chunks[0].metadata["role"] == "user"
    windowed = list(cv.TurnSplitter(window=2).iter_chunks(cv.render(ep)))
    assert len(windowed) == 3 and windowed[0].metadata["turn_ids"] == ["beam99:t0", "beam99:t1"]
    users = list(cv.TurnSplitter(roles=("user",)).iter_chunks(cv.render(ep)))
    assert len(users) == 3


def test_windows_group_targets_and_keep_order():
    ex = MemoryExtractor(FakeLLM(), targets_per_call=2, context_turns=1)
    chunks = cv.episode_chunks(_episode()).chunks
    windows = ex.windows(chunks)
    assert len(windows) == 2
    ctx, win = windows[0]
    assert ctx == [] and [c.uid for c in win] == ["beam99:t0", "beam99:t1", "beam99:t2"]
    ctx, win = windows[1]
    assert [c.uid for c in ctx] == ["beam99:t3"] and [c.uid for c in win] == ["beam99:t4"]


def test_extractor_requires_structured_output():
    class NoSO:
        supports_structured_output = False

    with pytest.raises(ValueError):
        MemoryExtractor(NoSO())


def test_to_graph_links_evidence_entities_and_relations():
    ex = MemoryExtractor(FakeLLM())
    chunks = cv.episode_chunks(_episode()).chunks
    by_short = {c.uid.rsplit(":", 1)[-1]: c for c in chunks}
    result = MemoryExtraction(
        entities=[Entity(name="Kyle", type="Person", description="friend"),
                  Entity(name="Finish Line", type="Organization", description="store"),
                  Entity(name="the user", type="Person", description="should be dropped")],
        memories=[MemoryItem(kind="preference", statement="The user prefers black sneakers.", subject="user",
                             aspect="sneaker colour", value="black", polarity="positive", certainty="stated",
                             valid_from="", valid_until="", about=[], evidence=["t0"]),
                  MemoryItem(kind="fact", statement="Kyle works at Finish Line.", subject="Kyle", aspect="Kyle employer",
                             value="Finish Line", polarity="neutral", certainty="stated", valid_from="",
                             valid_until="", about=["Kyle", "Finish Line"], evidence=["t2", "t999"])],
        relations=[Relation(source="Kyle", type="WORKS_AT", target="Finish Line", evidence=["t2"])],
    )
    rec = CallRecord(["beam99:t0", "beam99:t2"], "prompt", result)
    g = ex.to_graph(rec, "c0", by_short, CONVERSATION_LEXICAL_GRAPH.node_to_chunk_relationship_type)
    labels = sorted(n.label for n in g.nodes)
    assert labels == ["Fact", "Organization", "Person", "Preference"]
    pref = next(n for n in g.nodes if n.label == "Preference")
    assert pref.properties["observed_at"] == "2024-03-12" and pref.properties["valid_from"] == "2024-03-12"
    assert pref.properties["user_id"] == "u1" and pref.properties["current"] is True
    rels = {(r.start_node_id, r.type, r.end_node_id) for r in g.relationships}
    assert ("c0:m0", "FROM_MESSAGE", "beam99:t0") in rels
    assert ("c0:m1", "FROM_MESSAGE", "beam99:t2") in rels  # t999 is not a turn: dropped
    assert ("c0:m1", "ABOUT", "c0:e:kyle") in rels
    assert ("c0:e:kyle", "WORKS_AT", "c0:e:finish line") in rels


def test_memory_writer_labels():
    from neo4j_graphrag.components.types import Neo4jNode

    rows = MemoryWriter._nodes_to_rows(
        [Neo4jNode(id="a", label="Preference"), Neo4jNode(id="b", label="Person"),
         Neo4jNode(id="c", label="Message"), Neo4jNode(id="d", label="ToolCall")],
        CONVERSATION_LEXICAL_GRAPH,
    )
    assert [r["labels"] for r in rows] == [["Preference", "Memory"], ["Person", "__Entity__"], ["Message"], ["ToolCall"]]


def test_tool_call_extractor_ids_and_graph():
    assert ToolCallExtractor._ids({"a": "BK-1000", "b": ["ORD-6014", "hello"], "c": {"d": "cust_005"}}) == {
        "BK-1000", "ORD-6014", "cust_005"}
    ep = cv.Episode("s", "state:travel", "user_002", [
        cv.Utterance("s:m1", "assistant", "done", tool_uses=[cv.ToolUse("get_booking", {"booking_id": "BK-1000"},
                                                                       {"flight": "UA100"})])])
    chunks = cv.episode_chunks(ep)
    g = asyncio.run(ToolCallExtractor({u.id: u.tool_uses for u in ep.utterances}).run(chunks, ep.document_info()))
    names = {n.properties.get("name") for n in g.nodes if n.label == "Artifact"}
    assert names == {"BK-1000", "UA100"}
    assert any(r.type == "CALLED" for r in g.relationships)


def test_graph_schema_compiles():
    s = graph_schema()
    labels = {n.label for n in s.node_types}
    assert {"User", "Person", "Preference", "Commitment"} <= labels
    assert ("User", "HAS_MEMORY", "Preference") in {tuple(p) if not hasattr(p, "source") else (p.source, p.relationship, p.target) for p in s.patterns}
    assert graph_schema(with_memory_nodes=False).node_types and "Preference" not in {
        n.label for n in graph_schema(with_memory_nodes=False).node_types}


def test_norm():
    assert norm("  Foot   Locker!! ") == "foot locker"


def test_evidence_outside_the_window_targets_is_dropped():
    ex = MemoryExtractor(FakeLLM())
    chunks = cv.episode_chunks(_episode()).chunks
    by_short = {c.uid.rsplit(":", 1)[-1]: c for c in chunks}
    result = MemoryExtraction(entities=[], relations=[], memories=[
        MemoryItem(kind="commitment", statement="The user will visit Foot Locker on Saturday at 3 PM.", subject="user",
                   aspect="Foot Locker visit time", value="Saturday 3 PM", polarity="neutral", certainty="stated",
                   valid_from="", valid_until="", about=[], evidence=["t4", "t3", "t0"])])
    # t3 (assistant) and t0 (another window's target) exist in the episode but are not this window's targets
    g = ex.to_graph(CallRecord(["beam99:t4"], "p", result), "c1", by_short, "FROM_MESSAGE")
    ev = {r.end_node_id for r in g.relationships if r.type == "FROM_MESSAGE"}
    assert ev == {"beam99:t4"}


def test_on_error_string_from_config_is_coerced():
    assert MemoryExtractor(FakeLLM(), on_error="RAISE").on_error is OnError.RAISE
    assert MemoryExtractor(FakeLLM(), on_error="IGNORE").on_error is OnError.IGNORE
