"""kgx.memory.lexical without a database or an API: loading, chunk strategies, scoring, caches."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime

import pytest
from neo4j_graphrag.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.components.types import LoadedDocument

from kgx.memory import conversation as cv
from kgx.memory import lexical as lx


def _episode() -> cv.Episode:
    ts = datetime(2024, 3, 12)
    turns = [
        ("user", "I'm Darryl. I prefer black sneakers."),
        ("assistant", "Noted! Black goes with everything."),
        ("user", "My friend Kyle works at Finish Line."),
        ("assistant", "Great, he might get you a discount."),
        ("user", "I'll visit Foot Locker on Saturday at 3 PM."),
    ]
    utts = [cv.Utterance(f"nb19/beam99:t{i}", role, text, ts) for i, (role, text) in enumerate(turns)]
    utts[1].tool_uses = [cv.ToolUse("lookup", {"id": "BK-1000"}, {"ok": True})]
    return cv.Episode("nb19/beam99:s0", "nb19/beam:99", "u1", utts, "test", {"session": 0})


def test_episode_json_round_trip(tmp_path):
    ep = _episode()
    path = lx.write_episode_json(ep, tmp_path / "ep.json")
    back = lx.episode_from_dict(json.loads(path.read_text()))
    assert back.id == ep.id and back.source == ep.source and back.user_id == ep.user_id
    assert [u.text for u in back.utterances] == [u.text for u in ep.utterances]
    assert back.utterances[0].ts == ep.utterances[0].ts
    assert back.utterances[1].tool_uses[0].arguments == {"id": "BK-1000"}


def test_loader_turn_splitter_scoper_equals_episode_chunks(tmp_path):
    ep = _episode()
    path = lx.write_episode_json(ep, tmp_path / "ep.json")
    loader = lx.ConversationLoader()
    doc = asyncio.run(loader.run(path, metadata={"note": "x"}))
    assert isinstance(doc, LoadedDocument)
    assert doc.document_info.uid == ep.id and doc.document_info.metadata["source"] == "nb19/beam:99"
    assert doc.document_info.metadata["note"] == "x"
    assert loader.episodes[str(path)].id == ep.id
    chunks = asyncio.run(cv.TurnSplitter().run(doc.text))
    scoped = asyncio.run(lx.ChunkScoper().run(chunks, doc.document_info)).chunks
    direct = cv.episode_chunks(ep).chunks
    assert [c.uid for c in scoped] == [c.uid for c in direct]
    assert [c.text for c in scoped] == [c.text for c in direct]
    assert [c.metadata for c in scoped] == [{k: v for k, v in c.metadata.items() if k != "tools"} for c in direct]


def test_markdown_export_has_one_heading_per_turn():
    md = lx.episode_markdown(_episode())
    assert md.count("\n### ") == 5 and "`t4`" in md


def test_strategies_cover_the_right_turns():
    ep = _episode()
    turns = lx.turn_chunks([ep])
    assert len(turns) == 5 and turns[0].turn_ids == ["nb19/beam99:t0"] and turns[0].text == ep.utterances[0].text
    ex = lx.exchange_chunks([ep])
    assert [u.turn_ids for u in ex] == [["nb19/beam99:t0", "nb19/beam99:t1"], ["nb19/beam99:t2", "nb19/beam99:t3"], ["nb19/beam99:t4"]]
    assert ex[0].text.startswith("User: I'm Darryl") and "\nAssistant: Noted" in ex[0].text
    win = lx.window_chunks([ep], window=4, stride=2)
    assert [len(u.turn_ids) for u in win] == [4, 3]
    assert win[1].turn_ids[0] == "nb19/beam99:t2"


def test_fixed_chunks_map_back_to_turns_and_count_cuts():
    ep = _episode()
    text, spans = lx.session_text(ep)
    assert text[spans[2][0] : spans[2][1]] == "User: My friend Kyle works at Finish Line."
    splitter = FixedSizeSplitter(chunk_size=60, chunk_overlap=10, approximate=True)
    chunks = list(splitter.iter_chunks(text))
    offsets = lx.locate(text, chunks)
    assert all(text[s:e] == c.text for c, (s, e) in zip(chunks, offsets))
    units = lx.fixed_chunks([ep], splitter)
    assert len(units) == len(chunks) and all(u.turn_ids for u in units)
    stats = lx.boundary_stats(text, spans, offsets)
    assert stats["chunks"] == len(chunks) and stats["multi_speaker"] >= 1
    # the turn splitter never cuts inside a turn
    turn_offsets = [(s, e) for s, e, _, _ in spans]
    assert lx.boundary_stats(text, spans, turn_offsets)["cut_inside_turn"] == 0


def test_rank_and_recall_rows():
    units = [lx.Unit("a", "alpha", ["t1"], "s", "x"), lx.Unit("b", "beta gamma", ["t2", "t3"], "s", "x"),
             lx.Unit("c", "delta", ["t4"], "s", "x")]
    order = lx.rank([1.0, 0.0], [[0.0, 1.0], [1.0, 0.1], [0.5, 0.5]], k=3)
    assert order == [1, 2, 0]
    ranked = [units[i] for i in order]
    rows = lx.recall_rows("p", ranked, {"t3", "t1"}, ks=[1, 2, 3], count_tokens=lambda s: len(s.split()))
    assert [r["recall"] for r in rows] == [0.5, 0.5, 1.0]
    assert [r["any_hit"] for r in rows] == [1.0, 1.0, 1.0]
    assert [r["tokens"] for r in rows] == [2, 3, 4]


def test_capture_logs():
    import logging

    with lx.capture_logs("kgx.test.capture") as records:
        logging.getLogger("kgx.test.capture").debug("query: %s", "MATCH (n)")
    assert [r.getMessage() for r in records] == ["query: MATCH (n)"]


def test_timing_log_keeps_live_numbers(tmp_path):
    log = lx.TimingLog(tmp_path / "t.json")
    assert log.record("x", 2.5, live=True, requests=3)["seconds"] == 2.5
    again = lx.TimingLog(tmp_path / "t.json").record("x", 0.01, live=False)
    assert again["seconds"] == 2.5 and again["requests"] == 3 and again["live"] and again["measured_this_run"] is False


def test_timing_log_never_saves_a_cached_timing(tmp_path):
    log = lx.TimingLog(tmp_path / "t.json")
    out = log.record("y", 0.02, live=False)
    assert out["live"] is False and out["seconds"] == 0.02
    assert not (tmp_path / "t.json").exists()
    assert lx.TimingLog(tmp_path / "t.json").record("y", 3.0, live=True)["seconds"] == 3.0


def test_db_embed_cache_replays_and_records(tmp_path):
    calls, ledger = [], []

    def run_query(cypher, params):
        calls.append(cypher)
        if "embedBatch" in cypher:
            return [{"index": i, "vector": [float(i), 1.0]} for i in range(len(params["texts"]))]
        return [{"vector": [0.5, 0.5]}]

    cache = lx.DbEmbedCache(tmp_path / "db.json")
    out = cache.embed(run_query, ["a b", "c"], mode="batch", model="m", token="SECRET-TOKEN",
                      count_tokens=lambda s: len(s.split()), record=lambda m, n: ledger.append((m, n)))
    assert out["live"] and out["vectors"] == [[0.0, 1.0], [1.0, 1.0]] and ledger == [("m", 3)]
    single = cache.embed(run_query, ["a b", "c"], mode="single", model="m", token="k", count_tokens=len)
    assert len(single["seconds"]) == 2 and len(calls) == 3
    replay = lx.DbEmbedCache(tmp_path / "db.json", offline=True).embed(
        run_query, ["a b", "c"], mode="batch", model="m", token=None, count_tokens=len)
    assert not replay["live"] and replay["vectors"] == out["vectors"] and len(calls) == 3
    assert "SECRET-TOKEN" not in (tmp_path / "db.json").read_text()  # the key is never stored
    with pytest.raises(RuntimeError):
        lx.DbEmbedCache(tmp_path / "db.json", offline=True).embed(run_query, ["new"], mode="batch", model="m",
                                                                     token="k", count_tokens=len)


def test_filterable_properties_reads_the_properties_column():
    class Drv:
        def __init__(self, rows):
            self.rows = rows

        def execute_query(self, cypher, params):
            return self.rows, None, None

    row = {"properties": ["embedding", "user_id", "source"], "options": {"indexConfig": {"vector.dimensions": 1536}}}
    assert lx.filterable_properties(Drv([row]), "x") == ["user_id", "source"]
    old = {"properties": ["embedding"], "options": {"indexConfig": {"vector.filterable_properties": ["role"]}}}
    assert lx.filterable_properties(Drv([old]), "x") == ["role"]
    with pytest.raises(KeyError):
        lx.filterable_properties(Drv([]), "x")


def test_locate_requires_exact_substrings():
    from neo4j_graphrag.components.types import TextChunk

    assert lx.locate("abc def", [TextChunk(text="abc", index=0), TextChunk(text="def", index=1)]) == [(0, 3), (4, 7)]
    with pytest.raises(ValueError):
        lx.locate("abc def", [TextChunk(text="abc  def", index=0)])


def test_recall_rows_with_empty_gold_is_nan():
    import math

    rows = lx.recall_rows("p", [lx.Unit("a", "x y", ["t1"], "s", "x")], set(), ks=[1], count_tokens=lambda s: 2)
    assert math.isnan(rows[0]["recall"]) and rows[0]["any_hit"] == 0.0 and rows[0]["tokens"] == 2


def test_exchange_chunks_starting_with_assistant():
    ep = _episode()
    ep.utterances = ep.utterances[1:]  # assistant, user, assistant, user
    ex = lx.exchange_chunks([ep])
    assert [u.turn_ids for u in ex] == [["nb19/beam99:t1"], ["nb19/beam99:t2", "nb19/beam99:t3"], ["nb19/beam99:t4"]]


def test_window_chunks_stride_larger_than_window_and_empty():
    ep = _episode()
    win = lx.window_chunks([ep], window=1, stride=2)
    assert [u.turn_ids for u in win] == [["nb19/beam99:t0"], ["nb19/beam99:t2"], ["nb19/beam99:t4"]]
    empty = cv.Episode("e", "s", "u", [], "")
    assert lx.window_chunks([empty]) == [] and lx.exchange_chunks([empty]) == [] and lx.turn_chunks([empty]) == []


def test_db_embed_cache_batch_row_mismatch_and_partial_single(tmp_path):
    ledger = []
    cache = lx.DbEmbedCache(tmp_path / "db.json")
    with pytest.raises(RuntimeError):
        cache.embed(lambda c, p: [{"index": 0, "vector": [1.0]}], ["a", "b"], mode="batch", model="m", token="k",
                    count_tokens=lambda s: 1, record=lambda m, n: ledger.append(n))
    assert ledger == [2]
    calls = []

    def flaky(cypher, params):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("provider down")
        return [{"vector": [1.0]}]

    with pytest.raises(RuntimeError):
        cache.embed(flaky, ["a", "b", "c"], mode="single", model="m", token="k",
                    count_tokens=lambda s: 1, record=lambda m, n: ledger.append(n))
    assert ledger == [2, 1] and not (tmp_path / "db.json").exists()
