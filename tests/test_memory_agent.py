"""Offline tests for kgx.memory.agent and kgx.memory.benchmarks (no network, no database)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from neo4j_graphrag.llm.types import LLMResponse, ToolCall, ToolCallResponse
from neo4j_graphrag.types import RetrieverResultItem

from kgx.memory import agent as A


class FakeLLM:
    """invoke_with_tools answers from a script; invoke returns a fixed answer. Records what it was sent."""

    model_name = "fake-model"
    model_params = {"reasoning_effort": "none"}

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=None)))

    def invoke_with_tools(self, input, tools, message_history=None, system_instruction=None):
        self.sent.append({"input": input, "history": list(message_history or []), "system": system_instruction,
                          "tools": [t.get_name() for t in tools]})
        return self.script.pop(0)

    def invoke(self, input, message_history=None, system_instruction=None):
        self.sent.append({"input": input, "history": list(message_history or []), "system": system_instruction, "tools": []})
        return LLMResponse(content="final answer")


def echo_tool(name="echo", kind="app", covers=()):
    tool = A.JsonSchemaTool(name, "echo the arguments", {"type": "object", "properties": {"x": {"type": "string"}}})
    return A.AgentTool(tool, lambda args: {"echo": args}, lambda r: (json.dumps(r), list(covers)), kind=kind)


def test_agent_answers_without_tools_in_one_call():
    llm = FakeLLM([ToolCallResponse(tool_calls=[], content="hello")])
    run = A.MemoryAgent(llm, tools=[echo_tool()]).run("hi")
    assert run.answer == "hello" and run.rounds == 1 and run.stopped == "answer"
    assert [m["role"] for m in run.transcript] == ["system", "user", "assistant"]


def test_agent_runs_tools_and_feeds_results_back_as_next_input():
    llm = FakeLLM([ToolCallResponse(tool_calls=[ToolCall(name="echo", arguments={"x": "1"})], content=None),
                   ToolCallResponse(tool_calls=[], content="done")])
    run = A.MemoryAgent(llm, tools=[echo_tool(kind="memory", covers=["m1"])]).run("question")
    assert run.answer == "done" and run.rounds == 2
    second = llm.sent[1]
    assert second["input"].startswith(A.TOOL_RESULTS_HEADER) and '"x": "1"' in second["input"]
    assert second["history"][0] == {"role": "user", "content": "question"}
    assert second["history"][1]["role"] == "assistant" and "echo(" in second["history"][1]["content"]
    roles = [m["role"] for m in run.transcript]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert run.transcript[2]["tool_calls"][0]["id"] == run.transcript[3]["tool_call_id"] == "call_1"
    assert run.covers == {"m1"} and run.memory_calls == 1


def test_agent_ignores_empty_tool_call_names_and_unknown_tools():
    llm = FakeLLM([ToolCallResponse(tool_calls=[ToolCall(name="nope", arguments={})]),
                   ToolCallResponse(tool_calls=[ToolCall(name="", arguments={})], content="ok")])
    run = A.MemoryAgent(llm, tools=[echo_tool()]).run("q")
    assert run.answer == "ok"
    assert "unknown tool" in run.tool_uses[0].text


def test_agent_stops_after_max_rounds_with_a_plain_call():
    loop = [ToolCallResponse(tool_calls=[ToolCall(name="echo", arguments={"x": str(i)})]) for i in range(5)]
    llm = FakeLLM(loop)
    run = A.MemoryAgent(llm, tools=[echo_tool()], max_rounds=2).run("q")
    assert run.stopped == "max_rounds" and run.answer == "final answer"
    assert llm.sent[-1]["tools"] == [] and A.FINAL_NUDGE in llm.sent[-1]["input"]


def test_prefetch_goes_into_the_system_prompt_and_covers():
    llm = FakeLLM([])
    agent = A.MemoryAgent(llm, prefetch=A.static_source("REMEMBERED", ["t1", "t2"]), context_title="Mem")
    run = agent.run("q")
    assert "## Mem\nREMEMBERED" in llm.sent[0]["system"]
    assert run.covers == {"t1", "t2"} and run.answer == "final answer"


def test_history_is_passed_to_the_model():
    llm = FakeLLM([ToolCallResponse(tool_calls=[], content="a1"), ToolCallResponse(tool_calls=[], content="a2")])
    chat = A.Conversation(A.MemoryAgent(llm, tools=[echo_tool()]))
    chat.send("first")
    chat.send("second")
    assert llm.sent[1]["history"] == [{"role": "user", "content": "first"}, {"role": "assistant", "content": "a1"}]
    ep = A.turns_episode(chat.turns, session_id="ns/demo:s0", source="ns/demo", user_id="u")
    assert [u.id for u in ep.utterances] == ["ns/demo:s0:t0", "ns/demo:s0:t1", "ns/demo:s0:t2", "ns/demo:s0:t3"]


def test_tool_errors_are_shown_to_the_model():
    def boom(args):
        raise RuntimeError("app down")

    tool = A.AgentTool(A.JsonSchemaTool("boom", "fails", {"type": "object", "properties": {}}), boom)
    llm = FakeLLM([ToolCallResponse(tool_calls=[ToolCall(name="boom", arguments={})]), ToolCallResponse(tool_calls=[], content="sorry")])
    run = A.MemoryAgent(llm, tools=[tool]).run("q")
    assert run.tool_uses[0].error.startswith("RuntimeError") and "app down" in llm.sent[1]["input"]


def test_aliases_mask_and_unmask_round_trip():
    al = A.Aliases()
    real = '{"id": "evt_1764800000123", "doc": "doc_' + "ab" * 16 + '", "sent_at": "2026-12-03T15:29:44.123456Z"}'
    shown = al.mask(real)
    assert "1764800000123" not in shown and "ab" * 16 not in shown and "15:29:44" not in shown
    assert al.mask(real) == shown  # stable within a conversation
    again = A.Aliases().mask(real.replace("1764800000123", "1764800999999"))
    assert again == shown  # a later run sees the same stand-ins
    args = {"event_id": "evt_1700000000001", "list": ["doc_" + "0" * 31 + "2"]}
    assert al.unmask(args) == {"event_id": "evt_1764800000123", "list": ["doc_" + "ab" * 16]}


def test_json_schema_tool_passes_schema_through():
    schema = {"type": "object", "properties": {"limit": {"anyOf": [{"type": "integer"}, {"type": "null"}], "default": None}}}
    t = A.JsonSchemaTool("list_inbox", "d", schema)
    assert t.get_parameters() == schema
    assert "limit" not in t.get_parameters(exclude=["limit"])["properties"]


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def get_search_results(self, query_text: str, top_k: int = 10):
        raise NotImplementedError

    def search(self, query_text, top_k=10):
        self.calls.append((query_text, top_k))
        items = [RetrieverResultItem(content=f"m{i}", metadata={"covers": [f"t{i}"]}) for i in range(top_k)]
        return SimpleNamespace(items=items)

    def convert_to_tool(self, name, description, parameter_descriptions=None):
        return A.JsonSchemaTool(name, description, {"type": "object", "properties": {"query_text": {"type": "string"},
                                                                                    "top_k": {"type": "integer"}}})


def test_recall_tool_clamps_top_k_and_renders_covers():
    r = FakeRetriever()
    tool = A.recall_tool(r, max_k=5)
    import asyncio

    text, covers = tool.render(asyncio.run(tool.call({"query_text": "x", "top_k": 50})))
    assert r.calls[-1] == ("x", 5) and covers == [f"t{i}" for i in range(5)] and text.splitlines()[0] == "m0"
    asyncio.run(tool.call({"query_text": "y", "top_k": "bad"}))
    assert r.calls[-1] == ("y", 5)  # an unparseable top_k falls back to default_k, then the clamp


def test_retriever_source():
    src = A.retriever_source(FakeRetriever(), top_k=3)
    rec = src("q")
    assert rec.items == 3 and rec.covers == ["t0", "t1", "t2"] and rec.tokens > 0


def test_usage_cost_and_paired_bootstrap():
    run = A.AgentRun(answer="", transcript=[], calls=[
        {"model": "gpt-5.6-luna", "ms": 100.0, "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
                                                         "prompt_tokens_details": {"cached_tokens": 500}}},
        {"model": "gpt-5.6-luna", "ms": None, "usage": {"prompt_tokens": 10, "completion_tokens": 1}}])
    assert run.prompt_tokens == 1010 and run.cached_tokens == 500 and run.completion_tokens == 101
    assert run.usd == pytest.approx((500 * 0.2 + 500 * 0.02 + 100 * 1.2 + 10 * 0.2 + 1 * 1.2) / 1e6)
    assert run.llm_ms is None
    s = A.paired_bootstrap([1, 1, 0, 1], [0, 1, 0, 0], n=500)
    assert s["diff"] == pytest.approx(0.5) and s["better"] == 2 and s["worse"] == 0 and s["same"] == 2
    assert s["lo"] <= s["diff"] <= s["hi"]
    mean, lo, hi = A.bootstrap_mean([0.0, 1.0], n=200)
    assert mean == 0.5 and 0 <= lo <= hi <= 1


def test_latency_log_round_trip(tmp_path):
    log = A.LatencyLog(tmp_path / "lat.json")
    log.record("k", 12.34)
    log.save()
    assert A.LatencyLog(tmp_path / "lat.json").get("k") == 12.3


# ---------------------------------------------------------------------------------------------
# benchmarks
# ---------------------------------------------------------------------------------------------

from datetime import datetime  # noqa: E402

from kgx import bench  # noqa: E402
from kgx.memory import benchmarks as BM  # noqa: E402


def tiny_conv():
    ts1, ts2 = datetime(2024, 3, 1), datetime(2024, 4, 1)
    s1 = [bench.Turn(1, 0, "user", "I like red shoes. " * 20, ts=ts1), bench.Turn(2, 0, "assistant", "Noted. " * 20, ts=ts1)]
    s2 = [bench.Turn(3, 1, "user", "Budget is $100.", ts=ts2), bench.Turn(4, 1, "assistant", "Got it.", ts=ts2)]
    return bench.BeamConversation("99", "t", "c", [s1, s2], [])


def test_beam_transcript_and_truncation():
    conv = tiny_conv()
    text, covers, dropped = BM.beam_transcript(conv)
    assert "### Session 1 (2024-03-01)" in text and "### Session 2 (2024-04-01)" in text and dropped == 0
    assert covers == ["beam99:t1", "beam99:t2", "beam99:t3", "beam99:t4"]
    small, covers2, dropped2 = BM.beam_transcript(conv, max_tokens=40)
    assert dropped2 >= 1 and "earliest turns omitted" in small and "Budget is $100." in small
    assert covers2 == covers[dropped2:]


def test_turn_pairs_and_pair_index():
    conv = tiny_conv()
    pairs = BM.turn_pairs(conv, ns="x")
    assert [p["covers"] for p in pairs] == [["x/beam99:t1", "x/beam99:t2"], ["x/beam99:t3", "x/beam99:t4"]]

    class Emb:
        def embed_many(self, texts):
            return [[1.0, 0.0] if "red" in t else [0.0, 1.0] for t in texts]

        def embed_query(self, q):
            return [0.0, 1.0] if "budget" in q else [1.0, 0.0]

    idx = BM.PairIndex(pairs, Emb())
    assert idx.search("my budget", 1)[0]["turn"] == 3
    rec = idx.source(2)("budget")
    assert rec.items == 2 and rec.covers == ["x/beam99:t1", "x/beam99:t2", "x/beam99:t3", "x/beam99:t4"]


def test_trajectory_text_clips_results():
    tr = bench.Trajectory("travel", "1-x", [
        bench.TrajectoryMessage(0, "system", "sys", []),
        bench.TrajectoryMessage(1, "user", "cancel", []),
        bench.TrajectoryMessage(2, "assistant", "done", [bench.ToolCall("get_booking", {"id": 1}, {"a": "z" * 2000})])])
    text = BM.trajectory_text(tr, result_chars=50)
    assert "sys" not in text and "USER: cancel" in text and "TOOL get_booking" in text and "[…]" in text


def test_run_marker_only_after_run_one():
    seen = []
    marked = BM._RunMarked(SimpleNamespace(create=lambda **kw: seen.append(kw)))
    marked.create(model="m")
    tok = BM.STATE_RUN.set(3)
    try:
        marked.create(model="m", metadata={"a": "b"})
    finally:
        BM.STATE_RUN.reset(tok)
    assert "metadata" not in seen[0] and seen[1]["metadata"] == {"a": "b", "kgx_run": "3"}


def test_mcp_result_text():
    ok = SimpleNamespace(content=[SimpleNamespace(text='{"ok": true}')], isError=False)
    bad = SimpleNamespace(content=[SimpleNamespace(text="boom")], isError=True)
    assert BM.mcp_result_text(ok) == '{"ok": true}'
    assert json.loads(BM.mcp_result_text(bad)) == {"error": "boom"}


def test_fill_defaults_records_what_the_server_executes():
    llm = FakeLLM([ToolCallResponse(tool_calls=[ToolCall(name="create_doc", arguments={"title": "t"})]),
                   ToolCallResponse(tool_calls=[], content="ok")])
    schema = {"type": "object", "properties": {"title": {"type": "string"},
                                               "folder": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}}}
    seen = []
    tool = A.AgentTool(A.JsonSchemaTool("create_doc", "d", schema), lambda a: seen.append(a) or "{}",
                       lambda r: (r, []), prepare=A.fill_defaults(schema))
    run = A.MemoryAgent(llm, tools=[tool]).run("q")
    assert seen == [{"folder": None, "title": "t"}]
    assert run.transcript[2]["tool_calls"][0]["arguments"] == {"folder": None, "title": "t"}
    assert '"title": "t"' in llm.sent[1]["history"][1]["content"] and "folder" not in llm.sent[1]["history"][1]["content"]


def test_cached_retriever_replays_from_disk(tmp_path):
    r = FakeRetriever()
    c = A.CachedRetriever(r, tmp_path / "ctx.json", "x")
    first = c.search(query_text="q", top_k=2)
    again = A.CachedRetriever(FakeRetriever(), tmp_path / "ctx.json", "x").search(query_text="q", top_k=2)
    assert [i.content for i in first.items] == [i.content for i in again.items] == ["m0", "m1"]
    assert again.items[0].metadata["covers"] == ["t0"] and len(r.calls) == 1
    src = A.retriever_source(c, top_k=2)
    assert src("q").covers == ["t0", "t1"] and c.hits == 1


def test_cached_retriever_is_invalidated_by_version(tmp_path):
    r = FakeRetriever()
    A.CachedRetriever(r, tmp_path / "c.json", "x", version="v1").search(query_text="q", top_k=1)
    A.CachedRetriever(r, tmp_path / "c.json", "x", version="v1").search(query_text="q", top_k=1)
    assert len(r.calls) == 1
    A.CachedRetriever(r, tmp_path / "c.json", "x", version="v2").search(query_text="q", top_k=1)
    assert len(r.calls) == 2


def test_learning_store_skips_similar_and_adds_support(monkeypatch):
    store_ = BM.LearningStore.__new__(BM.LearningStore)
    store_.fanout, store_.support_weight, store_.calls = 4, 0.01, []
    rows = [{"key": "a", "statement": "A", "applies_when": "x", "task_id": "1", "support": 1, "score": 0.90, "similar": ["b"]},
            {"key": "b", "statement": "B", "applies_when": "x", "task_id": "2", "support": 4, "score": 0.895, "similar": ["a"]},
            {"key": "c", "statement": "C", "applies_when": "y", "task_id": "3", "support": 1, "score": 0.80, "similar": []},
            {"key": "d", "statement": "D", "applies_when": "z", "task_id": "4", "support": 1, "score": 0.70, "similar": []}]
    monkeypatch.setattr(store_, "candidates", lambda q, n: [dict(r) for r in rows])
    out = store_.retrieve("q", top_k=2)
    # b's support (log2 4 = 2 → +0.02) lifts it over a; a is then skipped as SIMILAR to b
    assert [o.split(" (applies")[0] for o in out] == ["B", "C"]


def test_dolphin_grade_on_the_pinned_graders():
    pytest.importorskip("yaml")
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "output" / "bench" / "dolphinbench"
    if not (root / "graders" / "mechanical.py").exists():
        pytest.skip("DolphinBench harness not downloaded")
    spec = {"test": "DM Cyrus", "grade": {"type": "tool_trace", "config": {"check_version": 2, "today": "2028-01-01", "assertions": [
        {"type": "field_equals", "tool": "send_slack_dm", "action_id": "t_dm", "path": "result.user", "value": "cyrus", "check_id": "t_00"}]}}}
    msgs = [{"role": "user", "content": "[2028-01-01] DM Cyrus"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "name": "send_slack_dm", "arguments": {"user": "cyrus", "message": "hi"}}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
            {"role": "tool", "tool_call_id": "c1", "content": '{"ok": true, "user": "cyrus"}'},
            {"role": "assistant", "content": "sent", "usage": {"prompt_tokens": 12, "completion_tokens": 1}}]
    ok = BM.dolphin_grade(spec, {"row": {"messages": msgs, "app_calls": [
        {"tool": "send_slack_dm", "args": {"user": "cyrus", "message": "hi"}, "result": {"ok": True, "user": "cyrus"}}]}})
    assert ok["passed"] and ok["checks"][0]["type"] == "field_equals"
    bad = BM.dolphin_grade(spec, {"row": {"messages": msgs, "app_calls": [
        {"tool": "send_slack_dm", "args": {"user": "cyrus", "message": "hi"}, "result": {"ok": True, "user": "hema"}}]}})
    assert not bad["passed"]


def test_stratified_paired_bootstrap():
    a, b = [1, 1, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0]
    plain = A.paired_bootstrap(a, b, n=2000)
    strat = A.paired_bootstrap(a, b, n=2000, groups=["x", "x", "x", "y", "y", "y"])
    assert plain["diff"] == strat["diff"] == 0.5
    # every resample keeps three x and three y items, and they are constant within group: no spread left
    assert strat["lo"] == strat["hi"] == 0.5 and plain["hi"] - plain["lo"] > 0
