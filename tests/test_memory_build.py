"""kgx.memory.build (Batch API path) and kgx.memory.evaluate, with fakes: no network, no DB."""

from __future__ import annotations

import asyncio
import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from kgx import glm
from kgx.memory import build, evaluate
from kgx.memory import conversation as cv
from kgx.memory.extract import MemoryExtractor
from kgx.memory.schema import MemoryExtraction


def _episode() -> cv.Episode:
    ts = datetime(2023, 3, 5)
    texts = ["I prefer cortados.", "Kyle works at Finish Line.", "Visiting Foot Locker Saturday 3 PM."]
    utts = [cv.Utterance(f"dolphin-alex:m00000{i}", "user", t, ts) for i, t in enumerate(texts)]
    return cv.Episode("dolphin-alex:2023-03-05", "dolphin:alex", "dolphin-alex", utts, "alex")


def _llm():
    from neo4j_graphrag.llm import OpenAILLM

    return OpenAILLM(model_name="gpt-5.5-2026-04-23", model_params={"reasoning_effort": "low"}, api_key="test")


def _completion(content: str, prompt: int = 1000, completion: int = 200, cached: int = 0) -> dict:
    return {
        "id": "x", "object": "chat.completion", "created": 0, "model": "gpt-5.5-2026-04-23",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion,
                  "prompt_tokens_details": {"cached_tokens": cached}, "completion_tokens_details": {"reasoning_tokens": 50}},
    }


EMPTY = MemoryExtraction(entities=[], memories=[], relations=[]).model_dump_json()


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.delenv("KGX_OPENAI_OFFLINE", raising=False)
    monkeypatch.setenv("KGX_OPENAI_BUDGET_USD", "100")
    monkeypatch.setattr(glm, "STATS", glm.Stats())
    monkeypatch.setattr(build, "BATCH_DIR", tmp_path / "batches")
    return glm.Store(root=tmp_path / "cache", ledger=tmp_path / "ledger.jsonl")


def test_capture_requests_match_the_cache_keys_of_a_live_run(cache):
    ex = MemoryExtractor(_llm(), targets_per_call=2)
    requests = build.capture_requests(ex, [_episode()])
    assert len(requests) == 2  # 3 targets, 2 per call
    assert requests[0]["model"] == "gpt-5.5-2026-04-23" and requests[0]["reasoning_effort"] == "low"
    assert requests[0]["response_format"]["json_schema"]["strict"] is True
    assert ex.records == []  # the real extractor is untouched

    class AsyncFake:
        async def create(self, **kwargs):
            from openai.types.chat import ChatCompletion

            return ChatCompletion.model_validate(_completion(EMPTY))

    live = _llm()
    live.async_client = glm.CachedClient(SimpleNamespace(chat=SimpleNamespace(completions=AsyncFake()),
                                                         embeddings=None), cache, is_async=True)
    asyncio.run(MemoryExtractor(live, targets_per_call=2).run(cv.episode_chunks(_episode())))
    for line in build.batch_lines(requests):
        assert cache.get(line["custom_id"]) is not None, "a captured request must hit the live run's cache key"
        assert line["url"] == "/v1/chat/completions" and line["body"] == requests[build.batch_lines(requests).index(line)]


def test_collect_batch_writes_cache_and_ledger_at_batch_price(cache, monkeypatch):
    requests = build.capture_requests(MemoryExtractor(_llm(), targets_per_call=2), [_episode()])
    keys = [glm.request_key("chat", r) for r in requests]
    output = "\n".join(json.dumps({"custom_id": k, "response": {"status_code": 200, "body": _completion(EMPTY)}})
                       for k in keys)
    fake = SimpleNamespace(
        batches=SimpleNamespace(retrieve=lambda _id: SimpleNamespace(
            status="completed", request_counts=None, completed_at=110, failed_at=None, expired_at=None,
            cancelled_at=None, output_file_id="out", error_file_id=None)),
        files=SimpleNamespace(content=lambda _id: SimpleNamespace(text=output)),
    )
    monkeypatch.setattr(glm, "client", lambda **kw: fake)
    job = build.BatchJob("t", "test.batch", keys, requests, batch_id="b1", status="in_progress", submitted_at=100.0)
    job = build.collect_batch(job, cache=cache)
    assert job.status == "collected" and job.turnaround_s == 10.0 and not job.errors
    assert all(cache.get(k) is not None for k in keys)
    entries = glm.ledger_entries(cache.ledger)
    assert [e.kind for e in entries] == ["batch", "batch"]
    assert job.usd == pytest.approx(job.usd_at_sync_price / 2)
    assert entries[0].usd == pytest.approx(glm.cost_usd("gpt-5.5", 1000, 0, 200) / 2)
    # a second submit finds everything cached and sends nothing
    assert build.submit_batch("t2", requests, tag="x", cache=cache).status == "cached"


def test_submit_refuses_offline(cache, monkeypatch):
    monkeypatch.setenv("KGX_OPENAI_OFFLINE", "1")
    requests = build.capture_requests(MemoryExtractor(_llm(), targets_per_call=8), [_episode()])
    with pytest.raises(glm.CacheMiss):
        build.submit_batch("t", requests, tag="x", cache=cache)


def test_run_works_inside_a_running_loop():
    async def inner():
        return build._run(asyncio.sleep(0, result=7))

    assert asyncio.run(inner()) == 7
    assert build._run(asyncio.sleep(0, result=3)) == 3


# ---------------------------------------------------------------------------------------------
# evaluate
# ---------------------------------------------------------------------------------------------


class FakeJudge:
    """A graphrag-shaped LLM that answers from a function of the request."""

    def __init__(self, answer):
        self.answer, self.calls = answer, []

    async def ainvoke(self, messages, response_format=None):
        self.calls.append((messages, response_format))
        return SimpleNamespace(content=json.dumps(self.answer(messages, response_format)))


MEMS = [
    {"kind": "preference", "statement": "The user likes cortados.", "aspect": "coffee", "value": "cortado",
     "evidence": ["dolphin-alex:m000001"]},
    {"kind": "fact", "statement": "Kyle works at Finish Line.", "evidence": ["dolphin-alex:m000002", "dolphin-alex:m000003"]},
]


def test_ids_and_overlap():
    assert evaluate.dolphin_message_id("alex", "000012") == "dolphin-alex:m000012"
    assert evaluate.dolphin_message_id("alex", "000012", ns="nb21") == "nb21/dolphin-alex:m000012"
    assert evaluate.beam_message_id("15", 62) == "beam15:t62"
    assert evaluate.evidence_overlap(MEMS, ["dolphin-alex:m000003"]) == [MEMS[1]]
    assert evaluate.evidence_overlap(MEMS, []) == []


def test_render_memories_keys():
    text = evaluate.render_memories(MEMS)
    assert text.splitlines()[0].startswith("[M1] (preference) The user likes cortados.")
    assert "aspect=coffee" in text and text.splitlines()[1].startswith("[M2] (fact)")


def test_judge_fact_no_candidates_skips_the_call():
    judge = FakeJudge(lambda m, f: {"verdict": "stated", "memories": ["M1"], "reason": ""})
    v = asyncio.run(evaluate.judge_fact(judge, "Alex likes cortados", []))
    assert v.verdict == "absent" and judge.calls == []
    v = asyncio.run(evaluate.judge_fact(judge, "Alex likes cortados", MEMS))
    assert v.verdict == "stated" and v.memories == ["M1"]
    messages, fmt = judge.calls[0]
    assert "[M2]" in messages[0]["content"] and messages[1]["content"] == "GOLD: Alex likes cortados"
    assert fmt is evaluate.FactVerdict


def test_judge_fact_rubrics():
    judge = FakeJudge(lambda m, f: {"verdict": "partial", "memories": ["M1"], "reason": ""})
    mems = [{**MEMS[0], "observed_at": "2023-03-05"}]
    asyncio.run(evaluate.judge_fact(judge, "g", mems))
    asyncio.run(evaluate.judge_fact(judge, "g", mems, rubric="strict"))
    key, strict = judge.calls[0][0][0]["content"], judge.calls[1][0][0]["content"]
    for text in (key, strict):
        assert "observed 2023-03-05" in text and "Alex Valdez" in text
    assert "EVERY detail" in strict and "EVERY detail" not in key
    with pytest.raises(ValueError):
        asyncio.run(evaluate.judge_fact(judge, "g", mems, rubric="loose"))


def test_judge_support_and_kind():
    judge = FakeJudge(lambda m, f: {"verdict": "trivial", "reason": "small talk"} if f is evaluate.SupportVerdict
                      else {"kind": "preference"})
    assert asyncio.run(evaluate.judge_support(judge, MEMS[0], ["I prefer cortados."])).verdict == "trivial"
    assert "[turn 1] I prefer cortados." in judge.calls[0][0][1]["content"]
    assert asyncio.run(evaluate.classify_kind(judge, "Alex likes cortados")) == "preference"


def test_miss_reason_and_recall():
    assert evaluate.miss_reason("stated", "absent") == "hit"
    assert evaluate.miss_reason("absent", "stated") == "evidence mislinked"
    assert evaluate.miss_reason("partial", "stated", all_match_linked="none") == "evidence mislinked"
    assert evaluate.miss_reason("partial", "stated", all_match_linked="all") == "judges disagree"
    assert evaluate.miss_reason("partial", "stated", all_match_linked="some") == "partly unlinked"
    assert evaluate.miss_reason("partial", "partial") == "extracted but wrong"
    assert evaluate.miss_reason("absent", "partial", all_match_linked="none") == "wrong and unlinked"
    assert evaluate.miss_reason("absent", "partial", all_match_linked="all") == "extracted but wrong"
    assert evaluate.miss_reason("absent", "absent") == "not extracted"
    assert evaluate.recall(["stated", "partial", "absent", "stated"]) == 0.5
    assert evaluate.recall(["stated", "partial"], partial_credit=0.5) == 0.75
    assert evaluate.recall([]) == 0.0


def test_link_state():
    ids = ["dolphin-alex:m000002"]
    assert evaluate.link_state([MEMS[1]], ids) == "all"
    assert evaluate.link_state(MEMS, ids) == "some"
    assert evaluate.link_state([MEMS[0]], ids) == "none"
    assert evaluate.link_state([], ids) is None


def test_distribution_and_wilson():
    d = evaluate.distribution(["fact", "fact", "preference", "goal"])
    assert list(d) == ["preference", "decision", "fact", "goal", "commitment", "instruction"]
    assert d["fact"] == 0.5 and sum(d.values()) == pytest.approx(1.0)
    lo, hi = evaluate.wilson(50, 60)
    assert lo < 50 / 60 < hi and 0 <= lo and hi <= 1
    assert evaluate.wilson(0, 0) == (0.0, 0.0)


def test_gather_limited_order_and_warm():
    order = []

    async def job(i):
        order.append(i)
        await asyncio.sleep(0)
        return i * 2

    out = asyncio.run(evaluate.gather_limited([job(i) for i in range(5)], limit=2, warm_first=True))
    assert out == [0, 2, 4, 6, 8] and order[0] == 0


def test_submit_records_a_refusal(cache, monkeypatch):
    import httpx
    import openai

    def refuse(**kw):
        raise openai.AuthenticationError("Missing scopes: api.files.write", response=httpx.Response(
            401, request=httpx.Request("POST", "https://api.openai.com/v1/files")), body=None)

    monkeypatch.setattr(glm, "client", lambda **kw: SimpleNamespace(files=SimpleNamespace(create=refuse)))
    requests = build.capture_requests(MemoryExtractor(_llm(), targets_per_call=8), [_episode()])
    job = build.submit_batch("r", requests, tag="x", cache=cache)
    assert job.status == "refused" and "api.files.write" in job.errors[0]
    assert build.BatchJob.load("r").status == "refused"
    assert glm.ledger_entries(cache.ledger) == []


# ---------------------------------------------------------------------------------------------
# build: pending sessions, warnings, forced re-ingest, the batch state machine (fake driver)
# ---------------------------------------------------------------------------------------------


class FakeDriver:
    """Answers ``execute_query`` from a function of the Cypher; records every query."""

    def __init__(self, answer):
        self.answer, self.queries = answer, []

    def execute_query(self, cypher, params=None, **kw):
        self.queries.append((cypher, {**(params or {}), **kw}))
        rows = self.answer(cypher, {**(params or {}), **kw})
        return [SimpleNamespace(data=lambda r=r: r) for r in rows], None, None


def _sessions_answer(sessions):
    def answer(cypher, params):
        if "build_status AS status" in cypher:
            return [{"id": sid, **props} for sid, props in sessions.items() if sid in params["ids"]]
        return []
    return answer


def test_pending_skips_complete_and_legacy_but_not_half_written():
    eps = [cv.Episode(f"s{i}", "x", "u", []) for i in range(4)]
    drv = FakeDriver(_sessions_answer({"s0": {"status": "complete"}, "s1": {"status": None},
                                       "s2": {"status": "writing"}}))
    assert [e.id for e in build._pending(drv, eps, force=False)] == ["s2", "s3"]
    assert len(build._pending(drv, eps, force=True)) == 4


def test_aensure_episodes_skips_built_sessions_and_warns_on_settings(monkeypatch):
    eps = [cv.Episode(f"s{i}", "x", "u", []) for i in range(2)]
    drv = FakeDriver(_sessions_answer({"s0": {"status": "complete", "targets_per_call": "8"},
                                       "s1": {"status": None, "targets_per_call": None}}))
    monkeypatch.setattr(build.store, "setup", lambda d: [])
    monkeypatch.setattr(build, "batch_embedder", lambda: None)

    async def no_ingest(*a, **k):
        raise AssertionError("nothing should be ingested")

    monkeypatch.setattr(build, "ingest", no_ingest)
    ex = MemoryExtractor(_llm(), targets_per_call=4)
    with pytest.warns(RuntimeWarning, match="targets_per_call != 4"):
        stats = asyncio.run(build.aensure_episodes(drv, eps, ex, tag="t"))
    assert [s.skipped for s in stats] == [True, True]
    assert build.extractor_settings(ex)["targets_per_call"] == "4"


def test_force_ingest_deletes_tool_artifacts_too():
    from kgx.memory.extract import ingest

    class Stop(Exception):
        pass

    def answer(cypher, params):
        if "count(s)" in cypher:
            return [{"n": 1}]
        raise Stop

    drv = FakeDriver(answer)
    with pytest.raises(Stop):
        asyncio.run(ingest(drv, _episode(), None, None, force=True))
    delete = drv.queries[-1][0]
    assert "(x:ToolCall)-[:USED|RETURNED]->(a:Artifact)" in delete and "DETACH DELETE a, x, m, s" in delete


def test_batch_extract_state_machine(cache, monkeypatch):
    monkeypatch.setattr(glm, "Store", lambda *a, **k: cache)
    ex = MemoryExtractor(_llm(), targets_per_call=8)
    requests = build.capture_requests(ex, [_episode()])
    keys = [glm.request_key("chat", r) for r in requests]
    build.BatchJob("j", "t", keys, requests, status="refused", errors=["401"]).save()
    submitted = []

    def fake_submit(name, reqs, *, tag, cache=None):
        submitted.append(name)
        return build.BatchJob(name, tag, keys, reqs, status="cached")

    monkeypatch.setattr(build, "submit_batch", fake_submit)
    assert build.batch_extract("j", ex, [_episode()], tag="t").status == "refused" and submitted == []
    assert build.batch_extract("j", ex, [_episode()], tag="t", retry_refused=True).status == "cached"
    assert submitted == ["j"]
    build.BatchJob("k", "t", ["not-a-key"], [], status="collected").save()
    with pytest.raises(ValueError, match="different requests"):
        build.batch_extract("k", ex, [_episode()], tag="t")


def test_estimate_batch_usd_is_half_price():
    req = {"model": "gpt-5.5-2026-04-23", "messages": [{"role": "user", "content": "word " * 1000}]}
    est = build.estimate_batch_usd([req], output_ratio=0.5)
    prompt = sum(__import__("kgx").bench.tokens(m["content"]) for m in req["messages"])
    assert est == pytest.approx(glm.cost_usd("gpt-5.5", prompt, 0, int(prompt * 0.5)) / 2)
