"""kgx.glm: the cache, the ledger and the cap, against a fake OpenAI client (no network)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from kgx import glm


def _completion(content: str = "ok", prompt: int = 10, completion: int = 5, cached: int = 0) -> dict:
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-5.4-nano-2026-03-17",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "total_tokens": prompt + completion,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }


class FakeCompletions:
    def __init__(self) -> None:
        self.calls = 0

    def create(self, **kwargs):
        from openai.types.chat import ChatCompletion

        self.calls += 1
        return ChatCompletion.model_validate(_completion(content=f"live-{self.calls}"))


class AsyncFakeCompletions(FakeCompletions):
    async def create(self, **kwargs):  # type: ignore[override]
        return FakeCompletions.create(self, **kwargs)


def _fake_client(completions) -> SimpleNamespace:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions), embeddings=SimpleNamespace(create=None))


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.delenv("KGX_OPENAI_OFFLINE", raising=False)
    monkeypatch.setenv("KGX_OPENAI_BUDGET_USD", "100")
    monkeypatch.setattr(glm, "STATS", glm.Stats())
    return glm.Store(root=tmp_path / "cache", ledger=tmp_path / "ledger.jsonl")


def test_base_model_and_cost():
    assert glm.base_model("gpt-5.4-mini-2026-03-17") == "gpt-5.4-mini"
    assert glm.base_model("gpt-5.4-2026-03-05") == "gpt-5.4"
    # 1M prompt (half cached) + 1M completion on gpt-5.4: 0.5*2.5 + 0.5*0.25 + 15
    assert glm.cost_usd("gpt-5.4-2026-03-05", 1_000_000, 500_000, 1_000_000) == pytest.approx(16.375)
    assert glm.cost_usd("gpt-5.4", 1_000_000, batch=True) == pytest.approx(1.25)
    with pytest.raises(KeyError):
        glm.base_model("claude-x")


def test_request_key_is_order_independent():
    a = glm.request_key("chat", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "x": 1})
    b = glm.request_key("chat", {"x": 1, "messages": [{"content": "hi", "role": "user"}], "model": "m"})
    assert a == b
    assert a != glm.request_key("embed", {"model": "m", "messages": [{"role": "user", "content": "hi"}], "x": 1})


def test_cache_hit_is_free_and_identical(store):
    inner = FakeCompletions()
    client = glm.CachedClient(_fake_client(inner), store)
    kw = {"model": "gpt-5.4-nano-2026-03-17", "messages": [{"role": "user", "content": "hi"}]}
    first = client.chat.completions.create(**kw)
    second = client.chat.completions.create(**kw)
    assert inner.calls == 1
    assert first.choices[0].message.content == second.choices[0].message.content == "live-1"
    assert glm.STATS.hits == 1 and glm.STATS.misses == 1
    entries = glm.ledger_entries(store.ledger)
    assert len(entries) == 1 and entries[0].prompt == 10 and entries[0].completion == 5


def test_async_endpoint(store):
    inner = AsyncFakeCompletions()
    client = glm.CachedClient(_fake_client(inner), store, is_async=True)
    kw = {"model": "gpt-5.4-nano-2026-03-17", "messages": [{"role": "user", "content": "a"}]}

    async def go():
        a = await client.chat.completions.create(**kw)
        b = await client.chat.completions.create(**kw)
        return a, b

    a, b = asyncio.run(go())
    assert inner.calls == 1 and a.choices[0].message.content == b.choices[0].message.content


def test_budget_cap_refuses_live_but_not_cached(store, monkeypatch):
    inner = FakeCompletions()
    client = glm.CachedClient(_fake_client(inner), store)
    kw = {"model": "gpt-5.4-nano-2026-03-17", "messages": [{"role": "user", "content": "cached"}]}
    client.chat.completions.create(**kw)
    monkeypatch.setenv("KGX_OPENAI_BUDGET_USD", "0.0000001")
    client.chat.completions.create(**kw)  # cached: still fine
    with pytest.raises(glm.BudgetExceeded):
        client.chat.completions.create(model="gpt-5.4-nano-2026-03-17", messages=[{"role": "user", "content": "new"}])
    assert inner.calls == 1


def test_offline_mode(store, monkeypatch):
    monkeypatch.setenv("KGX_OPENAI_OFFLINE", "1")
    client = glm.CachedClient(_fake_client(FakeCompletions()), store)
    with pytest.raises(glm.CacheMiss):
        client.chat.completions.create(model="gpt-5.4-nano-2026-03-17", messages=[])


def test_tag_attribution(store):
    client = glm.CachedClient(_fake_client(FakeCompletions()), store)
    with glm.tag("nb99.test"):
        client.chat.completions.create(model="gpt-5.4-nano-2026-03-17", messages=[{"role": "user", "content": "t"}])
    assert glm.ledger_entries(store.ledger)[0].tag == "nb99.test"
    report = glm.spend_report("nb99", store.ledger)
    assert list(report["calls"]) == [1]


class BadRequestCompletions:
    def __init__(self) -> None:
        self.calls = 0

    def create(self, **kwargs):
        import httpx
        import openai

        self.calls += 1
        req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        body = {"error": {"message": "Function tools with reasoning_effort are not supported", "type": "invalid_request_error"}}
        raise openai.BadRequestError("Error code: 400 - tools+reasoning", response=httpx.Response(400, request=req, json=body), body=body)


def test_bad_request_is_cached_and_replayed_offline(store, monkeypatch):
    import openai

    inner = BadRequestCompletions()
    client = glm.CachedClient(_fake_client(inner), store)
    kw = {"model": "gpt-5.4-nano-2026-03-17", "messages": [{"role": "user", "content": "x"}]}
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(**kw)
    monkeypatch.setenv("KGX_OPENAI_OFFLINE", "1")
    with pytest.raises(openai.BadRequestError) as info:
        client.chat.completions.create(**kw)
    assert inner.calls == 1 and "tools+reasoning" in str(info.value)
    assert glm.ledger_entries(store.ledger) == []  # a 400 costs nothing
