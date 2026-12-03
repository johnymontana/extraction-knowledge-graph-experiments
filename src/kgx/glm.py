"""OpenAI for neo4j-graphrag, cached on disk and held to a spend cap.

The series of notebooks from 18 on uses neo4j-graphrag's own ``OpenAILLM`` and
``OpenAIEmbeddings`` — tool calling, strict structured output and all — rather than an
adapter. What this module adds sits *underneath* them, at the OpenAI client:

* **A content-addressed cache.** Every ``chat.completions.create`` and ``embeddings.create``
  call is keyed on its full request (model, messages, tools, response_format, params) and the
  raw response is stored under ``output/openai_cache/``. A re-run is free and byte-identical,
  which is the rule notebooks 03–17 already follow with ``kgx.llm.ClaudeCLI``.
* **A ledger and a hard cap.** Every *live* call is appended to ``output/openai_ledger.jsonl``
  with its token counts and its cost at list price. Before any live call, the ledger total is
  compared to the cap (``KGX_OPENAI_BUDGET_USD``, default 100) and the call refuses if the cap
  has been reached. The ledger persists across kernels, so the cap is for the whole series.
* **Offline mode.** ``KGX_OPENAI_OFFLINE=1`` turns a cache miss into an error instead of a
  request — how a reviewer re-executes a notebook without a key and without spending.

Why the client and not the ``LLMInterface``: graphrag's ``ToolCallResponse`` carries no token
usage, and its tool, v1 and v2 code paths each build their own request. The client is the one
seam that every path goes through.
"""

from __future__ import annotations

import contextlib
import contextvars
import fcntl
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from kgx.env import getenv

ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT / "output" / "openai_cache"
LEDGER = ROOT / "output" / "openai_ledger.jsonl"

# ---------------------------------------------------------------------------------------------
# Models and prices
# ---------------------------------------------------------------------------------------------

#: The role → model assignments agreed for the series. Dated snapshots wherever one exists.
MODELS: dict[str, str] = {
    "extract": "gpt-5.5-2026-04-23",  # entity, memory-item and schema extraction
    "judge": "gpt-5.5-2026-04-23",  # BEAM rubric judge, DolphinBench llm-judge checks
    "match": "gpt-5.4-2026-03-05",  # extraction-vs-gold matching: not the extractor grading itself
    "small": "gpt-5.4-mini-2026-03-17",
    "nano": "gpt-5.4-nano-2026-03-17",  # cheap per-item judgments, routing
    "agent": "gpt-5.6-luna",  # the memory agent; DolphinBench's official runs used it
    "statebench": "gpt-5.4-2026-03-05",  # STATE-Bench fixes GPT-5.4 as simulator and judge
    "embed": "text-embedding-3-small",
}
EMBED_DIMS = {"text-embedding-3-small": 1536, "text-embedding-3-large": 3072}

#: USD per 1M tokens: (input, cached input, output). Standard tier, ≤272K context.
#: Source: https://developers.openai.com/api/docs/pricing, read 2026-12-03.
PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.6-sol": (5.00, 0.50, 30.00),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "text-embedding-3-small": (0.02, 0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.13, 0.0),
}
#: The Batch API is half the standard price on every text model listed.
BATCH_DISCOUNT = 0.5


def base_model(model: str) -> str:
    """``gpt-5.4-mini-2026-03-17`` → ``gpt-5.4-mini``: the longest price-table key it starts with."""
    keys = sorted((k for k in PRICES if model.startswith(k)), key=len, reverse=True)
    if not keys:
        raise KeyError(f"no price for model {model!r}; add it to kgx.glm.PRICES")
    return keys[0]


def cost_usd(model: str, prompt: int, cached: int = 0, completion: int = 0, *, batch: bool = False) -> float:
    p_in, p_cached, p_out = PRICES[base_model(model)]
    usd = ((prompt - cached) * p_in + cached * p_cached + completion * p_out) / 1e6
    return usd * (BATCH_DISCOUNT if batch else 1.0)


# ---------------------------------------------------------------------------------------------
# Ledger
# ---------------------------------------------------------------------------------------------


class BudgetExceeded(RuntimeError):
    """A live call was refused because the ledger has reached the spend cap."""


class CacheMiss(RuntimeError):
    """Offline mode, and the request is not in the cache."""


_TAG: contextvars.ContextVar[str] = contextvars.ContextVar("kgx_glm_tag", default="untagged")


@contextlib.contextmanager
def tag(name: str) -> Iterator[None]:
    """Attribute live calls made inside the block to ``name`` in the ledger (e.g. ``nb21.extract``)."""
    token = _TAG.set(name)
    try:
        yield
    finally:
        _TAG.reset(token)


@dataclass
class Entry:
    ts: float
    tag: str
    model: str
    kind: str  # "chat" | "embed" | "batch"
    prompt: int
    cached: int
    completion: int
    reasoning: int
    usd: float


def budget_usd() -> float:
    return float(getenv("KGX_OPENAI_BUDGET_USD") or 100.0)


def offline() -> bool:
    return (getenv("KGX_OPENAI_OFFLINE") or "").strip() not in ("", "0", "false", "False")


def ledger_entries(path: Path | None = None) -> list[Entry]:
    path = path or LEDGER
    if not path.exists():
        return []
    return [Entry(**json.loads(line)) for line in path.read_text().splitlines() if line.strip()]


def spent_usd(path: Path | None = None) -> float:
    return sum(e.usd for e in ledger_entries(path))


def _record(entry: Entry, path: Path | None = None) -> None:
    path = path or LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(entry.__dict__) + "\n")
        fcntl.flock(fh, fcntl.LOCK_UN)


def _check_budget(path: Path | None = None) -> None:
    spent, cap = spent_usd(path), budget_usd()
    if spent >= cap:
        raise BudgetExceeded(
            f"OpenAI spend ${spent:.2f} has reached the cap ${cap:.2f} "
            "(raise KGX_OPENAI_BUDGET_USD to continue; cached calls still work)"
        )


def spend_report(prefix: str = "", path: Path | None = None) -> "Any":
    """Live spend by tag and model, as a DataFrame. ``prefix`` filters tags (``"nb21"``)."""
    import pandas as pd

    rows = [e.__dict__ for e in ledger_entries(path) if e.tag.startswith(prefix)]
    if not rows:
        return pd.DataFrame(columns=["tag", "model", "calls", "prompt", "completion", "usd"])
    df = pd.DataFrame(rows)
    out = (
        df.groupby(["tag", "model"])
        .agg(calls=("usd", "size"), prompt=("prompt", "sum"), completion=("completion", "sum"), usd=("usd", "sum"))
        .reset_index()
        .sort_values("usd", ascending=False)
    )
    return out


# ---------------------------------------------------------------------------------------------
# The cache
# ---------------------------------------------------------------------------------------------


def _jsonable(obj: Any) -> Any:
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def request_key(kind: str, kwargs: dict[str, Any]) -> str:
    payload = json.dumps({"kind": kind, **_jsonable(kwargs)}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass
class Stats:
    hits: int = 0
    misses: int = 0
    usd: float = 0.0

    def __repr__(self) -> str:
        return f"Stats(hits={self.hits}, live={self.misses}, live_usd=${self.usd:.4f})"


#: Per-process counters, so a notebook can print what *this run* cost.
STATS = Stats()


class Store:
    def __init__(self, root: Path | None = None, ledger: Path | None = None) -> None:
        self.root = root or CACHE_DIR
        self.ledger = ledger

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        p = self.path(key)
        if p.exists():
            return json.loads(p.read_text())["response"]
        return None

    def put(self, key: str, request: dict[str, Any], response: dict[str, Any]) -> None:
        p = self.path(key)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps({"request": _jsonable(request), "response": response}, ensure_ascii=False))
        tmp.replace(p)

    def account(self, kind: str, model: str, usage: Any) -> float:
        if usage is None:
            return 0.0
        # chat/embeddings report prompt_/completion_tokens; the Responses API input_/output_tokens
        prompt = getattr(usage, "prompt_tokens", None) or getattr(usage, "input_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", None) or getattr(usage, "output_tokens", 0) or 0
        details = getattr(usage, "prompt_tokens_details", None) or getattr(usage, "input_tokens_details", None)
        cached = (getattr(details, "cached_tokens", 0) or 0) if details else 0
        rdetails = getattr(usage, "completion_tokens_details", None) or getattr(usage, "output_tokens_details", None)
        reasoning = (getattr(rdetails, "reasoning_tokens", 0) or 0) if rdetails else 0
        usd = cost_usd(model, prompt, cached, completion)
        _record(Entry(time.time(), _TAG.get(), model, kind, prompt, cached, completion, reasoning, usd), self.ledger)
        STATS.usd += usd
        return usd


def _response_types() -> dict[str, Any]:
    from openai.types import CreateEmbeddingResponse
    from openai.types.chat import ChatCompletion
    from openai.types.responses import Response

    return {"chat": ChatCompletion, "embed": CreateEmbeddingResponse, "responses": Response}


class _Endpoint:
    """Stands in for ``client.chat.completions`` or ``client.embeddings``."""

    def __init__(self, inner: Any, kind: str, store: Store, is_async: bool) -> None:
        self._inner, self._kind, self._store, self._async = inner, kind, store, is_async

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _lookup(self, kwargs: dict[str, Any]) -> tuple[str, Any]:
        key = request_key(self._kind, kwargs)
        hit = self._store.get(key)
        if hit is not None:
            STATS.hits += 1
            if "__error__" in hit:
                raise _replay_error(hit["__error__"])
            return key, _response_types()[self._kind].model_validate(hit)
        if offline():
            raise CacheMiss(f"KGX_OPENAI_OFFLINE is set and {self._kind} request {key[:12]} is not cached")
        _check_budget(self._store.ledger)
        return key, None

    def _store_live(self, key: str, kwargs: dict[str, Any], response: Any) -> Any:
        STATS.misses += 1
        self._store.account(self._kind, kwargs.get("model", "?"), getattr(response, "usage", None))
        self._store.put(key, kwargs, response.model_dump(mode="json"))
        return response

    def _store_error(self, key: str, kwargs: dict[str, Any], error: Exception) -> None:
        """A 400 is a property of the request, not of the moment: cache it so replays match.

        Rate limits, timeouts and 5xx are transient and are never cached.
        """
        STATS.misses += 1
        body = getattr(error, "body", None)
        self._store.put(key, kwargs, {"__error__": {"status": 400, "message": str(error), "body": _jsonable(body)}})

    def create(self, **kwargs: Any) -> Any:
        if self._async:
            return self._acreate(**kwargs)
        key, hit = self._lookup(kwargs)
        if hit is not None:
            return hit
        try:
            response = self._inner.create(**kwargs)
        except Exception as e:
            if _is_bad_request(e):
                self._store_error(key, kwargs, e)
            raise
        return self._store_live(key, kwargs, response)

    async def _acreate(self, **kwargs: Any) -> Any:
        key, hit = self._lookup(kwargs)
        if hit is not None:
            return hit
        try:
            response = await self._inner.create(**kwargs)
        except Exception as e:
            if _is_bad_request(e):
                self._store_error(key, kwargs, e)
            raise
        return self._store_live(key, kwargs, response)


def _is_bad_request(error: Exception) -> bool:
    try:
        import openai

        return isinstance(error, openai.BadRequestError)
    except ImportError:  # pragma: no cover
        return False


def _replay_error(data: dict[str, Any]) -> Exception:
    """Rebuild a cached 400 as the ``openai.BadRequestError`` the live call raised."""
    import httpx
    import openai

    request = httpx.Request("POST", "https://api.openai.com/v1/replayed")
    response = httpx.Response(400, request=request, json=data.get("body") or {})
    message = data.get("message", "cached bad request")
    return openai.BadRequestError(message, response=response, body=data.get("body"))


class _Namespace:
    def __init__(self, inner: Any, **attrs: Any) -> None:
        self._inner = inner
        self.__dict__.update(attrs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class CachedClient:
    """Wraps an ``openai.OpenAI`` / ``openai.AsyncOpenAI``; every other attribute passes through.

    Three endpoints are cached: ``chat.completions`` (graphrag's LLMs), ``embeddings``
    (graphrag's embedder) and ``responses`` (STATE-Bench's harness uses the Responses API).
    """

    def __init__(self, inner: Any, store: Store | None = None, *, is_async: bool = False) -> None:
        self._inner = inner
        store = store or Store()
        self.chat = _Namespace(inner.chat, completions=_Endpoint(inner.chat.completions, "chat", store, is_async))
        self.embeddings = _Endpoint(inner.embeddings, "embed", store, is_async)
        if hasattr(inner, "responses"):
            self.responses = _Endpoint(inner.responses, "responses", store, is_async)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def close(self) -> Any:
        return self._inner.close()


def wrap(obj: Any, store: Store | None = None) -> Any:
    """Swap the OpenAI clients on a graphrag ``OpenAILLM`` / ``OpenAIEmbeddings`` for cached ones."""
    store = store or Store()
    if hasattr(obj, "client") and not isinstance(obj.client, CachedClient):
        obj.client = CachedClient(obj.client, store)
    if hasattr(obj, "async_client") and not isinstance(obj.async_client, CachedClient):
        obj.async_client = CachedClient(obj.async_client, store, is_async=True)
    return obj


# ---------------------------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------------------------


def _api_key() -> str:
    key = getenv("OPENAI_API_KEY")
    if key:
        return key
    if offline():
        return "offline-cache-only"
    raise RuntimeError("OPENAI_API_KEY is not set (environment or .env); or set KGX_OPENAI_OFFLINE=1 to replay the cache")


#: Defaults per role. Reasoning is pinned explicitly: gpt-5.5 reasons by default and reasoning
#: tokens bill as output, so leaving it implicit would make cost depend on the model's mood.
ROLE_PARAMS: dict[str, dict[str, Any]] = {
    "extract": {"reasoning_effort": "low"},
    "judge": {"reasoning_effort": "low"},
    "match": {"reasoning_effort": "none"},
    "small": {"reasoning_effort": "none"},
    "nano": {"reasoning_effort": "none"},
    # Chat Completions rejects function tools combined with reasoning on gpt-5.5 / gpt-5.6-luna
    # ("use /v1/responses or set reasoning_effort to 'none'"; notebook 18), and graphrag's
    # invoke_with_tools uses Chat Completions — so the agent role runs with reasoning off.
    "agent": {"reasoning_effort": "none"},
    "statebench": {"reasoning_effort": "none"},
}


def llm(role: str = "extract", *, model: str | None = None, store: Store | None = None, **model_params: Any) -> Any:
    """A graphrag ``OpenAILLM`` for one of the series' roles, with the cache underneath.

    ``model_params`` override the role defaults (``llm("judge", reasoning_effort="medium")``).
    """
    from neo4j_graphrag.llm import OpenAILLM

    params = {**ROLE_PARAMS.get(role, {}), **model_params}
    return wrap(OpenAILLM(model_name=model or MODELS[role], model_params=params, api_key=_api_key()), store)


def embedder(model: str | None = None, *, store: Store | None = None) -> Any:
    """A graphrag ``OpenAIEmbeddings`` (``text-embedding-3-small`` by default), cached."""
    from neo4j_graphrag.embeddings import OpenAIEmbeddings

    return wrap(OpenAIEmbeddings(model=model or MODELS["embed"], api_key=_api_key()), store)


def client(*, is_async: bool = False, store: Store | None = None) -> CachedClient:
    """A raw cached OpenAI client, for the few places that talk to the API directly."""
    import openai

    inner = openai.AsyncOpenAI(api_key=_api_key()) if is_async else openai.OpenAI(api_key=_api_key())
    return CachedClient(inner, store, is_async=is_async)


def summary() -> str:
    """One line for the bottom of a notebook: what this run cost, and the series total."""
    return f"this run: {STATS!r} · series total ${spent_usd():.2f} of ${budget_usd():.0f}"
