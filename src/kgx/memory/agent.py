"""The memory agent (notebook 28): graphrag's own tool calling, a pluggable context source, and the
bookkeeping an evaluation needs (tokens, cost, latency, which turns the agent saw).

==============================  ===============================================================
piece                           what it is for
==============================  ===============================================================
:class:`MemoryAgent`            one user message in, one answer out. Optionally *prefetches*
                                context (a :data:`ContextSource` called with the message, its text
                                put in the system prompt), then loops ``invoke_with_tools`` →
                                run the tools the model chose → feed the results back, until the
                                model answers or ``max_rounds`` is reached
:class:`AgentTool`              a graphrag ``Tool`` (what the model sees) + how the agent runs it
                                and renders its result (text, and the ``Message`` ids it covers)
:func:`recall_tool`             a scoped graphrag retriever as a tool, via ``convert_to_tool``
:class:`JsonSchemaTool`         a ``Tool`` whose parameters are a JSON schema verbatim (benchmark
                                app tools come with one; graphrag's parameter classes need a
                                ``description`` on every property and cannot hold ``anyOf``)
:class:`Aliases`                deterministic stand-ins for volatile values in tool results
                                (millisecond ids, UUIDs, wall-clock timestamps), mapped back in
                                the model's arguments, so a re-run replays from the cache
:func:`retriever_source`,       context sources: a retriever's top k, a fixed text (the whole
:func:`static_source`           conversation), anything returning :class:`Recall`
:class:`Conversation`           short-term memory: the turns of one conversation, in process
:func:`turns_episode`,          the write path: a conversation's turns as a namespaced episode,
:func:`write_turns`             through ``extract.ingest``
:class:`LatencyLog`             live LLM latency per request, kept on disk, so a cache replay
                                reports the latency the live call had
:func:`paired_bootstrap`        mean difference of paired scores with a percentile interval
==============================  ===============================================================

Why the loop looks the way it does. graphrag 1.24's ``invoke_with_tools(input: str, tools,
message_history, system_instruction)`` is a *tool selector*: ``ToolCall`` carries no call id, and
``message_history`` accepts only ``system``/``user``/``assistant`` messages with string content
(``MessageList`` validation). There is no way to hand a tool result back as an OpenAI ``tool``
message. So after each round the agent appends its tool calls to the history as an assistant
message and sends the results as the next ``input`` (a ``user`` message that says it carries tool
output, not the user's words). The recorded :attr:`AgentRun.transcript` keeps the logical form
(assistant ``tool_calls`` with synthesized ids, ``tool`` messages), which is what DolphinBench's
submission format wants.

Short-term memory is the in-process turn list (:class:`Conversation`), not graphrag's
``Neo4jMessageHistory``: its ``Session``/``Message`` labels collide with the series' episodic graph
(notebook 18).
"""

from __future__ import annotations

import asyncio
import contextvars
import inspect
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Iterable, Mapping, Optional, Sequence, Union

from neo4j_graphrag.tool import Tool

from kgx import glm

# =============================================================================================
# Context sources
# =============================================================================================


@dataclass
class Recall:
    """What a context source returned: the text that goes into the prompt, and what it stands for."""

    text: str
    covers: list[str] = field(default_factory=list)  # Message ids the text stands for
    items: int = 0
    tokens: int = 0
    ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


#: ``query → Recall``. Anything with this shape can be the agent's prefetch (or a tool, via
#: :func:`source_tool`): a retriever, notebook 27's assembler, the whole conversation.
ContextSource = Callable[[str], Recall]


def _tokens(text: str) -> int:
    from kgx.bench import tokens

    return tokens(text)


def item_covers(item: Any) -> list[str]:
    meta = getattr(item, "metadata", None) or (item if isinstance(item, Mapping) else {})
    return [str(c) for c in (meta.get("covers") or [])]


def render_items(items: Sequence[Any], *, empty: str = "(nothing found)") -> tuple[str, list[str]]:
    """graphrag ``RetrieverResultItem``s → one text block (an item per paragraph) and their covers."""
    texts, covers = [], []
    for it in items:
        texts.append(str(getattr(it, "content", it)))
        covers += item_covers(it)
    return ("\n".join(texts) if texts else empty), list(dict.fromkeys(covers))


def retriever_source(retriever: Any, *, top_k: int = 10, **search_kwargs: Any) -> ContextSource:
    """A graphrag retriever (scoped: a :class:`kgx.memory.retrieval.ScopedRetriever`) as a source."""

    def source(query: str) -> Recall:
        t0 = time.perf_counter()
        kw = {"query_text": query, **search_kwargs}
        if "top_k" in inspect.signature(retriever.get_search_results).parameters:
            kw["top_k"] = top_k
        result = retriever.search(**kw)
        text, covers = render_items(result.items)
        return Recall(text, covers, len(result.items), _tokens(text), (time.perf_counter() - t0) * 1000)

    return source


def static_source(text: str, covers: Iterable[str] = ()) -> ContextSource:
    """The same text for every query (the whole conversation in the prompt)."""
    covers = list(covers)
    n = _tokens(text)

    def source(query: str) -> Recall:
        return Recall(text, covers, 1, n, 0.0)

    return source


# =============================================================================================
# Tools
# =============================================================================================


class JsonSchemaTool(Tool):
    """A graphrag ``Tool`` whose parameter schema is passed to the model exactly as given.

    graphrag's ``ObjectParameter`` requires a ``description`` on every property and has no
    ``anyOf``/``default``; an MCP server's ``inputSchema`` (FastMCP writes ``title``, ``anyOf`` for
    optionals, ``default``) does not fit it without rewriting. ``get_parameters`` is what
    ``OpenAILLM._convert_tool_to_openai_format`` reads, so overriding it is enough.
    """

    def __init__(self, name: str, description: str, schema: Mapping[str, Any],
                 execute_func: Optional[Callable[..., Any]] = None) -> None:
        super().__init__(name=name, description=description, execute_func=execute_func or (lambda **kw: None),
                         parameters=None)
        self._schema = dict(schema or {"type": "object", "properties": {}})

    def get_parameters(self, exclude: Optional[list[str]] = None) -> dict[str, Any]:
        schema = dict(self._schema)
        if exclude:
            schema["properties"] = {k: v for k, v in schema.get("properties", {}).items() if k not in exclude}
        return schema


Runner = Callable[[dict[str, Any]], Union[Any, Awaitable[Any]]]


def fill_defaults(schema: Mapping[str, Any]) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``arguments → arguments`` with every top-level property that has a ``default`` in the JSON schema and was
    left out filled in: what an MCP server (FastMCP) executes and logs when the model omits an optional argument."""
    defaults = {k: v["default"] for k, v in (schema.get("properties") or {}).items() if isinstance(v, Mapping) and "default" in v}

    def prepare(arguments: dict[str, Any]) -> dict[str, Any]:
        return {**defaults, **arguments}

    return prepare
Renderer = Callable[[Any], tuple[str, list[str]]]


def default_render(result: Any) -> tuple[str, list[str]]:
    """A graphrag ``RetrieverResult`` → its items' text; anything else → JSON or str."""
    if hasattr(result, "items") and isinstance(getattr(result, "items"), list):
        return render_items(result.items)
    if isinstance(result, Recall):
        return result.text, list(result.covers)
    if isinstance(result, str):
        return result, []
    try:
        return json.dumps(result, ensure_ascii=False, default=str), []
    except TypeError:
        return str(result), []


@dataclass
class AgentTool:
    """What the model sees (``tool``) and what the agent does with a call (``run``, ``render``).

    ``run(arguments)`` may be sync or async; by default it is ``tool.execute(**arguments)`` (run in a
    worker thread). ``render(result)`` returns the text the model gets back and the ``Message`` ids
    that text stands for. ``kind`` labels the tool for reporting (``memory`` or ``app``).
    """

    tool: Tool
    run: Optional[Runner] = None
    render: Renderer = default_render
    kind: str = "app"
    max_chars: int = 12000
    #: arguments as the model sent them → arguments as the tool will execute them (and as the transcript records
    #: them), e.g. :func:`fill_defaults`. The model's own history keeps what it sent.
    prepare: Optional[Callable[[dict[str, Any]], dict[str, Any]]] = None

    @property
    def name(self) -> str:
        return self.tool.get_name()

    async def call(self, arguments: dict[str, Any]) -> Any:
        if self.run is None:
            return await asyncio.to_thread(self.tool.execute, **arguments)
        out = self.run(arguments)
        if inspect.isawaitable(out):
            out = await out
        return out


RECALL_DESCRIPTION = ("Search your long-term memory of past conversations with this user. Returns dated memories "
                      "(facts, preferences, decisions, goals, commitments, instructions) most similar to the query. "
                      "Call it with a short, specific query; call again with another query if the first result does "
                      "not cover the question.")


def recall_tool(retriever: Any, *, name: str = "recall_memory", description: str = RECALL_DESCRIPTION,
                default_k: int = 10, max_k: int = 20) -> AgentTool:
    """A scoped retriever as a tool, made with graphrag's own ``Retriever.convert_to_tool``.

    The retriever should be a :class:`kgx.memory.retrieval.ScopedRetriever` (the user bound in code,
    only ``query_text``/``top_k`` exposed). ``top_k`` is the model's to choose, clamped to
    ``[1, max_k]`` (``default_k`` if it leaves it out); a retriever without ``top_k`` (notebook 27's
    ``ContextRetriever``) takes the query alone.
    """
    descriptions = {"query_text": "What to look up in memory: a short, specific query.",
                    "top_k": f"How many memories to return (default {default_k}, at most {max_k})."}
    tool = retriever.convert_to_tool(name=name, description=description, parameter_descriptions=descriptions)
    takes_k = "top_k" in inspect.signature(retriever.get_search_results).parameters

    def run(arguments: dict[str, Any]) -> Any:
        kw: dict[str, Any] = {"query_text": str(arguments.get("query_text") or arguments.get("query") or "")}
        if takes_k:
            try:
                k = int(arguments.get("top_k") or default_k)
            except (TypeError, ValueError):
                k = default_k
            kw["top_k"] = max(1, min(max_k, k))
        return retriever.search(**kw)

    async def arun(arguments: dict[str, Any]) -> Any:
        return await asyncio.to_thread(contextvars.copy_context().run, run, arguments)

    return AgentTool(tool, arun, default_render, kind="memory")


class CachedRetriever:
    """A graphrag retriever's results kept on disk, keyed by ``(name, query_text)``: the first search runs the inner
    retriever and stores its records (as JSON), every later search with the same query returns them.

    The key also holds ``version``: pass something that changes whenever the code behind the retriever changes
    (notebook 28 passes the sha256 of the modules and the budget), or a stale entry would be served for new code.
    Kept beside the ``kgx.glm`` cache, a re-run replays the contexts the answers were generated from even if the
    database underneath has changed (a partition rebuilt with new element ids). ``hits``/``misses`` count lookups. Exposes the inner retriever's
    ``get_search_results`` signature, so ``convert_to_tool`` and :func:`recall_tool` see the same parameters.
    """

    def __init__(self, inner: Any, path: Union[str, Path], name: str, *, version: str = "") -> None:
        import threading

        self.inner, self.path, self.name, self.version = inner, Path(path), name, version
        self._lock = threading.Lock()
        self.data: dict[str, Any] = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.hits = self.misses = 0

    def __getattr__(self, attr: str) -> Any:
        return getattr(self.inner, attr)

    @property
    def get_search_results(self) -> Callable[..., Any]:
        return self.inner.get_search_results

    def convert_to_tool(self, name: str, description: str, parameter_descriptions: Optional[dict[str, str]] = None) -> Any:
        tool = self.inner.convert_to_tool(name=name, description=description, parameter_descriptions=parameter_descriptions)
        tool._execute_func = lambda **kw: self.search(**kw)
        return tool

    def search(self, query_text: str, **kwargs: Any) -> Any:
        from neo4j_graphrag.types import RetrieverResult, RetrieverResultItem

        key = json.dumps([self.name, self.version, query_text, sorted(kwargs.items())], ensure_ascii=False, default=str)
        with self._lock:
            hit = self.data.get(key)
        if hit is not None:
            self.hits += 1
            return RetrieverResult(items=[RetrieverResultItem(**it) for it in hit["items"]], metadata=hit.get("metadata"))
        self.misses += 1
        result = self.inner.search(query_text=query_text, **kwargs)
        stored = {"items": [{"content": it.content, "metadata": it.metadata} for it in result.items],
                  "metadata": getattr(result, "metadata", None)}
        stored = json.loads(json.dumps(stored, default=str))
        with self._lock:
            self.data[key] = stored
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(f".{id(self)}.tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False))
            tmp.replace(self.path)
        return RetrieverResult(items=[RetrieverResultItem(**it) for it in stored["items"]], metadata=stored.get("metadata"))


def source_tool(source: ContextSource, *, name: str = "recall_memory", description: str = RECALL_DESCRIPTION) -> AgentTool:
    """Any :data:`ContextSource` as a one-parameter (``query``) tool."""
    schema = {"type": "object", "properties": {"query": {"type": "string", "description": "What to look up in memory."}},
              "required": ["query"], "additionalProperties": False}
    tool = JsonSchemaTool(name, description, schema)

    async def run(arguments: dict[str, Any]) -> Recall:
        return await asyncio.to_thread(contextvars.copy_context().run, source, str(arguments.get("query") or ""))

    return AgentTool(tool, run, default_render, kind="memory")


# ---------------------------------------------------------------------------------------------
# Volatile values in tool results
# ---------------------------------------------------------------------------------------------

#: Values a mock app server generates from the clock or randomly: 13-digit millisecond epochs
#: (``evt_1764800000123``), UUID hex, ``datetime.utcnow().isoformat() + "Z"``.
VOLATILE = (
    re.compile(r"(?<![0-9])1[6-9][0-9]{11}(?![0-9])"),
    re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])"),
    re.compile(r"\b20[0-9]{2}-[01][0-9]-[0-3][0-9]T[0-2][0-9]:[0-5][0-9]:[0-5][0-9]\.[0-9]{6}Z?"),
)


class Aliases:
    """Two-way, deterministic aliases for volatile values, per conversation.

    A tool result such as ``{"id": "evt_1764800000123"}`` differs on every run, so the next request
    to the model differs too and a cached re-run misses. :meth:`mask` replaces each distinct volatile
    value with a stand-in of the same shape numbered in order of appearance (``1700000000001``,
    ``0000…0001``, ``2000-01-01T00:00:00.000001Z``); :meth:`unmask` puts the real value back into
    the model's arguments before the tool runs. The model never sees a real volatile value, and the
    tool never sees an alias.

    Unmasking is a substring replacement: an argument that happened to contain an alias's digits as part of some
    other value would be rewritten too. The aliases are 13-digit numbers starting ``17000000000``, 32 hex digits that
    are mostly zeros, and a timestamp in the year 2000, which makes that unlikely but not impossible.
    """

    def __init__(self) -> None:
        self.real_to_alias: dict[str, str] = {}
        self.alias_to_real: dict[str, str] = {}

    def _alias(self, kind: int, value: str) -> str:
        if value in self.real_to_alias:
            return self.real_to_alias[value]
        n = len(self.real_to_alias) + 1
        alias = (f"{1700000000000 + n}", f"{n:032x}", f"2000-01-01T00:00:00.{n:06d}Z")[kind]
        self.real_to_alias[value], self.alias_to_real[alias] = alias, value
        return alias

    def mask(self, text: str) -> str:
        for kind, pattern in enumerate(VOLATILE):
            text = pattern.sub(lambda m: self._alias(kind, m.group(0)), text)
        return text

    def unmask(self, value: Any) -> Any:
        if isinstance(value, str):
            for alias, real in self.alias_to_real.items():
                if alias in value:
                    value = value.replace(alias, real)
            return value
        if isinstance(value, dict):
            return {k: self.unmask(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.unmask(v) for v in value]
        return value


# =============================================================================================
# Usage and latency, per call
# =============================================================================================


class LatencyLog:
    """Live latency of each LLM request, keyed by its cache key, kept on disk.

    A cache replay returns in microseconds; the number worth reporting is what the live call took.
    ``record`` stores a live measurement; ``get`` returns the stored live value for a cached request
    (``None`` if this log never saw it live).
    """

    def __init__(self, path: Union[str, Path, None] = None) -> None:
        self.path = Path(path) if path else None
        self.data: dict[str, float] = {}
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text())
        self._dirty = 0

    def record(self, key: str, ms: float) -> None:
        self.data[key] = round(ms, 1)
        self._dirty += 1
        if self._dirty >= 20:
            self.save()

    def get(self, key: str) -> Optional[float]:
        return self.data.get(key)

    def save(self) -> None:
        if self.path and self._dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data))
            tmp.replace(self.path)
            self._dirty = 0


_CALLS: contextvars.ContextVar[Optional[list[dict[str, Any]]]] = contextvars.ContextVar("kgx_agent_calls", default=None)


def usage_dict(usage: Any) -> dict[str, Any]:
    if usage is None:
        return {}
    data = usage.model_dump(exclude_none=True) if hasattr(usage, "model_dump") else dict(usage)
    return data


class _UsageSpy:
    """Stands in for ``client.chat.completions`` on a cached client: records each call's usage and
    latency into the running agent's call list (a context variable, so concurrent runs stay apart)."""

    def __init__(self, inner: Any, latency: Optional[LatencyLog]) -> None:
        self._inner, self._latency = inner, latency
        self._store = getattr(inner, "_store", None) or glm.Store()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def create(self, **kwargs: Any) -> Any:
        key = glm.request_key("chat", kwargs)
        cached = self._store.get(key) is not None
        t0 = time.perf_counter()
        response = self._inner.create(**kwargs)
        ms = (time.perf_counter() - t0) * 1000
        if not cached and self._latency is not None:
            self._latency.record(key, ms)
        live_ms = ms if not cached else (self._latency.get(key) if self._latency is not None else None)
        calls = _CALLS.get()
        if calls is not None:
            calls.append({"model": kwargs.get("model"), "key": key, "cached": cached, "ms": live_ms,
                          "usage": usage_dict(getattr(response, "usage", None))})
        return response


def spy_on(llm: Any, latency: Optional[LatencyLog] = None) -> Any:
    """Install the usage spy on a graphrag ``OpenAILLM``'s sync client (idempotent)."""
    ns = llm.client.chat
    if not isinstance(ns.completions, _UsageSpy):
        ns.completions = _UsageSpy(ns.completions, latency)
    return llm


def call_cost(call: Mapping[str, Any]) -> float:
    u = call.get("usage") or {}
    cached = ((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return glm.cost_usd(call.get("model") or "gpt-5.6-luna", u.get("prompt_tokens", 0) or 0, cached,
                        u.get("completion_tokens", 0) or 0)


# =============================================================================================
# The agent
# =============================================================================================

SYSTEM_PROMPT = """You are a personal assistant with long-term memory of your past conversations with this user.
Use what you remember about the user to answer and to act. Prefer current information over information a later conversation replaced, give dates when the question is about time or order, and follow the standing instructions and preferences you remember.
If your memory does not contain the answer, say you don't know instead of guessing. Be concise."""

TOOL_RESULTS_HEADER = "[Tool results. These were returned by the tools you called; they are not the user's words.]"
FINAL_NUDGE = "You have used all your tool calls. Answer now from what you have."


@dataclass
class ToolUse:
    name: str
    arguments: dict[str, Any]
    text: str
    covers: list[str] = field(default_factory=list)
    kind: str = "app"
    ms: float = 0.0
    error: str = ""


@dataclass
class AgentRun:
    """One user message through the agent: the answer and everything needed to score and cost it."""

    answer: str
    transcript: list[dict[str, Any]]
    tool_uses: list[ToolUse] = field(default_factory=list)
    calls: list[dict[str, Any]] = field(default_factory=list)  # one per LLM request: usage, ms, cached
    prefetch: Optional[Recall] = None
    rounds: int = 0
    stopped: str = "answer"  # answer | max_rounds | error
    error: str = ""
    tool_ms: float = 0.0

    @property
    def covers(self) -> set[str]:
        """Every ``Message`` id the agent's context stood for: prefetch and memory-tool results."""
        out = set(self.prefetch.covers) if self.prefetch else set()
        for u in self.tool_uses:
            out.update(u.covers)
        return out

    @property
    def prompt_tokens(self) -> int:
        return sum((c["usage"] or {}).get("prompt_tokens", 0) for c in self.calls)

    @property
    def cached_tokens(self) -> int:
        return sum(((c["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0 for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        return sum((c["usage"] or {}).get("completion_tokens", 0) for c in self.calls)

    @property
    def usd(self) -> float:
        """List-price cost of the LLM calls (as if every call were live; cached input at its price)."""
        return sum(call_cost(c) for c in self.calls)

    @property
    def llm_ms(self) -> Optional[float]:
        """Summed live latency of the LLM calls (``None`` if any call's live latency is unknown)."""
        ms = [c["ms"] for c in self.calls]
        return None if any(m is None for m in ms) else float(sum(ms))

    @property
    def memory_calls(self) -> int:
        return sum(u.kind == "memory" for u in self.tool_uses)

    def summary(self) -> dict[str, Any]:
        return {"answer": self.answer, "rounds": self.rounds, "llm_calls": len(self.calls),
                "tool_calls": len(self.tool_uses), "memory_calls": self.memory_calls,
                "prompt_tokens": self.prompt_tokens, "cached_tokens": self.cached_tokens,
                "completion_tokens": self.completion_tokens, "usd": self.usd, "llm_ms": self.llm_ms,
                "tool_ms": self.tool_ms, "context_tokens": self.prefetch.tokens if self.prefetch else 0,
                "stopped": self.stopped, "error": self.error}


class MemoryAgent:
    """A memory agent on graphrag's ``OpenAILLM``.

    ``prefetch`` (a :data:`ContextSource`) is called with the user's message before the first model
    call and its text goes into the system prompt under ``context_title``. ``tools`` are offered on
    every round; with no tools the agent makes one plain ``invoke`` call. The loop stops when the
    model answers without a tool call, or after ``max_rounds`` tool rounds (then one last call
    without tools, with :data:`FINAL_NUDGE`). Tool calls in one round run in the order the model
    gave them. Everything is deterministic given the cache: no sampling parameters are sent beyond
    graphrag's own ``temperature=0.0`` on the tool path.
    """

    def __init__(self, llm: Any, *, tools: Sequence[AgentTool] = (), prefetch: Optional[ContextSource] = None,
                 system_prompt: str = SYSTEM_PROMPT, context_title: str = "What you remember about this user",
                 max_rounds: int = 4, latency: Optional[LatencyLog] = None, aliases: bool = True) -> None:
        self.llm = spy_on(llm, latency)
        self.tools = list(tools)
        self.prefetch = prefetch
        self.system_prompt = system_prompt
        self.context_title = context_title
        self.max_rounds = max_rounds
        self.use_aliases = aliases
        by_name = [t.name for t in self.tools]
        if len(by_name) != len(set(by_name)):
            raise ValueError(f"duplicate tool names: {by_name}")

    @property
    def model(self) -> str:
        return str(getattr(self.llm, "model_name", "?"))

    def settings(self) -> dict[str, Any]:
        """The model settings as DolphinBench records them."""
        params = dict(getattr(self.llm, "model_params", {}) or {})
        out: dict[str, Any] = {"model": self.model, "system_prompt": self.system_prompt,
                               "tools": [{"name": t.name, "description": t.tool.get_description(),
                                          "parameters": t.tool.get_parameters()} for t in self.tools]}
        if "reasoning_effort" in params:
            out["reasoning_effort"] = str(params["reasoning_effort"])
        if self.tools:
            out["temperature"] = float(params.get("temperature", 0.0))
        return out

    def system_instruction(self, recall: Optional[Recall]) -> str:
        if recall is None:
            return self.system_prompt
        return f"{self.system_prompt}\n\n## {self.context_title}\n{recall.text}"

    async def _llm(self, input: str, history: list[dict[str, str]], system: str, tools: bool) -> tuple[str, list[Any]]:
        ctx = contextvars.copy_context()
        if tools:
            resp = await asyncio.to_thread(ctx.run, self.llm.invoke_with_tools, input, [t.tool for t in self.tools],
                                           list(history), system)
            calls = [c for c in resp.tool_calls if c.name]  # async returns ToolCall(name="") for none (nb 18)
            return resp.content or "", calls
        resp = await asyncio.to_thread(ctx.run, self.llm.invoke, input, list(history), system)
        return resp.content or "", []

    async def arun(self, message: str, *, history: Optional[Sequence[Mapping[str, str]]] = None) -> AgentRun:
        """Answer ``message``. ``history`` holds earlier turns of this conversation (short-term memory)."""
        calls: list[dict[str, Any]] = []
        token = _CALLS.set(calls)
        try:
            return await self._arun(message, list(history or []), calls)
        finally:
            _CALLS.reset(token)

    async def _arun(self, message: str, history: list[Mapping[str, str]], calls: list[dict[str, Any]]) -> AgentRun:
        recall = None
        if self.prefetch is not None:
            recall = await asyncio.to_thread(contextvars.copy_context().run, self.prefetch, message)
        system = self.system_instruction(recall)
        tools = {t.name: t for t in self.tools}
        aliases = Aliases() if self.use_aliases else None
        transcript: list[dict[str, Any]] = [{"role": "system", "content": system}, *[dict(h) for h in history],
                                            {"role": "user", "content": message}]
        run = AgentRun(answer="", transcript=transcript, calls=calls, prefetch=recall)
        hist: list[dict[str, str]] = [dict(h) for h in history]  # what graphrag sees
        current = message
        n_ids = 0
        for round_no in range(self.max_rounds + 1):
            last = round_no == self.max_rounds
            n_before = len(calls)
            try:
                content, tool_calls = await self._llm(current + (f"\n\n{FINAL_NUDGE}" if last and self.tools else ""),
                                                      hist, system, tools=bool(self.tools) and not last)
            except Exception as e:  # noqa: BLE001 — recorded; the run ends without an answer
                run.stopped, run.error = "error", f"{type(e).__name__}: {e}"[:500]
                break
            usage = calls[-1]["usage"] if len(calls) > n_before else {}
            ms = calls[-1]["ms"] if len(calls) > n_before else None
            run.rounds = round_no + 1
            if not tool_calls:
                run.answer = content
                msg: dict[str, Any] = {"role": "assistant", "content": content, "usage": usage}
                if ms is not None:
                    msg["duration_ms"] = ms
                transcript.append(msg)
                run.stopped = "answer" if not last or not self.tools else "max_rounds"
                break
            ids = []
            for c in tool_calls:
                n_ids += 1
                ids.append(f"call_{n_ids}")
            real_args = [aliases.unmask(dict(c.arguments)) if aliases else dict(c.arguments) for c in tool_calls]
            real_args = [tools[c.name].prepare(a) if c.name in tools and tools[c.name].prepare else a
                         for c, a in zip(tool_calls, real_args)]
            msg = {"role": "assistant", "content": content,
                   "tool_calls": [{"id": i, "name": c.name, "arguments": a} for i, c, a in zip(ids, tool_calls, real_args)],
                   "usage": usage}
            if ms is not None:
                msg["duration_ms"] = ms
            transcript.append(msg)
            results = []
            for call_id, c, args in zip(ids, tool_calls, real_args):
                t = tools.get(c.name)
                t0 = time.perf_counter()
                err = ""
                if t is None:
                    text, covers, kind = json.dumps({"error": f"unknown tool {c.name!r}"}), [], "unknown"
                else:
                    kind = t.kind
                    try:
                        text, covers = t.render(await t.call(args))
                    except Exception as e:  # noqa: BLE001 — the model sees the error, as it would from an app
                        err = f"{type(e).__name__}: {e}"[:300]
                        text, covers = json.dumps({"error": err}), []
                    if len(text) > t.max_chars:
                        text = text[: t.max_chars] + " […truncated]"
                ms_tool = (time.perf_counter() - t0) * 1000
                run.tool_ms += ms_tool
                shown = aliases.mask(text) if aliases else text
                run.tool_uses.append(ToolUse(c.name, args, text, covers, kind, ms_tool, err))
                transcript.append({"role": "tool", "tool_call_id": call_id, "content": text})
                results.append(f"[{c.name}] {shown}")
            hist.append({"role": "user", "content": current})
            listed = "\n".join(f"- {c.name}({json.dumps(c.arguments, ensure_ascii=False, sort_keys=True)})" for c in tool_calls)
            hist.append({"role": "assistant", "content": (content + "\n" if content else "") + "Calling tools:\n" + listed})
            current = TOOL_RESULTS_HEADER + "\n" + "\n\n".join(results)
        return run

    def run(self, message: str, *, history: Optional[Sequence[Mapping[str, str]]] = None) -> AgentRun:
        from kgx.memory.build import _run

        return _run(self.arun(message, history=history))


# =============================================================================================
# Short-term memory and the write path
# =============================================================================================


class Conversation:
    """One conversation's turns, kept in process: what the agent sees as ``history``.

    ``window`` caps how many earlier messages go back to the model (oldest dropped first). Each
    turn is stamped with ``now`` (a callable, so tests and benchmarks can fix the clock).
    """

    def __init__(self, agent: MemoryAgent, *, window: int = 20, now: Optional[Callable[[], Any]] = None) -> None:
        from datetime import datetime

        self.agent, self.window = agent, window
        self.now = now or datetime.now
        self.turns: list[dict[str, Any]] = []  # {role, content, ts}
        self.runs: list[AgentRun] = []

    def history(self) -> list[dict[str, str]]:
        return [{"role": t["role"], "content": t["content"]} for t in self.turns[-self.window:]] if self.window else []

    async def asend(self, text: str) -> AgentRun:
        run = await self.agent.arun(text, history=self.history())
        ts = self.now()
        self.turns += [{"role": "user", "content": text, "ts": ts}, {"role": "assistant", "content": run.answer, "ts": ts}]
        self.runs.append(run)
        return run

    def send(self, text: str) -> AgentRun:
        from kgx.memory.build import _run

        return _run(self.asend(text))


def turns_episode(turns: Sequence[Mapping[str, Any]], *, session_id: str, source: str, user_id: str,
                  title: str = "", first: int = 0) -> Any:
    """Conversation turns as an :class:`kgx.memory.conversation.Episode` (ids ``<session_id>:t<n>``)."""
    from kgx.memory.conversation import Episode, Utterance

    utts = [Utterance(id=f"{session_id}:t{first + i}", role=str(t["role"]), text=str(t["content"]), ts=t.get("ts"))
            for i, t in enumerate(turns)]
    return Episode(session_id, source, user_id, utts, title)


async def write_turns(drv: Any, episode: Any, extractor: Any, embedder: Any = None) -> Any:
    """The write path after a conversation: ``extract.ingest`` (atomic write, scoped cleanup)."""
    from kgx.memory.extract import batch_embedder, ingest

    return await ingest(drv, episode, extractor, embedder if embedder is not None else batch_embedder())


# =============================================================================================
# Statistics
# =============================================================================================


def paired_bootstrap(a: Sequence[float], b: Sequence[float], *, n: int = 10000, seed: int = 28,
                     alpha: float = 0.05, groups: Optional[Sequence[Any]] = None) -> dict[str, float]:
    """Mean of ``a - b`` over paired items, with a percentile bootstrap interval, and the counts of
    items where ``a`` is better / worse / the same.

    ``groups`` (one label per item, e.g. the conversation) makes the bootstrap *stratified*: each resample draws
    within every group as many items as it has, so every resample keeps the groups' sizes. That removes the
    variance of how many probes each conversation contributes. It does not add the variance between
    conversations: with 2–4 conversations, nothing can estimate that."""
    import numpy as np

    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.size == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "better": 0, "worse": 0, "same": 0, "n": 0}
    rng = np.random.default_rng(seed)
    if groups is None:
        means = d[rng.integers(0, d.size, (n, d.size))].mean(1)
    else:
        g = np.asarray(list(groups))
        total = np.zeros(n)
        for label in sorted(set(g.tolist()), key=str):
            idx = np.flatnonzero(g == label)
            total += d[idx][rng.integers(0, idx.size, (n, idx.size))].sum(1)
        means = total / d.size
    return {"diff": float(d.mean()), "lo": float(np.percentile(means, 100 * alpha / 2)),
            "hi": float(np.percentile(means, 100 * (1 - alpha / 2))), "better": int((d > 0).sum()),
            "worse": int((d < 0).sum()), "same": int((d == 0).sum()), "n": int(d.size)}


def bootstrap_mean(values: Sequence[float], *, n: int = 10000, seed: int = 28, alpha: float = 0.05) -> tuple[float, float, float]:
    import numpy as np

    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, (n, v.size))].mean(1)
    return float(v.mean()), float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))
