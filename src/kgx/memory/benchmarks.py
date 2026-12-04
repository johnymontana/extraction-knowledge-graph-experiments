"""Benchmark adapters for notebook 28: the memory agent on BEAM, DolphinBench and STATE-Bench.

==============================  ===============================================================
piece                           what it is for
==============================  ===============================================================
BEAM                            :func:`beam_transcript` (the whole conversation, dated, oldest
                                turns dropped first past a token cap), :func:`turn_pairs` and
                                :class:`PairIndex` (the BEAM paper's RAG baseline: top-5
                                user/assistant turn pairs by embedding similarity),
                                :func:`beam_probe_rows`
DolphinBench                    the pinned harness's own ``Runner`` (app config, the mock MCP app
                                server, the server's call log) and graders, with
                                :class:`DolphinAdapter` (our agent behind the harness's adapter
                                contract) and :func:`patch_dolphin_judge` (the ``llm_judge``
                                transport swapped for ``kgx.glm``'s cached client)
STATE-Bench                     :func:`patch_state_bench_clients` (the harness's OpenAI clients
                                swapped for ``kgx.glm``'s cached one, with a per-run marker so
                                repeated runs are not cache replays of each other),
                                learnings extraction into ``Memory`` nodes, :class:`LearningStore`
                                (``retrieve_learnings``), :func:`run_state_task`, metrics through
                                the harness's own ``compute_metrics`` functions
==============================  ===============================================================

The two external harnesses are imported from ``output/bench/`` (pinned commits, see
:mod:`kgx.bench`) by putting their roots on ``sys.path``; nothing in them is edited.
"""

from __future__ import annotations

import asyncio
import contextvars
import copy
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from kgx import bench, glm
from kgx.memory.agent import Recall, _tokens

# =============================================================================================
# BEAM
# =============================================================================================


def beam_transcript(conv: bench.BeamConversation, *, max_tokens: Optional[int] = None, ns: Optional[str] = None
                    ) -> tuple[str, list[str], int]:
    """The whole conversation as text, a header per session with its date.

    Past ``max_tokens`` (o200k), whole turns are dropped oldest first and a line says how many.
    Returns ``(text, covers, dropped_turns)``; ``covers`` are the kept turns' ``Message`` ids.
    """
    from kgx.memory.evaluate import beam_message_id

    blocks: list[tuple[int, str, str]] = []  # (session, header-or-'', line)
    for s_idx, session in enumerate(conv.sessions):
        date = session[0].ts.date().isoformat() if session and session[0].ts else "undated"
        for i, t in enumerate(session):
            head = f"### Session {s_idx + 1} ({date})" if i == 0 else ""
            blocks.append((t.id, head, f"{t.speaker}: {t.content}"))

    def render(rows: Sequence[tuple[int, str, str]], dropped: int) -> str:
        lines = [f"[{dropped} earliest turns omitted to fit the context window]"] if dropped else []
        for _, head, line in rows:
            if head:
                lines.append(head)
            lines.append(line)
        return "\n".join(lines)

    dropped = 0
    text = render(blocks, 0)
    if max_tokens is not None and _tokens(text) > max_tokens:
        sizes = [_tokens(b[1] + "\n" + b[2]) for b in blocks]
        total = sum(sizes)
        while dropped < len(blocks) and total > max_tokens:
            total -= sizes[dropped]
            dropped += 1
        rows = blocks[dropped:]
        # keep the session header of the first kept turn
        first_session_header = next((b[1] for b in reversed(blocks[:dropped + 1]) if b[1]), "")
        if rows and not rows[0][1] and first_session_header:
            rows = [(rows[0][0], first_session_header + " (continued)", rows[0][2])] + rows[1:]
        text = render(rows, dropped)
    kept = blocks[dropped:]
    return text, [beam_message_id(conv.id, b[0], ns=ns) for b in kept], dropped


def turn_pairs(conv: bench.BeamConversation, *, ns: Optional[str] = None) -> list[dict[str, Any]]:
    """User turn + the assistant turn after it, as one retrievable unit (text, date, covers)."""
    from kgx.memory.evaluate import beam_message_id

    out = []
    for session in conv.sessions:
        for i, t in enumerate(session):
            if t.role != "user":
                continue
            reply = session[i + 1] if i + 1 < len(session) and session[i + 1].role == "assistant" else None
            date = t.ts.date().isoformat() if t.ts else ""
            text = f"[{date}] User: {t.content}" + (f"\nAssistant: {reply.content}" if reply else "")
            covers = [beam_message_id(conv.id, t.id, ns=ns)] + ([beam_message_id(conv.id, reply.id, ns=ns)] if reply else [])
            out.append({"text": text, "covers": covers, "turn": t.id})
    return out


class PairIndex:
    """The BEAM paper's RAG baseline: user/assistant turn pairs, embedded, searched by cosine.

    In memory (numpy), outside Neo4j: it is the baseline the graph is compared against.
    ``embed_text`` caps each pair at ``max_chars`` for the embedding call only; the retrieved text is
    the whole pair.
    """

    def __init__(self, pairs: Sequence[Mapping[str, Any]], embedder: Any, *, max_chars: int = 24000) -> None:
        import numpy as np

        self.pairs = list(pairs)
        vectors = embedder.embed_many([p["text"][:max_chars] for p in self.pairs])
        m = np.asarray(vectors, dtype=float)
        self.matrix = m / np.linalg.norm(m, axis=1, keepdims=True)
        self.embedder = embedder

    def search(self, query: str, k: int = 5, vector: Optional[Sequence[float]] = None) -> list[Mapping[str, Any]]:
        import numpy as np

        v = np.asarray(vector if vector is not None else self.embedder.embed_query(query), dtype=float)
        scores = self.matrix @ (v / np.linalg.norm(v))
        order = np.argsort(-scores, kind="stable")[:k]
        # in conversation order, as the baseline presents them
        return [self.pairs[i] for i in sorted(order, key=lambda i: self.pairs[i]["turn"])]

    def source(self, k: int = 5) -> Callable[[str], Recall]:
        def source(query: str) -> Recall:
            t0 = time.perf_counter()
            hits = self.search(query, k)
            text = "\n\n".join(p["text"] for p in hits)
            covers = [c for p in hits for c in p["covers"]]
            return Recall(text, covers, len(hits), _tokens(text), (time.perf_counter() - t0) * 1000)

        return source


def beam_probe_rows(conv_ids: Sequence[str], *, ns: Optional[str] = None) -> list[dict[str, Any]]:
    """Every probe of the conversations (abstention included), with gold turn ids and scope."""
    from kgx.memory.evaluate import beam_message_id
    from kgx.memory.retrieval import scope_for

    rows = []
    for cid in conv_ids:
        source = f"{ns}/beam:{cid}" if ns else f"beam:{cid}"
        for p in bench.beam_conversation(cid).probes:
            rows.append({"conv": cid, "source": source, "scope": scope_for(source), "probe": p.id, "ability": p.ability,
                         "question": p.question, "answer_gold": p.answer, "rubric": list(p.rubric),
                         "gold": [beam_message_id(cid, t, ns=ns) for t in p.evidence]})
    return rows


# =============================================================================================
# DolphinBench
# =============================================================================================


def dolphin_root() -> Path:
    root = bench.dolphin_repo()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


def dolphin_history_text(persona: str = "alex", n_messages: int = 300) -> tuple[str, list[str]]:
    """The persona's first ``n_messages``, one line each, prefixed with their date and time as the
    benchmark's ingestion sends them (``[2023-03-05T09:30:00-05:00] …``)."""
    from kgx.memory.evaluate import dolphin_message_id

    msgs = bench.dolphin_messages(persona, n_messages)
    text = "\n".join(f"[{m.ts.isoformat()}] {m.content}" for m in msgs)
    return text, [dolphin_message_id(persona, m.id) for m in msgs]


JUDGE_SETTINGS: dict[str, Any] = {}


def patch_dolphin_judge(model: Optional[str] = None, reasoning_effort: str = "low", max_completion_tokens: int = 8000) -> dict[str, Any]:
    """Route DolphinBench's ``llm_judge`` through ``kgx.glm``'s cached client.

    Every judge call in the pinned graders (``judge_field_value``, ``judge_action_fields``,
    ``grade_llm_judge``) goes through ``graders.llm_judge._call_judge(system, user, config)``; the
    official transport posts the same two messages to Azure ``gpt-5.6-sol`` (reasoning medium) with
    ``response_format=json_object``. This replacement posts them to ``model`` (default the series'
    judge, ``gpt-5.5``) through the cache and ledger, and records the exchange with the graders' own
    ``record_response`` so the grading evidence names the model that actually judged.
    """
    dolphin_root()
    from graders import llm_judge
    from graders.judge_recording import record_response, replay_response

    model = model or glm.MODELS["judge"]
    client = glm.client()
    settings = {"model": model, "reasoning_effort": reasoning_effort, "max_completion_tokens": max_completion_tokens,
                "response_format": {"type": "json_object"}}

    def _call_judge(system_prompt: str, user_prompt: str, config: dict, timeout: Optional[int] = None) -> dict:
        recorded = replay_response(system_prompt, user_prompt, config)
        if recorded is not None:
            return recorded
        messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
        t0 = time.monotonic()
        response = client.chat.completions.create(messages=messages, **settings)
        raw = response.model_dump(mode="json", exclude_none=True)
        record_response(dict(settings), messages, raw, (time.monotonic() - t0) * 1000)
        text = raw["choices"][0]["message"].get("content") or ""
        if not text.strip():
            raise RuntimeError(f"judge returned empty content (finish_reason={raw['choices'][0].get('finish_reason')})")
        return llm_judge._extract_json(text)

    llm_judge._call_judge = _call_judge
    JUDGE_SETTINGS.clear()
    JUDGE_SETTINGS.update(settings)
    return dict(settings)


def dolphin_release(persona: str = "alex", test_ids: Optional[Iterable[str]] = None) -> dict[str, Any]:
    """The release the harness reads (hash-checked by ``harness.submission.read_release``), cut to one
    persona and, optionally, to some tests."""
    root = dolphin_root()
    from harness.submission import read_release

    release = read_release(root)
    rel = dict(release[persona])
    if test_ids is not None:
        keep = {str(t).zfill(3) for t in test_ids}
        rel["tests"] = [t for t in rel["tests"] if str(t["id"]).zfill(3) in keep]
    return {persona: rel}


class DolphinAdapter:
    """Our agent behind DolphinBench's adapter contract (``harness.adapter.Adapter``), tests only.

    ``make_agent(request, app_tools) → MemoryAgent`` builds a fresh agent per test, given the app
    tools as :class:`~kgx.memory.agent.AgentTool`\\ s that call the runner-supplied MCP server. The
    template's MCP connection (``examples.mcp_connection.connect_apps``) is used as is.
    """

    def __init__(self, make_agent: Callable[[Any, list[Any]], Any], *, name: str, settings: Mapping[str, Any]) -> None:
        self.make_agent, self.name, self._settings = make_agent, name, dict(settings)
        self.runs: dict[str, Any] = {}
        self.app_python = sys.executable

    def identity(self) -> dict[str, Any]:
        return {"name": self.name, "settings": self._settings, "kgx": "kgx.memory.agent.MemoryAgent"}

    def run_interaction(self, request: Any) -> Any:
        from kgx.memory.build import _run

        return _run(self._arun(request))

    async def _arun(self, request: Any) -> Any:
        from examples.mcp_connection import connect_apps
        from harness.adapter import InteractionRecord

        from kgx.memory.agent import AgentTool, JsonSchemaTool, fill_defaults

        # The app server's own INFO lines ("Processing request of type …") would land in the caller's stderr;
        # FASTMCP_LOG_LEVEL only quiets that logging. Everything else in the runner's app config is passed unchanged.
        config = {**request.apps, "env": {**request.apps["env"], "FASTMCP_LOG_LEVEL": "WARNING"}}
        async with connect_apps(config) as apps:
            listed = (await apps.list_tools()).tools

            def app_tool(t: Any) -> AgentTool:
                async def run(arguments: dict[str, Any], _name: str = t.name) -> Any:
                    result = await apps.call_tool(_name, arguments)
                    return mcp_result_text(result)

                # The server logs the arguments it executed, schema defaults included, and the harness grades only
                # app calls that match a transcript call exactly; so the transcript records them the same way.
                return AgentTool(JsonSchemaTool(t.name, t.description or "", t.inputSchema), run,
                                 lambda text: (text, []), kind="app", prepare=fill_defaults(t.inputSchema))

            agent = self.make_agent(request, [app_tool(t) for t in listed])
            t0 = time.monotonic()
            run = await agent.arun(request.dated_message)
            duration = (time.monotonic() - t0) * 1000
        self.runs[request.interaction_id] = run
        missing = [i for i, m in enumerate(run.transcript) if m["role"] == "assistant" and not m.get("usage")]
        if missing:  # the harness requires API-reported usage on every assistant response; never drop or invent it
            raise RuntimeError(f"assistant messages {missing} have no recorded usage")
        return InteractionRecord(settings=agent.settings(), messages=run.transcript, duration_ms=duration)

    # The tests phase only: memory is the canonical graph, read-only, built by notebook 21.
    def freeze(self, persona: str) -> dict:  # pragma: no cover - not used
        return {"persona": persona}

    def verify_checkpoint(self, persona: str, checkpoint: dict) -> None:  # pragma: no cover
        return None

    def total_cost_usd(self, phase: str) -> float:
        return float(sum(r.usd for r in self.runs.values()))


def mcp_result_text(result: Any) -> str:
    """An MCP ``CallToolResult`` → the text the model sees (the server's own JSON strings)."""
    parts = []
    for c in getattr(result, "content", None) or []:
        parts.append(getattr(c, "text", None) or json.dumps(getattr(c, "model_dump", lambda: str(c))(), default=str))
    text = "\n".join(parts)
    if getattr(result, "isError", False):
        return json.dumps({"error": text})
    return text


def dolphin_grade(spec: Mapping[str, Any], evidence: Mapping[str, Any]) -> dict[str, Any]:
    """``Runner._grade`` with the details kept: the harness's ``grading_calls`` (the server log's app
    calls, checked against the transcript) into ``graders.mechanical.grade_tool_trace``."""
    dolphin_root()
    from graders.mechanical import grade_tool_trace
    from harness.submission import grading_calls

    calls = grading_calls(evidence["row"], "saved execution")
    config = copy.deepcopy(spec["grade"]["config"])
    config["raise_on_judge_error"] = True
    result = grade_tool_trace(calls, config, test_message=spec["test"])
    checks = []
    for i, d in enumerate(result["details"]):
        a = d.get("assertion") or {}
        checks.append({"check": i, "passed": bool(d["ok"]), "type": a.get("type") or d.get("name", "").split(":")[0],
                       "name": d.get("name", ""), "reason": str(d.get("reason", ""))[:300],
                       "judge_model": (d.get("judge_settings") or {}).get("model")})
    return {"passed": bool(result["passed"]), "checks": checks, "app_calls": [c.get("tool") for c in calls]}


def run_dolphin_condition(name: str, make_agent: Callable[[Any, list[Any]], Any], settings: Mapping[str, Any],
                          release: Mapping[str, Any], out_dir: Path, *, persona: str = "alex", workers: int = 6,
                          ) -> tuple[DolphinAdapter, list[dict[str, Any]]]:
    """Every test of ``release`` through the harness's ``Runner`` with our adapter, then graded.

    Evidence and grades are saved under ``out_dir/name`` by the runner's own layout, and a finished
    test is not run again. Tests run ``workers`` at a time (each in its own thread, app server and
    event loop).
    """
    import concurrent.futures

    dolphin_root()
    from harness.durable_json import save_json
    from harness.runner import Runner
    from harness.submission import load_json

    adapter = DolphinAdapter(make_agent, name=name, settings=settings)
    directory = Path(out_dir) / name
    runner = Runner(dict(release), directory, adapter, identity={"adapter": adapter.identity(), "kgx_condition": name},
                    allow_paid=True)
    specs = list(release[persona]["tests"])

    def one(spec: Mapping[str, Any]) -> dict[str, Any]:
        tid = str(spec["id"]).zfill(3)
        row: dict[str, Any] = {"condition": name, "test": tid}
        try:
            evidence = runner._execute("tests", persona, spec)
        except Exception as e:  # noqa: BLE001 — recorded as a failed test
            row.update(passed=False, error=f"run: {type(e).__name__}: {e}"[:400], checks=[])
            return row
        grade_path = runner._path("grades", persona, tid)
        if grade_path.exists():
            grade = load_json(grade_path.read_bytes())
        else:
            try:
                grade = dolphin_grade(spec, evidence)
            except Exception as e:  # noqa: BLE001
                row.update(passed=False, error=f"grade: {type(e).__name__}: {e}"[:400], checks=[])
                return row
            save_json(grade_path, grade)
        row.update(passed=grade["passed"], checks=grade["checks"], app_calls=grade.get("app_calls", []), error="")
        msgs = evidence["row"]["messages"]
        row["final"] = next((m.get("content", "") for m in reversed(msgs) if m["role"] == "assistant"), "")
        row["tool_names"] = [c["name"] for m in msgs if m["role"] == "assistant" for c in m.get("tool_calls", [])]
        row["memory_args"] = [c["arguments"] for m in msgs if m["role"] == "assistant" for c in m.get("tool_calls", [])
                              if c["name"] == "recall_memory"]
        row["memory_results"] = [m["content"] for m in msgs if m["role"] == "tool" and any(
            c["id"] == m["tool_call_id"] and c["name"] == "recall_memory"
            for a in msgs if a["role"] == "assistant" for c in a.get("tool_calls", []))]
        usage = [m.get("usage") or {} for m in msgs if m["role"] == "assistant"]
        row["prompt_tokens"] = sum(u.get("prompt_tokens", 0) for u in usage)
        row["cached_tokens"] = sum((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0 for u in usage)
        row["completion_tokens"] = sum(u.get("completion_tokens", 0) for u in usage)
        row["llm_calls"] = len(usage)
        row["usd"] = sum(glm.cost_usd(settings.get("model", "gpt-5.6-luna"), u.get("prompt_tokens", 0),
                                      (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0,
                                      u.get("completion_tokens", 0)) for u in usage)
        row["duration_ms"] = evidence["row"].get("duration_ms")
        row["llm_ms"] = sum(m.get("duration_ms", 0) for m in msgs if m["role"] == "assistant")
        return row

    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        futures = [pool.submit(contextvars.copy_context().run, one, s) for s in specs]
        rows = [f.result() for f in futures]
    return adapter, rows


# =============================================================================================
# STATE-Bench
# =============================================================================================

STATE_RUN: contextvars.ContextVar[int] = contextvars.ContextVar("kgx_state_run", default=1)


def state_root() -> Path:
    root = bench.state_bench_repo()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return root


class _RunMarked:
    """Stands in for a cached client's ``responses``: adds ``metadata={"kgx_run": n}`` for runs after
    the first, so run *n* of a task is a fresh sample and not a replay of run 1 from the cache.

    Run 1 sends the harness's requests unchanged. ``metadata`` is stored with the response and does
    not reach the model.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def create(self, **kwargs: Any) -> Any:
        run = STATE_RUN.get()
        if run > 1:
            kwargs = {**kwargs, "metadata": {**(kwargs.get("metadata") or {}), "kgx_run": str(run)}}
        return self._inner.create(**kwargs)


def _state_client() -> Any:
    c = glm.client()
    c.responses = _RunMarked(c.responses)
    return c


def patch_state_bench_clients(*, agent_model: Optional[str] = None, eval_model: Optional[str] = None) -> dict[str, str]:
    """Point STATE-Bench's client builders at ``kgx.glm``'s cached client.

    The harness builds ``openai.OpenAI`` clients in ``state_bench.client._build_openai_client`` (the
    agent, provider ``openai``) and ``_build_azure_openai_client`` (the locked simulator and judge,
    Azure by design). Both are replaced; the eval "deployment" is the model id the request names,
    ``gpt-5.4-2026-03-05`` (the protocol's GPT-5.4). Nothing else in the harness changes; the
    protocol's prompt hashes are still checked by the caller.
    """
    state_root()
    import state_bench.client as sbc

    agent_model = agent_model or glm.MODELS["agent"]
    eval_model = eval_model or glm.MODELS["statebench"]
    os.environ.update({
        "STATE_BENCH_AGENT_PROVIDER": "openai", "STATE_BENCH_AGENT_MODEL": agent_model,
        "STATE_BENCH_AGENT_API_KEY": os.environ.get("OPENAI_API_KEY") or "kgx-glm",
        "STATE_BENCH_EVAL_ENDPOINT": "https://kgx-glm.invalid", "STATE_BENCH_EVAL_DEPLOYMENTS": eval_model,
        "STATE_BENCH_EVAL_API_KEY": "kgx-glm",
    })
    sbc._build_openai_client = lambda api_key_var: _state_client()
    sbc._build_azure_openai_client = lambda endpoint, api_key_var="AZURE_OPENAI_API_KEY": _state_client()
    return {"agent": agent_model, "simulator_and_judge": eval_model}


@dataclass
class StateHarness:
    """The pieces ``run_batch`` builds, built once: domain, protocol, clients, judges."""

    domain: Any
    protocol: Any
    agent_client: Any
    sim_client: Any
    task_judge: Any
    ux_judge: Any
    tasks_dir: Path

    @classmethod
    def build(cls, domain_name: str = "travel") -> "StateHarness":
        state_root()
        from state_bench.client import build_llm_client, build_locked_judge_client, build_user_sim_client
        from state_bench.domain import get_domain_config
        from state_bench.paths import domain_tasks_dir
        from state_bench.protocol import load_default_protocol
        from state_bench.scoring import TaskRequirementsJudge, UXQualityJudge

        domain = get_domain_config(domain_name)
        protocol = load_default_protocol()
        errors = protocol.validate_prompt_hashes()
        if errors:
            raise RuntimeError("STATE-Bench protocol prompt hashes failed: " + "; ".join(errors))
        judge_client = build_locked_judge_client()
        effort = protocol.judge_reasoning_effort
        return cls(domain, protocol, build_llm_client(provider="openai"), build_user_sim_client(),
                   TaskRequirementsJudge(client=judge_client, prompts_dir=domain.prompts_dir,
                                         system_prompt=domain.judge_system_prompt, reasoning_effort=effort),
                   UXQualityJudge(client=judge_client, prompts_dir=domain.prompts_dir,
                                  system_prompt=domain.judge_system_prompt, reasoning_effort=effort),
                   domain_tasks_dir(domain_name))

    def test_ids(self) -> list[str]:
        from state_bench.protocol import load_split_task_ids

        return list(load_split_task_ids(self.domain.name, "test", self.protocol.split_version))


def run_state_task(h: StateHarness, task_id: str, out_dir: Path, *, agent_class: Any = None, run: int = 1,
                   agent_model_name: Optional[str] = None, reasoning: Optional[str] = "low",
                   top_k: int = 3, tag: str = "nb28.state") -> dict[str, Any]:
    """``run_batch._run_single`` for one task and one run, with the ledger tagged by phase.

    The conversation (agent + simulator) is tagged ``<tag>.run``, the scoring (task-requirement and UX
    judges) ``<tag>.judge``. A trajectory already saved is scored if needed and not re-run.
    """
    state_root()
    from state_bench.agents.state_bench import StateBenchAgent
    from state_bench.env_loader import load_task_environment
    from state_bench.orchestrator import run_task
    from state_bench.schemas import TaskDefinition
    from state_bench.scripts.score import score_one

    token = STATE_RUN.set(run)
    try:
        run_dir = Path(out_dir) / f"run{run}"
        run_dir.mkdir(parents=True, exist_ok=True)
        out_path = run_dir / f"{task_id}.json"
        task = TaskDefinition.load(h.tasks_dir / f"{task_id}.json")
        result: dict[str, Any] = {"task_id": task_id, "run": run}
        t0 = time.monotonic()
        if not out_path.exists():
            env_data, _ = load_task_environment(h.domain, task)
            metadata = {**h.protocol.simulator_metadata(h.domain.name),
                        "agent_name": (agent_class or StateBenchAgent).__name__,
                        "agent_model": {"model_name": agent_model_name or glm.MODELS["agent"], "reasoning_level": reasoning}}
            with glm.tag(f"{tag}.run"):
                traj = run_task(task, env_data, task.user_id, h.agent_client, domain=h.domain, agent=None, env=None,
                                trajectory_metadata=metadata, simulator_client=h.sim_client, agent_class=agent_class,
                                retrieve_learnings_top_k=top_k, agent_reasoning_effort=reasoning)
            traj.save(out_path)
        result["seconds_run"] = time.monotonic() - t0
        saved = json.loads(out_path.read_text())
        if saved.get("task_completion_pass") is None:
            with glm.tag(f"{tag}.judge"):
                score = score_one(out_path, h.tasks_dir, h.task_judge, h.ux_judge, out_path, h.protocol, h.domain.name)
            result["scoring_status"] = score.get("status")
            if score.get("status") == "ERR":
                result["scoring_error"] = score.get("error")
            saved = json.loads(out_path.read_text())
        result.update({k: saved.get(k) for k in ("task_completion_pass", "state_requirements_met",
                                                 "task_requirements_met", "ux_score", "turns", "tool_calls",
                                                 "input_tokens", "cached_input_tokens", "output_tokens")})
        result["retrieve_calls"] = sum(1 for m in saved.get("conversation", []) for c in (m.get("tool_calls") or [])
                                       if c.get("name") == "retrieve_learnings")
        return result
    finally:
        STATE_RUN.reset(token)


def state_metrics(results_dir: Path, num_runs: int, domain: str = "travel") -> dict[str, Any]:
    """The harness's own ``compute_metrics`` summary over ``run1..run<num_runs>``, test split."""
    state_root()
    from state_bench.protocol import load_default_protocol
    from state_bench.scripts import compute_metrics as cm

    protocol = load_default_protocol()
    runs, meta = cm.load_all_runs(Path(results_dir), num_runs)
    runs, meta = cm.filter_runs_to_split(runs, meta, domain=domain, split="test", split_version=protocol.split_version)
    return cm.compute_summary(cm.build_matrices(runs), meta)


# ---------------------------------------------------------------------------------------------
# Learnings: extraction, storage, retrieval
# ---------------------------------------------------------------------------------------------


class Learning(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str = Field(description="One reusable, imperative instruction for a future agent, under 45 words. "
                                       "No customer names, booking ids, dates or amounts specific to this conversation.")
    applies_when: str = Field(description="The kind of request or situation it applies to, under 20 words")
    tools: list[str] = Field(description="Tool names the instruction is about (exact names from the trajectory), possibly empty")


class Learnings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    learnings: list[Learning] = Field(description="2 to 5 learnings")


LEARNING_SYSTEM = """You review one past conversation between a customer-service agent for a travel company and a customer, including every tool call the agent made and what it returned.
Write down what a future agent should do the same way, or differently, on a similar request: procedural learnings such as which tools to call and in what order, which policy checks and confirmations are needed before acting, what to tell the customer, and mistakes or detours to avoid.
Each learning must be general (no names, ids, dates or amounts from this conversation) and must be supported by what happened in the conversation. If the agent did something questionable, phrase the learning as the better procedure. Return 2 to 5 learnings."""


def trajectory_text(traj: bench.Trajectory, *, result_chars: int = 600) -> str:
    """A train trajectory as text for the extractor: turns, and each tool call with its (clipped) result."""
    lines = [f"Scenario id: {traj.task_id}"]
    for m in traj.messages:
        if m.role == "system":
            continue
        if m.content:
            lines.append(f"{m.role.upper()}: {m.content}")
        for c in m.tool_calls:
            res = json.dumps(c.result, ensure_ascii=False) if not isinstance(c.result, str) else c.result
            if len(res) > result_chars:
                res = res[:result_chars] + " […]"
            lines.append(f"  TOOL {c.name}({json.dumps(c.arguments, ensure_ascii=False)}) -> {res}")
    return "\n".join(lines)


async def extract_learnings(llm: Any, traj: bench.Trajectory) -> Learnings:
    """One strict-output call: the trajectory's procedural learnings."""
    msgs = [{"role": "system", "content": LEARNING_SYSTEM}, {"role": "user", "content": trajectory_text(traj)}]
    response = await llm.ainvoke(msgs, response_format=Learnings)
    return Learnings.model_validate_json(response.content)


LEARNING_SOURCE = "nb28/learnings:travel"
LEARNING_USER = "nb28/state-travel-agent"


def write_learnings(drv: Any, rows: Sequence[Mapping[str, Any]], *, source: str = LEARNING_SOURCE,
                    user_id: str = LEARNING_USER, canonical: str = "state:travel") -> dict[str, int]:
    """Learnings as ``(:Memory:Instruction {kind: 'instruction'})`` nodes in their own partition, linked
    to where they came from in the canonical partition:

    ``(learning)-[:LEARNED_FROM]->(:Session)`` (the train trajectory) and
    ``(learning)-[:ABOUT_TOOL]->(:ToolCall)`` (that trajectory's calls of the tools it names).
    ``rows``: ``{task_id, statement, applies_when, tools, embedding}``. The canonical nodes are only
    matched, never changed; deleting the partition (``store.clear``) removes the links with it.
    """
    from kgx.memory import store

    store.query(drv, """
        UNWIND $rows AS r
        CREATE (m:Memory:Instruction {source: $source, user_id: $user_id, kind: 'instruction',
                statement: r.statement, applies_when: r.applies_when, tools: r.tools, task_id: r.task_id,
                key: r.key, current: true, observed_at: '', evidence: []})
        WITH m, r
        CALL db.create.setNodeVectorProperty(m, 'embedding', r.embedding)
        WITH m, r
        MATCH (s:Session {source: $canonical, id: 'state-travel:' + r.task_id})
        CREATE (m)-[:LEARNED_FROM]->(s)
        WITH m, r, s
        OPTIONAL MATCH (msg:Message)-[:IN_SESSION]->(s)
        OPTIONAL MATCH (msg)-[:CALLED]->(tc:ToolCall) WHERE tc.name IN r.tools
        WITH m, collect(DISTINCT tc) AS calls
        FOREACH (tc IN calls | CREATE (m)-[:ABOUT_TOOL]->(tc))
    """, rows=[dict(r) for r in rows], source=source, user_id=user_id, canonical=canonical)
    return store.query(drv, """
        MATCH (m:Memory {source: $source})
        RETURN count(m) AS learnings, COUNT { MATCH (:Memory {source: $source})-[:LEARNED_FROM]->() } AS learned_from,
               COUNT { MATCH (:Memory {source: $source})-[:ABOUT_TOOL]->() } AS about_tool""", source=source)[0]


def link_similar_learnings(drv: Any, *, source: str = LEARNING_SOURCE, k: int = 8, min_score: float = 0.93) -> int:
    """``(:Memory)-[:SIMILAR {score}]->(:Memory)`` between learnings of *different* trajectories whose
    vector SEARCH score ((1+cos)/2) is at least ``min_score``; then ``support`` on each learning = how
    many distinct trajectories taught it (itself plus its SIMILAR neighbours)."""
    from kgx.memory import store

    store.query(drv, "MATCH (:Memory {source: $s})-[r:SIMILAR]->() DELETE r", s=source)
    store.query(drv, f"""
        MATCH (m:Memory {{source: $s}})
        CALL (m) {{
          MATCH (o:Memory) SEARCH o IN (VECTOR INDEX {store.MEMORY_VECTOR} FOR m.embedding WHERE o.source = $s LIMIT $k)
            SCORE AS score
          WHERE o <> m AND o.task_id <> m.task_id AND score >= $min
          RETURN o, score
        }}
        MERGE (m)-[r:SIMILAR]->(o) SET r.score = score
    """, s=source, k=k + 1, min=min_score)
    store.query(drv, """
        MATCH (m:Memory {source: $s})
        OPTIONAL MATCH (m)-[:SIMILAR]-(o:Memory)
        WITH m, collect(DISTINCT o.task_id) + [m.task_id] AS tasks
        UNWIND tasks AS t
        WITH m, count(DISTINCT t) AS support
        SET m.support = support""", s=source)
    return store.query(drv, "MATCH (:Memory {source: $s})-[r:SIMILAR]->() RETURN count(r) AS n", s=source)[0]["n"]


class LearningStore:
    """``retrieve_learnings(query, top_k)`` over the learnings partition.

    Vector SEARCH (``memory_embedding``, in-index filter on the partition) for ``top_k × fanout``
    candidates; then graph expansion and re-ranking: each candidate's score gets
    ``support_weight × log2(support)`` (how many trajectories taught the same thing, through
    ``SIMILAR``), and a candidate ``SIMILAR`` to one already picked is skipped, so the ``top_k``
    returned are different learnings. Returns statements, with the situation they apply to.
    """

    def __init__(self, drv: Any, embedder: Any = None, *, source: str = LEARNING_SOURCE, fanout: int = 4,
                 support_weight: float = 0.01) -> None:
        self.drv, self.source, self.fanout, self.support_weight = drv, source, fanout, support_weight
        self.embedder = embedder or glm.embedder()
        self.calls: list[dict[str, Any]] = []

    def candidates(self, query: str, n: int) -> list[dict[str, Any]]:
        from kgx.memory import store

        vec = self.embedder.embed_query(query)
        return store.query(self.drv, f"""
            MATCH (m:Memory) SEARCH m IN (VECTOR INDEX {store.MEMORY_VECTOR} FOR $v WHERE m.source = $s LIMIT $n) SCORE AS score
            OPTIONAL MATCH (m)-[:SIMILAR]-(o:Memory)
            RETURN elementId(m) AS key, m.statement AS statement, m.applies_when AS applies_when, m.task_id AS task_id,
                   coalesce(m.support, 1) AS support, score, collect(elementId(o)) AS similar
            ORDER BY score DESC""", v=vec, s=self.source, n=n)

    def retrieve(self, query: str, top_k: int = 3) -> list[str]:
        import math

        rows = self.candidates(query, top_k * self.fanout)
        for r in rows:
            r["rank_score"] = r["score"] + self.support_weight * math.log2(max(1, r["support"]))
        rows.sort(key=lambda r: (-r["rank_score"], r["key"]))
        picked: list[dict[str, Any]] = []
        for r in rows:
            if any(r["key"] in p["similar"] or p["key"] in r["similar"] for p in picked):
                continue
            picked.append(r)
            if len(picked) == top_k:
                break
        self.calls.append({"query": query, "picked": [p["key"] for p in picked]})
        return [f"{p['statement']} (applies when: {p['applies_when']})" for p in picked]


def learnings_agent_class(store: LearningStore) -> type:
    """A ``StateBenchAgent`` subclass whose ``retrieve_learnings`` is ``store.retrieve`` — the hook
    the Agent Learning Track documents (``docs/memory/builtin-hook.md``)."""
    state_root()
    from state_bench.agents.state_bench import StateBenchAgent

    class GraphLearningsAgent(StateBenchAgent):
        def retrieve_learnings(self, query: str, top_k: int = 3) -> list[str]:
            return store.retrieve(query, top_k=top_k)

    return GraphLearningsAgent
