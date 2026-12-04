"""The canonical memory graph: the partitions every notebook from 22 on reads.

Notebook 21 measures the extractor and then builds, once, the graph the rest of the series
uses. This module is that build, so a later notebook can say ``build.ensure_all(drv)`` and get
the same graph whether it is the first run (live, metered calls) or the hundredth (all cache).

==================  ===============================================  ==========================
partition           what goes in                                     extractor
==================  ===============================================  ==========================
``beam:15``         BEAM 100K conversations 15, 16, 11, 17: every    :class:`MemoryExtractor`,
``beam:16``         session, user turns as targets, assistant        4 user turns per call
``beam:11``         turns as context
``beam:17``
``dolphin:alex``    DolphinBench Alex, first 300 messages, one       :class:`MemoryExtractor`,
                    session per calendar day                         8 messages per call
``state:travel``    STATE-Bench travel, all 100 train trajectories   :class:`ToolCallExtractor`
                                                                     (no LLM)
==================  ===============================================  ==========================

Every ``ensure_*`` is idempotent: sessions already in the graph are skipped, so it is safe to
call at the top of any notebook. Extraction runs in two phases: every pending window is
extracted concurrently first (filling the ``kgx.glm`` cache), then episodes are ingested one at a
time from the cache, so writes never race each other. Live calls are tagged
``nb21.build.<partition>`` in the ledger.

The second half is the **Batch API path** (:func:`batch_extract`): the same request bodies the
cached client would send, submitted as one OpenAI batch at half price, with the results written
*into* the cache under the same keys — after which the normal ingest path runs from cache and
does not know the difference.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import copy
import json
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Coroutine, Iterable, TypeVar

from kgx import bench, glm
from kgx.memory import conversation as cv
from kgx.memory import store
from kgx.memory.extract import (
    CallRecord,
    IngestStats,
    MemoryExtractor,
    ToolCallExtractor,
    batch_embedder,
    ingest,
)
from kgx.memory.schema import MemoryExtraction

T = TypeVar("T")

#: What the canonical graph holds. Later notebooks read these partitions and never write them.
CANONICAL: dict[str, tuple] = {"beam": ("15", "16", "11", "17"), "dolphin": ("alex", 300), "state": ("travel",)}

#: Extractor settings per source. Notebook 21 §3 picks ``targets_per_call`` with a sweep.
BEAM_SETTINGS: dict[str, Any] = {"targets_per_call": 4, "context_turns": 2, "target_roles": ("user",)}
DOLPHIN_SETTINGS: dict[str, Any] = {"targets_per_call": 8, "context_turns": 2, "target_roles": ("user",)}

#: How many extraction calls are in flight at once during the prefetch phase.
CONCURRENCY = 12

BATCH_DIR = glm.ROOT / "output" / "batches"


def _run(coro: Coroutine[Any, Any, T]) -> T:
    """Run a coroutine from sync code, including inside Jupyter's already-running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    ctx = contextvars.copy_context()
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        return pool.submit(ctx.run, asyncio.run, coro).result()


async def _aclose(llm: Any) -> None:
    """Close an LLM's async HTTP client inside the loop that used it.

    Each sync ``ensure_*`` runs in a fresh event loop; an ``AsyncOpenAI`` client left open is
    closed by the garbage collector after that loop has gone, which prints a harmless but noisy
    ``Event loop is closed`` traceback.
    """
    client = getattr(llm, "async_client", None)
    inner = getattr(client, "_inner", client)
    if inner is not None and hasattr(inner, "close"):
        try:
            await inner.close()
        except Exception:  # noqa: BLE001 — best effort
            pass


def extractor(role: str = "extract", **kw: Any) -> MemoryExtractor:
    """A :class:`MemoryExtractor` on ``glm.llm(role)``; ``kw`` go to the extractor."""
    return MemoryExtractor(glm.llm(role), **kw)


def extractor_settings(ex: Any) -> dict[str, str]:
    """What a ``Session`` records about how it was extracted (strings: they go through ``DocumentInfo``)."""
    if isinstance(ex, MemoryExtractor):
        return {"extractor": "MemoryExtractor", "model": str(getattr(ex.llm, "model_name", "?")),
                "targets_per_call": str(ex.targets_per_call), "context_turns": str(ex.context_turns),
                "target_roles": ",".join(ex.target_roles)}
    return {"extractor": type(ex).__name__}


def _sessions(drv: Any, episodes: list[cv.Episode]) -> dict[str, dict[str, Any]]:
    rows = store.query(drv, f"""
        MATCH (s:{store.SESSION}) WHERE s.id IN $ids
        RETURN s.id AS id, s.build_status AS status, s.targets_per_call AS targets_per_call,
               s.extractor AS extractor""", ids=[e.id for e in episodes])
    return {r["id"]: r for r in rows}


def _pending(drv: Any, episodes: list[cv.Episode], force: bool) -> list[cv.Episode]:
    """Episodes to (re)ingest: no ``Session`` yet, or one left ``build_status="writing"`` by a failed
    write. Sessions written before build status existed (no ``build_status``) count as done."""
    if force:
        return list(episodes)
    have = _sessions(drv, episodes)
    return [e for e in episodes if e.id not in have or have[e.id].get("status") == "writing"]


def _warn_on_mismatch(drv: Any, episodes: list[cv.Episode], ex: Any) -> list[str]:
    """Sessions already built with different extractor settings than ``ex`` (they are not rebuilt)."""
    want = extractor_settings(ex).get("targets_per_call")
    odd = [sid for sid, r in _sessions(drv, episodes).items()
           if want and r.get("targets_per_call") not in (None, want)]
    if odd:
        warnings.warn(f"{len(odd)} session(s) were built with targets_per_call != {want} and are kept as they are "
                      f"(e.g. {odd[0]}); pass force=True to rebuild them", RuntimeWarning, stacklevel=3)
    return odd


async def prefetch(ex: MemoryExtractor, episodes: Iterable[cv.Episode], *, concurrency: int = CONCURRENCY) -> list[CallRecord]:
    """Extract every window of every episode concurrently, filling the cache; nothing is written.

    The records are returned (and kept on ``ex.records``) so a caller can inspect failures. A
    failed window is not cached, so the ingest that follows retries it.
    """
    sem = asyncio.Semaphore(concurrency)

    async def one(ctx: list, window: list) -> CallRecord:
        async with sem:
            return await ex.extract_window(ctx, window)

    jobs = [one(c, w) for ep in episodes for c, w in ex.windows(cv.episode_chunks(ep).chunks)]
    records = list(await asyncio.gather(*jobs))
    ex.records.extend(records)
    return records


async def aensure_episodes(
    drv: Any,
    episodes: list[cv.Episode],
    ex: Any,
    *,
    tag: str,
    force: bool = False,
    embed: bool = True,
) -> list[IngestStats]:
    """Prefetch (memory extractors only), then ingest each pending episode in order."""
    store.setup(drv)
    _warn_on_mismatch(drv, episodes, ex)
    half_written = {sid for sid, r in _sessions(drv, episodes).items() if r.get("status") == "writing"}
    todo = _pending(drv, episodes, force)
    todo_ids = {e.id for e in todo}
    skipped = [IngestStats(episode=e.id, nodes=0, relationships=0, memories=0, entities=0, skipped=True)
               for e in episodes if e.id not in todo_ids]
    embedder = batch_embedder() if embed else None
    out: list[IngestStats] = []
    with glm.tag(tag):
        if todo and isinstance(ex, MemoryExtractor):
            warm = copy.copy(ex)
            warm.records = []
            await prefetch(warm, todo)
        try:
            for ep in todo:
                out.append(await ingest(drv, ep, ex, embedder, force=force or ep.id in half_written,
                                        session_properties=extractor_settings(ex)))
        finally:
            await _aclose(getattr(ex, "llm", None))
    order = {e.id: i for i, e in enumerate(episodes)}
    return sorted(out + skipped, key=lambda s: order[s.episode])


# =============================================================================================
# The canonical partitions
# =============================================================================================


def beam_extractor(**kw: Any) -> MemoryExtractor:
    from neo4j_graphrag.components.entity_relation_extractor import OnError

    return extractor(**{**BEAM_SETTINGS, "on_error": OnError.RAISE, **kw})


def dolphin_extractor(**kw: Any) -> MemoryExtractor:
    from neo4j_graphrag.components.entity_relation_extractor import OnError

    return extractor(**{**DOLPHIN_SETTINGS, "on_error": OnError.RAISE, **kw})


async def aensure_beam(drv: Any, conv_id: str, *, force: bool = False, targets_per_call: int = 4) -> list[IngestStats]:
    conv = bench.beam_conversation(conv_id)
    return await aensure_episodes(drv, cv.beam_episodes(conv), beam_extractor(targets_per_call=targets_per_call),
                                  tag=f"nb21.build.beam:{conv_id}", force=force)


def ensure_beam(drv: Any, conv_id: str, *, force: bool = False, targets_per_call: int = 4) -> list[IngestStats]:
    """Partition ``beam:<conv_id>``: every session of a BEAM 100K conversation."""
    return _run(aensure_beam(drv, conv_id, force=force, targets_per_call=targets_per_call))


def dolphin_episodes(persona: str = "alex", n_messages: int = 300, *, start: int = 0, ns: str | None = None) -> list[cv.Episode]:
    """A persona's messages ``start:n_messages`` as one episode per calendar day."""
    msgs = bench.dolphin_messages(persona)[start:n_messages]
    return cv.dolphin_episodes(msgs, by="day", ns=ns)


async def aensure_dolphin(drv: Any, persona: str = "alex", n_messages: int = 300, *, force: bool = False,
                          targets_per_call: int = 8) -> list[IngestStats]:
    return await aensure_episodes(drv, dolphin_episodes(persona, n_messages),
                                  dolphin_extractor(targets_per_call=targets_per_call),
                                  tag=f"nb21.build.dolphin:{persona}", force=force)


def ensure_dolphin(drv: Any, persona: str = "alex", n_messages: int = 300, *, force: bool = False,
                   targets_per_call: int = 8) -> list[IngestStats]:
    """Partition ``dolphin:<persona>``: the persona's first ``n_messages``, one session per day."""
    return _run(aensure_dolphin(drv, persona, n_messages, force=force, targets_per_call=targets_per_call))


def state_episodes(domain: str = "travel", *, ns: str | None = None) -> list[cv.Episode]:
    return [cv.state_bench_episode(t, ns=ns) for t in bench.state_bench_trajectories(domain)]


async def aensure_state(drv: Any, domain: str = "travel", *, force: bool = False, embed: bool = True) -> list[IngestStats]:
    episodes = state_episodes(domain)
    tools = {u.id: u.tool_uses for ep in episodes for u in ep.utterances if u.tool_uses}
    return await aensure_episodes(drv, episodes, ToolCallExtractor(tools), tag=f"nb21.build.state:{domain}",
                                  force=force, embed=embed)


def ensure_state(drv: Any, domain: str = "travel", *, force: bool = False, embed: bool = True) -> list[IngestStats]:
    """Partition ``state:<domain>``: every train trajectory, tool calls as structure, no LLM.

    ``embed`` embeds the messages (and artifact names) so the message vector index covers this
    partition too; it is the only paid call here, at embedding prices.
    """
    return _run(aensure_state(drv, domain, force=force, embed=embed))


def ensure_all(drv: Any, *, force: bool = False) -> dict[str, list[IngestStats]]:
    """Every canonical partition, by partition name. Free when everything is already built."""
    out: dict[str, list[IngestStats]] = {}
    for conv_id in CANONICAL["beam"]:
        out[f"beam:{conv_id}"] = ensure_beam(drv, conv_id, force=force)
    persona, n = CANONICAL["dolphin"]
    out[f"dolphin:{persona}"] = ensure_dolphin(drv, persona, n, force=force)
    for domain in CANONICAL["state"]:
        out[f"state:{domain}"] = ensure_state(drv, domain, force=force)
    return out


def partitions() -> list[str]:
    return ([f"beam:{c}" for c in CANONICAL["beam"]] + [f"dolphin:{CANONICAL['dolphin'][0]}"]
            + [f"state:{d}" for d in CANONICAL["state"]])


def partition_counts(drv: Any, sources: Iterable[str] | None = None) -> Any:
    """One row per partition: sessions, messages, entities, memories by kind, tool calls."""
    import pandas as pd

    sources = list(sources or partitions())
    rows = store.query(drv, """
        UNWIND $sources AS src
        CALL (src) {
          MATCH (n {source: src})
          RETURN sum(CASE WHEN n:Session THEN 1 ELSE 0 END) AS sessions,
                 sum(CASE WHEN n:Message THEN 1 ELSE 0 END) AS messages,
                 sum(CASE WHEN n:Message AND n.role = 'user' THEN 1 ELSE 0 END) AS user_messages,
                 sum(CASE WHEN n:__Entity__ THEN 1 ELSE 0 END) AS entities,
                 sum(CASE WHEN n:Memory THEN 1 ELSE 0 END) AS memories,
                 sum(CASE WHEN n:ToolCall THEN 1 ELSE 0 END) AS tool_calls
        }
        CALL (src) {
          OPTIONAL MATCH (m:Memory {source: src})
          WITH m.kind AS kind, count(m) AS n WHERE kind IS NOT NULL
          RETURN collect([kind, n]) AS kinds
        }
        RETURN src AS partition, sessions, messages, user_messages, entities, memories, tool_calls, kinds
    """, sources=sources)
    for r in rows:
        r.update({k: n for k, n in r.pop("kinds")})
    df = pd.DataFrame(rows).fillna(0)
    kinds = [k for k in ("preference", "decision", "fact", "goal", "commitment", "instruction") if k in df]
    return df[["partition", "sessions", "messages", "user_messages", "entities", "memories", *kinds, "tool_calls"]]


# =============================================================================================
# The Batch API path
# =============================================================================================


class _Recorder:
    """Stands in for ``llm.async_client``: records each request and answers with an empty extraction."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs: Any) -> Any:
        self.requests.append(kwargs)
        empty = MemoryExtraction(entities=[], memories=[], relations=[]).model_dump_json()
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=empty))], usage=None)


def capture_requests(ex: MemoryExtractor, episodes: Iterable[cv.Episode]) -> list[dict[str, Any]]:
    """The exact ``chat.completions.create`` kwargs ``ex`` would send for these episodes.

    Nothing is sent: the extractor runs against a recorder. Because the requests are what the
    cached client would have received, ``glm.request_key("chat", body)`` is the cache key the
    normal ingest will look up.
    """
    rec = _Recorder()
    dry = copy.copy(ex)
    dry.llm = copy.copy(ex.llm)
    dry.llm.async_client = rec
    dry.records = []

    async def go() -> None:
        for ep in episodes:
            for c, w in dry.windows(cv.episode_chunks(ep).chunks):
                await dry.extract_window(c, w)

    _run(go())
    return [json.loads(json.dumps(glm._jsonable(r))) for r in rec.requests]


@dataclass
class BatchJob:
    """One Batch API submission, persisted to ``output/batches/<name>.json``."""

    name: str
    tag: str
    keys: list[str]
    requests: list[dict[str, Any]] = field(repr=False)
    batch_id: str | None = None
    status: str = "new"
    submitted_at: float | None = None
    finished_at: float | None = None
    request_counts: dict[str, int] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=dict)
    usd: float = 0.0
    usd_at_sync_price: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def path(self) -> Path:
        return BATCH_DIR / f"{self.name}.json"

    @property
    def turnaround_s(self) -> float | None:
        if self.submitted_at and self.finished_at:
            return self.finished_at - self.submitted_at
        return None

    def save(self) -> None:
        BATCH_DIR.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, name: str) -> "BatchJob | None":
        p = BATCH_DIR / f"{name}.json"
        return cls(**json.loads(p.read_text())) if p.exists() else None

    def summary(self) -> dict[str, Any]:
        return {"name": self.name, "batch_id": self.batch_id, "status": self.status, "requests": len(self.keys),
                "turnaround_s": None if self.turnaround_s is None else round(self.turnaround_s, 1),
                **self.usage, "usd": round(self.usd, 4), "usd_at_sync_price": round(self.usd_at_sync_price, 4),
                "errors": len(self.errors)}


def batch_lines(requests: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Batch API input lines; ``custom_id`` is the cache key, so results map straight back."""
    return [{"custom_id": glm.request_key("chat", r), "method": "POST", "url": "/v1/chat/completions", "body": r}
            for r in requests]


def cached_usage(requests: list[dict[str, Any]], cache: glm.Store | None = None) -> list[dict[str, Any]]:
    """Token usage and list-price cost of each request, read from its cached response.

    Exact where the ledger cannot be: it includes calls made under another tag (or in another
    notebook) and prices cached input tokens correctly. ``usd`` is ``None`` for a request that
    is not cached.
    """
    cache = cache or glm.Store()
    rows = []
    for r in requests:
        key = glm.request_key("chat", r)
        hit = cache.get(key)
        u = (hit or {}).get("usage") or {}
        prompt, completion = u.get("prompt_tokens", 0) or 0, u.get("completion_tokens", 0) or 0
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        reasoning = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
        rows.append({"key": key, "model": r.get("model"), "prompt": prompt, "cached": cached, "completion": completion,
                     "reasoning": reasoning,
                     "usd": glm.cost_usd(r["model"], prompt, cached, completion) if hit is not None else None})
    return rows


def estimate_batch_usd(requests: list[dict[str, Any]], *, output_ratio: float = 0.5) -> float:
    """A pre-submission estimate at batch price: exact prompt tokens (o200k, message text only), and
    output assumed to be ``output_ratio`` × prompt (the canonical build measured 0.39 for BEAM and
    0.46 for DolphinBench)."""
    total = 0.0
    for r in requests:
        prompt = sum(bench.tokens(str(m.get("content", ""))) for m in r.get("messages", []))
        total += glm.cost_usd(r["model"], prompt, 0, int(prompt * output_ratio), batch=True)
    return total


def submit_batch(name: str, requests: list[dict[str, Any]], *, tag: str, cache: glm.Store | None = None) -> BatchJob:
    """Submit the requests not already cached as one batch. Refuses offline or over budget."""
    cache = cache or glm.Store()
    todo = [r for r in requests if cache.get(glm.request_key("chat", r)) is None]
    job = BatchJob(name, tag, [glm.request_key("chat", r) for r in todo], todo)
    if not todo:
        job.status = "cached"
        return job
    if glm.offline():
        raise glm.CacheMiss(f"KGX_OPENAI_OFFLINE is set and batch {name!r} has {len(todo)} uncached requests")
    glm._check_budget(cache.ledger)
    estimate = estimate_batch_usd(todo)
    spent, cap = glm.spent_usd(cache.ledger), glm.budget_usd()
    if spent + estimate > cap:
        raise glm.BudgetExceeded(f"batch {name!r} is estimated at ${estimate:.2f}; with ${spent:.2f} spent it "
                                 f"would pass the ${cap:.2f} cap")
    import openai

    client = glm.client()
    payload = "\n".join(json.dumps(line) for line in batch_lines(todo)).encode()
    job.submitted_at = time.time()
    try:
        f = client.files.create(file=(f"{name}.jsonl", payload), purpose="batch")
        b = client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h",
                                  metadata={"kgx": name, "tag": tag})
    except (openai.AuthenticationError, openai.PermissionDeniedError) as e:
        # A restricted API key without the files/batches scopes: nothing was sent or billed.
        job.status, job.errors = "refused", [f"{type(e).__name__}: {e}"]
        job.save()
        return job
    job.batch_id, job.status = b.id, b.status
    job.save()
    return job


def _account(job: BatchJob, model: str, usage: dict[str, Any], cache: glm.Store) -> None:
    prompt, completion = usage.get("prompt_tokens", 0) or 0, usage.get("completion_tokens", 0) or 0
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    reasoning = ((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    usd = glm.cost_usd(model, prompt, cached, completion, batch=True)
    glm._record(glm.Entry(time.time(), job.tag, model, "batch", prompt, cached, completion, reasoning, usd), cache.ledger)
    glm.STATS.usd += usd
    job.usd += usd
    job.usd_at_sync_price += glm.cost_usd(model, prompt, cached, completion)
    for k, v in (("prompt", prompt), ("cached", cached), ("completion", completion), ("reasoning", reasoning)):
        job.usage[k] = job.usage.get(k, 0) + v


def collect_batch(job: BatchJob, *, cache: glm.Store | None = None) -> BatchJob:
    """Poll once; when the batch is done, write every result into the cache and the ledger."""
    cache = cache or glm.Store()
    if job.status in ("cached", "collected") or not job.batch_id:
        return job
    client = glm.client()
    b = client.batches.retrieve(job.batch_id)
    job.status = b.status
    job.request_counts = b.request_counts.model_dump() if b.request_counts else {}
    if b.status not in ("completed", "failed", "expired", "cancelled"):
        job.save()
        return job
    job.finished_at = float(b.completed_at or b.failed_at or b.expired_at or b.cancelled_at or time.time())
    by_key = dict(zip(job.keys, job.requests))
    if b.output_file_id:
        for line in client.files.content(b.output_file_id).text.splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            key, resp = row["custom_id"], row.get("response") or {}
            if resp.get("status_code") != 200 or key not in by_key:
                job.errors.append(f"{key[:12]}: {resp.get('status_code')} {row.get('error')}")
                continue
            body = resp["body"]
            cache.put(key, by_key[key], body)
            _account(job, body.get("model") or by_key[key]["model"], body.get("usage") or {}, cache)
    if b.error_file_id:
        for line in client.files.content(b.error_file_id).text.splitlines():
            if line.strip():
                row = json.loads(line)
                job.errors.append(f"{row['custom_id'][:12]}: {row.get('error') or row.get('response')}")
    job.status = "collected" if b.status == "completed" else b.status
    job.save()
    return job


def batch_extract(name: str, ex: MemoryExtractor, episodes: list[cv.Episode], *, tag: str,
                  wait: bool = True, poll_s: float = 20.0, timeout_s: float = 6 * 3600,
                  retry_refused: bool = False) -> BatchJob:
    """Capture → submit → wait → write into cache. Re-runnable: a finished job is read back.

    After this returns ``collected`` (or ``cached``), ``ingest`` with an extractor configured like
    ``ex`` runs entirely from the cache. A submission the API refused (``status="refused"``, e.g.
    a key without the ``api.files.write`` scope) is recorded and returned as is on later calls,
    unless ``retry_refused``.
    """
    requests = capture_requests(ex, episodes)
    cache = glm.Store()
    missing = [r for r in requests if cache.get(glm.request_key("chat", r)) is None]
    job = BatchJob.load(name)
    if job is not None and job.keys and set(job.keys) - {glm.request_key("chat", r) for r in requests}:
        raise ValueError(f"batch job {name!r} on disk was submitted for different requests (other extractor "
                         f"settings or episodes); use another name")
    if job is not None and job.status == "refused" and missing and not retry_refused:
        return job
    if job is None or (missing and job.status in ("cached", "collected", "failed", "expired", "cancelled", "refused")):
        job = submit_batch(name, requests, tag=tag, cache=cache)
    started = time.time()
    while wait and job.status not in ("cached", "collected", "failed", "expired", "cancelled", "refused"):
        job = collect_batch(job, cache=cache)
        if job.status in ("collected", "failed", "expired", "cancelled"):
            break
        if time.time() - started > timeout_s:
            break
        time.sleep(poll_s)
    return job
