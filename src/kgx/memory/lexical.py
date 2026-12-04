"""Conversations as graphrag's lexical graph: loading, chunking strategies, and their evaluation.

Notebook 19's library. Three groups:

* **Loading.** :class:`ConversationLoader` is a graphrag ``DataLoader``: it reads an episode
  written as JSON (:func:`write_episode_json`) and returns a ``LoadedDocument`` whose text is the
  rendered transcript and whose ``DocumentInfo`` is the ``Session`` node. :class:`ChunkScoper`
  stamps the session's scope (``source``, ``user_id``, ``session``) onto the chunks a splitter
  produced, so ``loader → TurnSplitter → ChunkScoper`` gives the same chunks as
  :func:`kgx.memory.conversation.episode_chunks`. :func:`episode_markdown` is a Markdown export
  for graphrag's ``MarkdownLoader``.
* **Chunk strategies.** :func:`turn_chunks`, :func:`exchange_chunks`, :func:`window_chunks` and
  :func:`fixed_chunks` cut the same episodes four ways, each chunk remembering which turns it
  covers (:class:`Unit`), so retrieval can be scored against BEAM's gold evidence turn ids.
  :func:`boundary_stats` counts what a character splitter does to speakers and sentences.
* **Evaluation and plumbing.** :func:`rank` (cosine top-k in numpy), :func:`recall_rows`
  (recall@k and tokens returned per probe), :func:`capture_logs` (see the Cypher a retriever
  sent), :func:`filterable_properties` (what a vector index really declares), :class:`TimingLog` (keep live timings across cached re-runs) and :class:`DbEmbedCache`
  (Neo4j GenAI ``ai.text.embed`` results kept on disk, spend written to the ``kgx.glm`` ledger).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, Union

from neo4j_graphrag.components.base import Component
from neo4j_graphrag.components.data_loader import DataLoader
from neo4j_graphrag.components.types import DocumentInfo, LoadedDocument, TextChunk, TextChunks

from kgx.memory.conversation import Episode, ToolUse, Utterance, render

# =============================================================================================
# Episodes on disk
# =============================================================================================


def episode_to_dict(ep: Episode) -> dict[str, Any]:
    """An episode as plain JSON-able data (tool uses and timestamps included)."""
    return {
        "id": ep.id,
        "source": ep.source,
        "user_id": ep.user_id,
        "title": ep.title,
        "meta": ep.meta,
        "utterances": [
            {
                "id": u.id,
                "role": u.role,
                "text": u.text,
                "ts": u.ts.isoformat() if u.ts else None,
                "tool_uses": [{"name": t.name, "arguments": t.arguments, "result": t.result} for t in u.tool_uses],
                "meta": u.meta,
            }
            for u in ep.utterances
        ],
    }


def episode_from_dict(data: dict[str, Any]) -> Episode:
    utterances = [
        Utterance(
            id=u["id"],
            role=u["role"],
            text=u["text"],
            ts=datetime.fromisoformat(u["ts"]) if u.get("ts") else None,
            tool_uses=[ToolUse(t["name"], t.get("arguments") or {}, t.get("result")) for t in u.get("tool_uses") or []],
            meta=u.get("meta") or {},
        )
        for u in data["utterances"]
    ]
    return Episode(data["id"], data["source"], data["user_id"], utterances, data.get("title", ""), data.get("meta") or {})


def write_episode_json(ep: Episode, path: Union[str, Path]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(episode_to_dict(ep), ensure_ascii=False, indent=1))
    return path


def episode_markdown(ep: Episode) -> str:
    """A human-readable Markdown export: one ``###`` heading per turn."""
    lines = [f"# {ep.title or ep.id}", "", f"session `{ep.id}` · user `{ep.user_id}` · partition `{ep.source}`", ""]
    for u in ep.utterances:
        when = f" · {u.ts.date().isoformat()}" if u.ts else ""
        lines += [f"### {u.role.capitalize()}{when} · `{u.local_id}`", "", u.text, ""]
    return "\n".join(lines)


class ConversationLoader(DataLoader):
    """A graphrag ``DataLoader`` for conversation episodes stored as JSON.

    ``run(filepath)`` returns a ``LoadedDocument``: ``text`` is the transcript in the
    header-per-turn form :class:`~kgx.memory.conversation.TurnSplitter` parses, and
    ``document_info`` is the episode's ``Session`` (``uid`` = the session id, so the lexical
    graph's ``Session`` node gets a stable id instead of a random UUID). ``metadata`` passed to
    ``run`` is merged over the episode's own. The parsed :class:`Episode` is kept in
    ``self.episodes`` by path, because ``LoadedDocument`` has nowhere to carry tool calls.
    """

    def __init__(self) -> None:
        self.episodes: dict[str, Episode] = {}

    def load_episode(self, filepath: Union[str, Path]) -> Episode:
        return episode_from_dict(json.loads(Path(filepath).read_text()))

    async def run(  # type: ignore[override]
        self,
        filepath: Union[str, Path],
        metadata: Optional[dict[str, str]] = None,
    ) -> LoadedDocument:
        ep = self.load_episode(filepath)
        self.episodes[str(filepath)] = ep
        info = ep.document_info()
        meta = {**(info.metadata or {}), **(metadata or {})}
        text = render(ep)
        return LoadedDocument(
            text=text,
            document_info=DocumentInfo(path=str(filepath), metadata=self.get_document_metadata(text, meta), uid=ep.id),
        )


class ChunkScoper(Component):
    """Copy a session's scope onto every chunk: ``session``, ``source``, ``user_id``, ``position``.

    A text splitter only sees text, so chunks from ``TurnSplitter`` know their turn id, role and
    timestamp but not which partition or user they belong to. Those are what a retriever filters
    on, so they must be chunk metadata (and hence ``Message`` properties) before the write.
    """

    async def run(self, text_chunks: TextChunks, document_info: DocumentInfo) -> TextChunks:
        meta = document_info.metadata or {}
        scope = {"session": document_info.uid, "source": meta.get("source"), "user_id": meta.get("user_id")}
        scope = {k: v for k, v in scope.items() if v is not None}
        out = []
        for i, c in enumerate(text_chunks.chunks):
            out.append(TextChunk(text=c.text, index=c.index, uid=c.uid, metadata={**(c.metadata or {}), **scope, "position": i}))
        return TextChunks(chunks=out)


# =============================================================================================
# Chunk strategies over episodes
# =============================================================================================


@dataclass
class Unit:
    """One retrievable chunk and the turns it covers."""

    id: str
    text: str
    turn_ids: list[str]
    session: str
    source: str
    meta: dict[str, Any] = field(default_factory=dict)


def _speaker(u: Utterance) -> str:
    return u.role.capitalize()


def _dialogue(us: Sequence[Utterance]) -> str:
    return "\n".join(f"{_speaker(u)}: {u.text}" for u in us)


def _turns(ep: Episode, roles: tuple[str, ...]) -> list[Utterance]:
    return [u for u in ep.utterances if u.role in roles]


def turn_chunks(eps: Iterable[Episode], roles: tuple[str, ...] = ("user", "assistant")) -> list[Unit]:
    """(a) one turn per chunk — the text alone, exactly what the ``Message`` node holds."""
    return [Unit(u.id, u.text, [u.id], ep.id, ep.source) for ep in eps for u in _turns(ep, roles)]


def exchange_chunks(eps: Iterable[Episode], roles: tuple[str, ...] = ("user", "assistant")) -> list[Unit]:
    """(b) one exchange per chunk: a user turn and every non-user turn up to the next user turn."""
    out = []
    for ep in eps:
        groups: list[list[Utterance]] = []
        for u in _turns(ep, roles):
            if u.role == "user" or not groups:
                groups.append([u])
            else:
                groups[-1].append(u)
        for g in groups:
            out.append(Unit(f"{g[0].id}..{g[-1].id}", _dialogue(g), [u.id for u in g], ep.id, ep.source))
    return out


def window_chunks(
    eps: Iterable[Episode], window: int = 4, stride: int = 2, roles: tuple[str, ...] = ("user", "assistant")
) -> list[Unit]:
    """(c) ``window`` consecutive turns per chunk, a new chunk every ``stride`` turns (within a session)."""
    out = []
    for ep in eps:
        ts = _turns(ep, roles)
        for start in range(0, len(ts), stride):
            g = ts[start : start + window]
            if not g:
                break
            out.append(Unit(f"{g[0].id}..{g[-1].id}", _dialogue(g), [u.id for u in g], ep.id, ep.source))
            if start + window >= len(ts):
                break
    return out


def session_text(ep: Episode, roles: tuple[str, ...] = ("user", "assistant")) -> tuple[str, list[tuple[int, int, str, str]]]:
    """The session as ``Speaker: text`` lines, and each turn's ``(start, end, turn_id, role)`` span."""
    parts, spans, pos = [], [], 0
    for u in _turns(ep, roles):
        line = f"{_speaker(u)}: {u.text}"
        spans.append((pos, pos + len(line), u.id, u.role))
        parts.append(line)
        pos += len(line) + 1
    return "\n".join(parts), spans


def locate(text: str, chunks: Iterable[TextChunk]) -> list[tuple[int, int]]:
    """Character offsets of each chunk in ``text``. Splitters return text only, so find it.

    Each chunk's text must occur in ``text`` exactly, as a substring: true for
    ``FixedSizeSplitter`` (it slices the input), false for splitters that strip, normalise or
    re-join text, for which this raises ``ValueError``. Chunks come in document order and never
    start before the previous one, so each search starts just after the previous chunk's start.
    """
    out, cursor = [], 0
    for c in chunks:
        start = text.find(c.text, cursor)
        if start < 0:
            raise ValueError(f"chunk {c.index} not found in text after offset {cursor}")
        out.append((start, start + len(c.text)))
        cursor = start + 1 if c.text else start
    return out


def covered(span: tuple[int, int], spans: Sequence[tuple[int, int, str, str]]) -> list[tuple[int, int, str, str]]:
    """The turn spans a character span overlaps."""
    s, e = span
    return [t for t in spans if t[0] < e and t[1] > s]


def fixed_chunks(eps: Iterable[Episode], splitter: Any, roles: tuple[str, ...] = ("user", "assistant")) -> list[Unit]:
    """(d) a character splitter (``FixedSizeSplitter``) run on each session's text, chunks mapped back to turns."""
    out = []
    for ep in eps:
        text, spans = session_text(ep, roles)
        chunks = list(splitter.iter_chunks(text))
        for c, span in zip(chunks, locate(text, chunks)):
            turns = covered(span, spans)
            out.append(Unit(f"{ep.id}:f{c.index}", c.text, [t[2] for t in turns], ep.id, ep.source, {"span": span}))
    return out


_SENTENCE_END = re.compile(r"""[.!?:;)\]"'”’*`]\s*$""")


def boundary_stats(text: str, spans: Sequence[tuple[int, int, str, str]], offsets: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """What a splitter's cuts do to a dialogue.

    * ``multi_speaker`` — chunks that contain text from both a user and an assistant turn;
    * ``multi_turn`` — chunks that touch more than one turn;
    * ``cut_inside_turn`` — chunk ends that fall strictly inside a turn's text (the turn continues
      in the next chunk);
    * ``cut_mid_sentence`` — of those, ends whose preceding text does not close a sentence.
    """
    multi_speaker = multi_turn = inside = mid_sentence = 0
    for s, e in offsets:
        ts = covered((s, e), spans)
        multi_turn += len(ts) > 1
        multi_speaker += len({t[3] for t in ts}) > 1
        for t in ts:
            if t[0] < e < t[1]:
                inside += 1
                if not _SENTENCE_END.search(text[max(s, e - 40) : e]):
                    mid_sentence += 1
    n = len(offsets)
    return {"chunks": n, "multi_speaker": multi_speaker, "multi_turn": multi_turn, "cut_inside_turn": inside, "cut_mid_sentence": mid_sentence}


# =============================================================================================
# Retrieval evaluation
# =============================================================================================


def rank(query: Sequence[float], matrix: Any, k: int) -> list[int]:
    """Indices of the ``k`` rows of ``matrix`` most cosine-similar to ``query``, best first."""
    import numpy as np

    q = np.asarray(query, dtype=float)
    m = np.asarray(matrix, dtype=float)
    sims = (m @ q) / (np.linalg.norm(m, axis=1) * np.linalg.norm(q) + 1e-12)
    order = np.argsort(-sims, kind="stable")
    return [int(i) for i in order[:k]]


def recall_rows(
    probe_id: str,
    ranked: Sequence[Unit],
    gold: Iterable[str],
    ks: Sequence[int],
    count_tokens: Callable[[str], int],
) -> list[dict[str, Any]]:
    """For one probe and one ranking: recall@k of the gold turns, any-hit@k and tokens returned at k.

    A gold turn counts as retrieved at k if any of the top-k chunks covers it. Tokens are the sum
    over the top-k chunks' texts, overlap included — what the context window would pay.
    """
    gold = set(gold)
    rows, seen, tokens = [], set(), 0
    for k_prev, k in zip([0, *ks[:-1]], ks):
        for u in ranked[k_prev:k]:
            seen.update(u.turn_ids)
            tokens += count_tokens(u.text)
        hit = len(gold & seen)
        rows.append({"probe": probe_id, "k": k, "recall": hit / len(gold) if gold else float("nan"),
                     "any_hit": float(hit > 0), "tokens": tokens})
    return rows


@contextlib.contextmanager
def capture_logs(name: str, level: int = logging.DEBUG) -> Iterator[list[logging.LogRecord]]:
    """Collect the log records a library emits (e.g. graphrag's retriever logs its Cypher at DEBUG)."""
    records: list[logging.LogRecord] = []

    class _H(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    logger = logging.getLogger(name)
    handler, old_level, old_propagate = _H(level), logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(old_level)
        logger.propagate = old_propagate


def filterable_properties(drv: Any, index_name: str) -> list[str]:
    """The properties a vector index can filter on inside ``SEARCH``, as Neo4j 2026.x reports them.

    Neo4j 2026.10 lists an index's filterable properties in ``SHOW VECTOR INDEXES``' ``properties``
    column, after the embedding property; ``options.indexConfig`` has no
    ``vector.filterable_properties`` key. graphrag 1.24's retrievers read only the latter, so they
    see none and never use ``SEARCH`` with a filter. Assigning this list to a retriever's
    ``_filterable_properties`` restores the in-index path.
    """
    records, _, _ = drv.execute_query(
        "SHOW VECTOR INDEXES YIELD name, properties, options WHERE name = $name RETURN properties, options",
        {"name": index_name},
    )
    if not records:
        raise KeyError(f"no vector index named {index_name!r}")
    row = records[0]
    declared = ((row["options"] or {}).get("indexConfig") or {}).get("vector.filterable_properties")
    return list(declared) if declared else list(row["properties"][1:])


# =============================================================================================
# Timings that survive a cached re-run
# =============================================================================================


class TimingLog:
    """Wall-clock timings of *live* work, kept on disk.

    A notebook re-run replays API calls from the cache, so a fresh timing would measure the cache.
    ``record(name, seconds, live)`` stores the timing only when the work was live, and returns the
    stored live timing if there is one. With no live reference stored, it returns this run's
    (cached) timing *without saving it*, and the result's ``live`` is False, so a caller can tell
    a live number from a cache replay. ``measured_this_run`` says whether the number is from now.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.data: dict[str, Any] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def record(self, name: str, seconds: float, live: bool, **extra: Any) -> dict[str, Any]:
        if live:
            self.data[name] = {"seconds": seconds, "live": True, **extra}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1))
        if name in self.data and self.data[name].get("live"):
            return {**self.data[name], "measured_this_run": live}
        return {"seconds": seconds, "live": False, **extra, "measured_this_run": True}


# =============================================================================================
# In-database embeddings (Neo4j GenAI plugin), cached and accounted
# =============================================================================================


def _key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class DbEmbedCache:
    """``ai.text.embed`` / ``ai.text.embedBatch`` results kept on disk.

    The GenAI plugin calls the provider from inside the database, so ``kgx.glm``'s cache and
    ledger never see the request. This class gives those calls the same two guarantees: a re-run
    replays the stored vectors (and the stored latency) instead of calling the provider again, and
    every live call appends an estimated-cost entry to the ledger, with tokens counted client-side
    by ``count_tokens``. The provider key travels as a query parameter and is never stored.
    """

    def __init__(self, path: Union[str, Path], *, offline: bool = False) -> None:
        self.path = Path(path)
        self.offline = offline
        self.data: dict[str, Any] = json.loads(self.path.read_text()) if self.path.exists() else {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data))

    def embed(
        self,
        run_query: Callable[[str, dict[str, Any]], list[dict[str, Any]]],
        texts: list[str],
        *,
        mode: str,
        model: str,
        token: Optional[str],
        count_tokens: Callable[[str], int],
        record: Optional[Callable[[str, int], None]] = None,
    ) -> dict[str, Any]:
        """Embed ``texts`` in the database. ``mode``: ``single`` (one ``ai.text.embed`` per text, one
        query each) or ``batch`` (one ``ai.text.embedBatch`` query). Returns vectors, per-call
        seconds and whether the result was live."""
        key = _key(mode, model, texts)
        if key in self.data:
            return {**self.data[key], "live": False}
        if self.offline or not token:
            raise RuntimeError("in-database embedding not cached and offline (or no provider key)")
        config = {"token": token, "model": model}
        vectors: list[list[float]] = []
        seconds: list[float] = []
        if mode == "single":
            try:
                for t in texts:
                    t0 = time.perf_counter()
                    rows = run_query("RETURN ai.text.embed($text, 'OpenAI', $config) AS vector", {"text": t, "config": config})
                    seconds.append(time.perf_counter() - t0)
                    vectors.append(_native(rows[0]["vector"]))
            except Exception:
                # the calls that completed were paid for: put them in the ledger before failing
                if record is not None and vectors:
                    record(model, sum(count_tokens(t) for t in texts[: len(vectors)]))
                raise
        elif mode == "batch":
            t0 = time.perf_counter()
            rows = run_query(
                "CALL ai.text.embedBatch($texts, 'OpenAI', $config) YIELD index, vector RETURN index, vector ORDER BY index",
                {"texts": texts, "config": config},
            )
            seconds.append(time.perf_counter() - t0)
            if len(rows) != len(texts):
                if record is not None:
                    record(model, sum(count_tokens(t) for t in texts))
                raise RuntimeError(f"ai.text.embedBatch returned {len(rows)} rows for {len(texts)} texts")
            vectors = [_native(r["vector"]) for r in rows]
        else:
            raise ValueError(f"mode must be 'single' or 'batch', not {mode!r}")
        n_tokens = sum(count_tokens(t) for t in texts)
        if record is not None:
            record(model, n_tokens)
        self.data[key] = {"vectors": vectors, "seconds": seconds, "tokens_estimated": n_tokens, "mode": mode}
        self._save()
        return {**self.data[key], "live": True}


def _native(v: Any) -> list[float]:
    """A driver ``Vector`` (or a plain list) as a list of floats."""
    if hasattr(v, "to_native"):
        v = v.to_native()
    return [float(x) for x in v]
