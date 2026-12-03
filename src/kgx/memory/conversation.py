"""Benchmark data as conversations: one shape for BEAM, DolphinBench and STATE-Bench.

An :class:`Episode` is what the memory system ingests in one go — a BEAM session, a day of a
DolphinBench persona's messages, a STATE-Bench trajectory. An :class:`Utterance` is one turn,
with a stable id (``beam15:t62``) that becomes the ``Message`` node's id, so ingestion is
idempotent and every memory can point back at the exact turn that evidences it.

Two ways into graphrag's lexical graph, both here:

* :func:`episode_chunks` builds ``TextChunks`` directly — one chunk per turn, ids and metadata
  set — which is what the series uses.
* :class:`TurnSplitter` is a real ``TextSplitter``: it parses the rendered transcript
  (:func:`render`) back into per-turn chunks, for pipelines that start from text
  (``SimpleKGPipeline``, ``PipelineRunner`` configs; notebook 24).
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from neo4j_graphrag.components.text_splitters.base import TextSplitter
from neo4j_graphrag.components.types import DocumentInfo, TextChunk, TextChunks

from kgx import bench


@dataclass
class ToolUse:
    name: str
    arguments: dict[str, Any]
    result: Any


@dataclass
class Utterance:
    id: str
    role: str  # user | assistant | system
    text: str
    ts: datetime | None = None
    tool_uses: list[ToolUse] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def local_id(self) -> str:
        """``beam15:t62`` → ``t62``: the short id shown to the LLM."""
        return self.id.rsplit(":", 1)[-1]


@dataclass
class Episode:
    id: str
    source: str  # the partition: beam:15, dolphin:alex, state:travel
    user_id: str
    utterances: list[Utterance]
    title: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def started_at(self) -> datetime | None:
        return next((u.ts for u in self.utterances if u.ts), None)

    def document_info(self) -> DocumentInfo:
        """The ``Session`` node, as graphrag's lexical graph builder wants it."""
        meta = {"id": self.id, "source": self.source, "user_id": self.user_id, "title": self.title}
        if self.started_at:
            meta["started_at"] = self.started_at.isoformat()
        return DocumentInfo(path=self.id, metadata=meta, uid=self.id)


# ---------------------------------------------------------------------------------------------
# Benchmarks → episodes
# ---------------------------------------------------------------------------------------------


def _ns(ns: str | None, value: str) -> str:
    return f"{ns}/{value}" if ns else value


def beam_episodes(conv: bench.BeamConversation, user_id: str | None = None, *, ns: str | None = None) -> list[Episode]:
    """One episode per BEAM session. The session's anchor date is stamped on each turn.

    ``ns`` namespaces every id, the partition and the user (``nb19/beam15:t62``, source
    ``nb19/beam:15``, user ``nb19/beam-user-15``) so a notebook can build its own copy without
    colliding with the canonical graph's unique ids or hanging its memories off the canonical user.
    """
    source = _ns(ns, f"beam:{conv.id}")
    user_id = user_id or _ns(ns, f"beam-user-{conv.id}")
    episodes = []
    for s_idx, session in enumerate(conv.sessions):
        utterances = [
            Utterance(
                id=_ns(ns, f"beam{conv.id}:t{t.id}"),
                role=t.role,
                text=t.content,
                ts=t.ts,
                meta={"turn": t.id, "question_type": t.question_type},
            )
            for t in session
        ]
        episodes.append(Episode(_ns(ns, f"beam{conv.id}:s{s_idx}"), source, user_id, utterances, conv.title, {"session": s_idx}))
    return episodes


def dolphin_episodes(messages: list[bench.DolphinMessage], *, by: str = "day", ns: str | None = None) -> list[Episode]:
    """DolphinBench history as episodes. The released history is user messages only.

    ``by="day"`` groups a persona's messages per calendar day (one session per day);
    ``by="message"`` makes each message its own episode, which is how DolphinBench's protocol
    ingests them (a fresh conversation per message).
    """
    if not messages:
        return []
    persona = messages[0].persona
    source, user_id = _ns(ns, f"dolphin:{persona}"), _ns(ns, f"dolphin-{persona}")
    groups: dict[str, list[bench.DolphinMessage]] = defaultdict(list)
    for m in messages:
        groups[m.ts.date().isoformat() if by == "day" else m.id].append(m)
    episodes = []
    for key in sorted(groups):
        ms = groups[key]
        utterances = [Utterance(_ns(ns, f"dolphin-{persona}:m{m.id}"), "user", m.content, m.ts, meta={"message_id": m.id}) for m in ms]
        episodes.append(Episode(_ns(ns, f"dolphin-{persona}:{key}"), source, user_id, utterances, f"{persona} {key}"))
    return episodes


def state_bench_episode(traj: bench.Trajectory, *, ns: str | None = None) -> Episode:
    """A STATE-Bench trajectory: system prompt, user and assistant turns, and the tool calls."""
    source = _ns(ns, f"state:{traj.domain}")
    utterances = []
    for m in traj.messages:
        if m.role == "system":
            continue
        utterances.append(
            Utterance(
                id=_ns(ns, f"state-{traj.domain}-{traj.task_id}:m{m.index}"),
                role=m.role,
                text=m.content,
                tool_uses=[ToolUse(c.name, c.arguments, c.result) for c in m.tool_calls],
                meta={"task_id": traj.task_id},
            )
        )
    return Episode(_ns(ns, f"state-{traj.domain}:{traj.task_id}"), source, _ns(ns, traj.user_id or "unknown"), utterances, traj.scenario,
                   {"task_id": traj.task_id, "domain": traj.domain})


# ---------------------------------------------------------------------------------------------
# Episodes → graphrag TextChunks
# ---------------------------------------------------------------------------------------------


def _chunk_meta(ep: Episode, u: Utterance, position: int) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "id": u.id,
        "role": u.role,
        "session": ep.id,
        "source": ep.source,
        "user_id": ep.user_id,
        "position": position,
    }
    if u.ts:
        meta["ts"] = u.ts.isoformat()
    if u.tool_uses:
        meta["tools"] = [t.name for t in u.tool_uses]
    return meta


def episode_chunks(ep: Episode, *, roles: tuple[str, ...] = ("user", "assistant")) -> TextChunks:
    """One ``TextChunk`` per turn, ``uid`` = the turn id, turn facts as metadata.

    The metadata lands as properties on the ``Message`` node (graphrag's lexical graph builder
    copies ``chunk.metadata`` onto the chunk node), which is what lets a retriever filter on
    ``user_id``, ``role`` or ``session`` and lets a memory cite its turn.
    """
    chunks = []
    for i, u in enumerate(x for x in ep.utterances if x.role in roles):
        chunks.append(TextChunk(text=u.text, index=i, metadata=_chunk_meta(ep, u, i), uid=u.id))
    return TextChunks(chunks=chunks)


#: ``[t62|user|2024-04-02T00:00:00] text…``: one header per turn in a rendered transcript.
HEADER = re.compile(r"^\[(?P<id>[^\]|]+)\|(?P<role>\w+)\|(?P<ts>[^\]]*)\] ?", re.M)


def render(ep: Episode, *, max_chars: int | None = None) -> str:
    """The episode as one text: a header line per turn. :class:`TurnSplitter` inverts it."""
    lines = []
    for u in ep.utterances:
        text = u.text if max_chars is None or len(u.text) <= max_chars else u.text[:max_chars] + " […]"
        lines.append(f"[{u.id}|{u.role}|{u.ts.isoformat() if u.ts else ''}] {text}")
    return "\n".join(lines)


class TurnSplitter(TextSplitter):
    """A graphrag ``TextSplitter`` that splits a rendered transcript into one chunk per turn.

    ``FixedSizeSplitter`` cuts by characters and will happily end a chunk mid-sentence and
    start the next inside someone else's turn; for conversation memory the turn is the unit of
    evidence. ``window`` > 1 groups consecutive turns into one chunk (with ``stride``) — the
    knob notebook 19 measures.
    """

    def __init__(self, window: int = 1, stride: int | None = None, roles: tuple[str, ...] = ("user", "assistant")) -> None:
        self.window = window
        self.stride = stride or window
        self.roles = roles

    def _turns(self, text: str) -> list[dict[str, str]]:
        heads = list(HEADER.finditer(text))
        turns = []
        for h, nxt in zip(heads, heads[1:] + [None]):
            body = text[h.end() : nxt.start() if nxt else len(text)].rstrip("\n")
            turns.append({"id": h["id"], "role": h["role"], "ts": h["ts"], "text": body})
        return [t for t in turns if t["role"] in self.roles]

    def iter_chunks(self, text: str) -> Iterator[TextChunk]:
        turns = self._turns(text)
        for index, start in enumerate(range(0, len(turns), self.stride)):
            group = turns[start : start + self.window]
            if not group:
                break
            if self.window == 1:
                t = group[0]
                meta = {"id": t["id"], "role": t["role"], **({"ts": t["ts"]} if t["ts"] else {})}
                yield TextChunk(text=t["text"], index=index, metadata=meta, uid=t["id"])
            else:
                body = "\n".join(f"{t['role'].capitalize()}: {t['text']}" for t in group)
                meta = {"id": f"{group[0]['id']}..{group[-1]['id']}", "turn_ids": [t["id"] for t in group]}
                if group[0]["ts"]:
                    meta["ts"] = group[0]["ts"]
                yield TextChunk(text=body, index=index, metadata=meta, uid=meta["id"])
            if start + self.window >= len(turns):
                break
