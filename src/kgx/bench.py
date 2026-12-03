"""Public agent-memory benchmarks, loaded once into ``output/bench/`` and returned as plain data.

Three benchmarks, chosen because together they cover every kind of memory the series measures:

==================  =====================================================  ==================
benchmark           what it brings                                         licence
==================  =====================================================  ==================
**BEAM**            user/assistant chat in timed sessions; 10 memory       data CC-BY-SA-4.0
                    abilities; rubric-judged probes with gold evidence
                    turn ids (``source_chat_ids``)
**DolphinBench**    a persona's user-message history; gold *facts* linked  Apache-2.0
                    to their source messages; tests that pass only if the
                    agent acts on remembered facts through app tools
**STATE-Bench**     agent trajectories with tool calls                     MIT
                    (``{name, arguments, result}``); the Agent Learning
                    Track scores reusable learnings on held-out tasks
==================  =====================================================  ==================

Nothing is vendored into git. BEAM and DolphinBench come from the Hugging Face Hub, STATE-Bench
and DolphinBench's harness from GitHub tarballs pinned to the commits below.

Sources: arXiv 2510.27246 (BEAM), arXiv 2609.24971 (DolphinBench),
github.com/microsoft/STATE-Bench (STATE-Bench).
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "output" / "bench"

BEAM_DATASET = "Mohammadta/BEAM"
DOLPHIN_DATASET = "mem0ai/dolphinbench"
STATE_BENCH_REPO = ("microsoft/STATE-Bench", "9f947e10e4be541535548e0b95651225afbafa1d")
DOLPHIN_REPO = ("mem0ai/dolphinbench", "81cb6f8405b40a9e76089cef650806a80af06ea2")

BEAM_ABILITIES = (
    "abstention",
    "contradiction_resolution",
    "event_ordering",
    "information_extraction",
    "instruction_following",
    "knowledge_update",
    "multi_session_reasoning",
    "preference_following",
    "summarization",
    "temporal_reasoning",
)


def approx_tokens(text: str) -> int:
    """Characters / 4: the estimate the research notes use; ``tokens()`` is the exact count."""
    return len(text) // 4


@lru_cache(maxsize=1)
def _encoding() -> Any:
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


def tokens(text: str) -> int:
    """Exact o200k token count (the GPT-5 family's tokenizer)."""
    return len(_encoding().encode(text))


def fetch_repo(repo: tuple[str, str], dest: Path | None = None) -> Path:
    """Download a GitHub repo at a pinned commit as a tarball; idempotent."""
    name, sha = repo
    dest = dest or BENCH / name.split("/")[1].lower()
    marker = dest / ".pinned_commit"
    if marker.exists() and marker.read_text().strip() == sha:
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    url = f"https://codeload.github.com/{name}/tar.gz/{sha}"
    subprocess.run(f"curl -sfL {url} | tar xz -C {dest} --strip-components=1", shell=True, check=True)
    marker.write_text(sha)
    return dest


# =============================================================================================
# BEAM
# =============================================================================================


@dataclass
class Turn:
    id: int
    session: int
    role: str
    content: str
    time_anchor: str | None = None  # set on the session-opening user turn
    question_type: str | None = None
    ts: datetime | None = None  # the session's anchor date, carried onto every turn

    @property
    def speaker(self) -> str:
        return "User" if self.role == "user" else "Assistant"


@dataclass
class Probe:
    ability: str
    index: int
    question: str
    answer: str
    rubric: list[str]
    evidence: list[int]  # every turn id named in source_chat_ids, flattened
    raw: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.ability}#{self.index}"


@dataclass
class BeamConversation:
    id: str
    title: str
    category: str
    sessions: list[list[Turn]]
    probes: list[Probe]
    user_profile: dict[str, Any] = field(repr=False, default_factory=dict)

    @property
    def turns(self) -> list[Turn]:
        return [t for s in self.sessions for t in s]

    def turn(self, turn_id: int) -> Turn:
        return self._index[turn_id]

    @property
    def _index(self) -> dict[int, Turn]:
        return {t.id: t for t in self.turns}

    def session_dates(self) -> list[date | None]:
        return [s[0].ts.date() if s and s[0].ts else None for s in self.sessions]

    def text(self, turns: Iterable[Turn] | None = None) -> str:
        return "\n".join(f"{t.speaker}: {t.content}" for t in (turns or self.turns))

    def summary(self) -> dict[str, Any]:
        text = self.text()
        return {
            "id": self.id,
            "title": self.title,
            "sessions": len(self.sessions),
            "turns": len(self.turns),
            "tokens": tokens(text),
            "first": str(self.session_dates()[0]),
            "last": str(self.session_dates()[-1]),
            "probes": len(self.probes),
        }


def _parse_anchor(anchor: str | None) -> datetime | None:
    if not anchor:
        return None
    for fmt in ("%B-%d-%Y", "%b-%d-%Y", "%B %d, %Y"):
        try:
            return datetime.strptime(anchor, fmt)
        except ValueError:
            pass
    return None


def _flatten_ids(value: Any) -> list[int]:
    if isinstance(value, dict):
        return [i for v in value.values() for i in _flatten_ids(v)]
    if isinstance(value, (list, tuple)):
        return [i for v in value for i in _flatten_ids(v)]
    if isinstance(value, int):
        return [value]
    if isinstance(value, str) and value.strip().isdigit():
        return [int(value)]
    return []


_ANSWER_KEYS = ("answer", "ideal_answer", "ideal_response", "ideal_summary", "expected_compliance")


def _probe(ability: str, index: int, raw: dict[str, Any]) -> Probe:
    answer = next((str(raw[k]) for k in _ANSWER_KEYS if raw.get(k)), "")
    if not answer and ability == "event_ordering":
        answer = "; ".join(map(str, raw.get("ordering_tested") or raw.get("ordered_events") or []))
    if not answer and ability == "preference_following":
        answer = str(raw.get("preference_being_tested", ""))
    return Probe(
        ability=ability,
        index=index,
        question=str(raw.get("question", "")),
        answer=answer,
        rubric=[str(r) for r in raw.get("rubric") or []],
        evidence=sorted(set(_flatten_ids(raw.get("source_chat_ids")))),
        raw=raw,
    )


def _beam_row(row: dict[str, Any]) -> BeamConversation:
    sessions: list[list[Turn]] = []
    for s_idx, session in enumerate(row["chat"]):
        anchor = next((t.get("time_anchor") for t in session if t.get("time_anchor")), None)
        ts = _parse_anchor(anchor)
        sessions.append(
            [
                Turn(
                    id=int(t["id"]),
                    session=s_idx,
                    role=t["role"],
                    content=t["content"],
                    time_anchor=t.get("time_anchor"),
                    question_type=t.get("question_type"),
                    ts=ts,
                )
                for t in session
            ]
        )
    raw_probes = row["probing_questions"]
    if isinstance(raw_probes, str):
        raw_probes = ast.literal_eval(raw_probes)
    probes = [_probe(ability, i, p) for ability, items in raw_probes.items() for i, p in enumerate(items)]
    seed = row.get("conversation_seed") or {}
    return BeamConversation(
        id=str(row["conversation_id"]),
        title=seed.get("title", ""),
        category=seed.get("category", ""),
        sessions=sessions,
        probes=probes,
        user_profile=row.get("user_profile") or {},
    )


@lru_cache(maxsize=4)
def _beam_split(split: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(BEAM_DATASET, split=split, cache_dir=str(BENCH / "hf"))
    return [dict(r) for r in ds]


def beam(split: str = "100K") -> list[BeamConversation]:
    """Every BEAM conversation in a split (``100K`` has 20, ``500K`` 35, ``1M`` 35)."""
    return [_beam_row(r) for r in _beam_split(split)]


def beam_conversation(conversation_id: str | int, split: str = "100K") -> BeamConversation:
    for r in _beam_split(split):
        if str(r["conversation_id"]) == str(conversation_id):
            return _beam_row(r)
    raise KeyError(f"no BEAM conversation {conversation_id!r} in split {split}")


#: The four BEAM conversations the series uses (100K split). 15 and 16 were picked in the
#: research pass: 15 (sneakers) has a clean knowledge update (turn 34 → 56) and contradiction
#: (14 vs 60); 16 (personal finance) spans a year of session dates.
BEAM_SERIES = ("15", "16")


# =============================================================================================
# DolphinBench
# =============================================================================================


@dataclass
class DolphinMessage:
    persona: str
    id: str
    ts: datetime
    content: str


@dataclass
class DolphinFact:
    persona: str
    id: int
    statement: str
    sources: list[str]
    related: list[str]


@dataclass
class DolphinTest:
    persona: str
    id: str
    date: str
    request: str
    required_facts: list[int]
    expected_tools: list[str]
    grading: dict[str, Any] = field(repr=False)
    app_state: dict[str, Any] = field(repr=False, default_factory=dict)


@lru_cache(maxsize=4)
def _dolphin(config: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    split = "test" if config == "tests" else "train"
    ds = load_dataset(DOLPHIN_DATASET, config, split=split, cache_dir=str(BENCH / "hf"))
    return [dict(r) for r in ds]


def _loads(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) and value[:1] in "[{" else value


def dolphin_messages(persona: str = "alex", limit: int | None = None) -> list[DolphinMessage]:
    rows = [r for r in _dolphin("messages") if r["persona"] == persona]
    rows.sort(key=lambda r: r["message_id"])
    out = [DolphinMessage(persona, r["message_id"], datetime.fromisoformat(r["date"]), r["content"]) for r in rows]
    return out[:limit] if limit else out


def dolphin_facts(persona: str = "alex") -> list[DolphinFact]:
    return [
        DolphinFact(
            persona,
            int(r["fact_id"]),
            r["statement"],
            list(r.get("source_message_ids") or []),
            list(r.get("related_message_ids") or []),
        )
        for r in _dolphin("facts")
        if r["persona"] == persona
    ]


def dolphin_tests(persona: str = "alex") -> list[DolphinTest]:
    return [
        DolphinTest(
            persona,
            r["test_id"],
            r["date"],
            r["request"],
            [int(x) for x in r.get("required_fact_ids") or []],
            list(r.get("expected_tools") or []),
            _loads(r.get("grading")) or {},
            _loads(r.get("app_state")) or {},
        )
        for r in _dolphin("tests")
        if r["persona"] == persona
    ]


def dolphin_slice(persona: str = "alex", n_messages: int = 300) -> dict[str, Any]:
    """The first ``n_messages`` of a persona, with the facts and tests answerable from them.

    A test is in the slice when every source and related message of every fact it requires is
    among the first ``n_messages``. Later messages can still supersede a fact — that is a
    property of the slice the notebooks report, not something this filter hides.
    """
    messages = dolphin_messages(persona, n_messages)
    ids = {m.id for m in messages}
    facts = [f for f in dolphin_facts(persona) if f.sources and set(f.sources) | set(f.related) <= ids]
    fact_ids = {f.id for f in facts}
    tests = [t for t in dolphin_tests(persona) if t.required_facts and set(t.required_facts) <= fact_ids]
    return {"messages": messages, "facts": facts, "tests": tests}


def dolphin_repo() -> Path:
    """DolphinBench's harness, graders and mock MCP apps at the pinned commit."""
    return fetch_repo(DOLPHIN_REPO, BENCH / "dolphinbench")


# =============================================================================================
# STATE-Bench
# =============================================================================================

STATE_DOMAINS = ("travel", "customer_support", "shopping_assistant")


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: Any


@dataclass
class TrajectoryMessage:
    index: int
    role: str
    content: str
    tool_calls: list[ToolCall]


@dataclass
class Trajectory:
    domain: str
    task_id: str
    messages: list[TrajectoryMessage]

    @property
    def user_id(self) -> str | None:
        system = next((m.content for m in self.messages if m.role == "system"), "")
        match = re.search(r"\b(user_\d+|cust_\d+|customer_\d+)\b", system)
        return match.group(1) if match else None

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [c for m in self.messages for c in m.tool_calls]

    @property
    def scenario(self) -> str:
        """``1-cancel_economy_domestic`` → ``cancel economy domestic``."""
        return self.task_id.split("-", 1)[-1].replace("_", " ")


def state_bench_repo() -> Path:
    return fetch_repo(STATE_BENCH_REPO, BENCH / "state-bench")


def state_bench_trajectories(domain: str = "travel") -> list[Trajectory]:
    """The Agent Learning Track's 100 train trajectories for a domain."""
    root = state_bench_repo() / "datasets" / "train_task_trajectories" / domain
    out = []
    for path in sorted(root.glob("*.json"), key=lambda p: int(p.stem.split("-", 1)[0])):
        data = json.loads(path.read_text())
        msgs = [
            TrajectoryMessage(
                i,
                m["role"],
                m.get("content") or "",
                [ToolCall(c["name"], c.get("arguments") or {}, c.get("result")) for c in m.get("tool_calls") or []],
            )
            for i, m in enumerate(data["conversation"])
        ]
        out.append(Trajectory(domain, path.stem, msgs))
    return out


def state_bench_split(domain: str = "travel") -> dict[str, list[str]]:
    return json.loads((state_bench_repo() / "state_bench" / "domains" / domain / "splits" / "train_test.json").read_text())


def state_bench_task(domain: str, task_id: str) -> dict[str, Any]:
    root = state_bench_repo() / "state_bench" / "domains" / domain / "tasks"
    return json.loads((root / f"{task_id}.json").read_text())
