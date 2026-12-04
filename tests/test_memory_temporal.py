"""kgx.memory.temporal: ordering, candidates, the judge, decision planning, gold. No network, no DB."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from kgx.memory import temporal as T
from kgx.memory.temporal import Decision, Mem


def mem(i: str, turn: int, statement: str, *, aspect: str = "", value: str = "", day: str = "2024-03-12",
        valid_from: str | None = None, entities: list[str] | None = None, current: bool = True, kind: str = "fact") -> Mem:
    ev = [f"beam15:t{turn}"]
    return Mem(id=i, key=T.memory_key(ev, statement), statement=statement, kind=kind, aspect=aspect, value=value,
               valid_from=day if valid_from is None else valid_from, observed_at=day, current=current, evidence=ev,
               session="beam15:s0", ts=f"{day}T00:00:00", position=turn, entities=entities or [])


@pytest.fixture
def mems() -> list[Mem]:
    return [
        mem("a", 34, "The user plans to visit Foot Locker at 3 PM.", aspect="Foot Locker visit time", value="3 PM", entities=["fl"]),
        mem("b", 56, "The user plans to be free at 4 PM for the Foot Locker visit.", aspect="foot-locker visit time", value="4 PM", entities=["fl"]),
        mem("c", 56, "The user likes black sneakers.", aspect="sneaker colour", value="black"),
        mem("d", 186, "The user's annual sneaker budget is $600.", aspect="annual sneaker budget", value="$600", day="2024-06-20"),
        mem("e", 212, "The user's sneaker budget is $650.", aspect="sneaker budget", value="$650", day="2024-06-20"),
    ]


# ---------------------------------------------------------------------------------------------
# Keys and order
# ---------------------------------------------------------------------------------------------


def test_memory_key_is_namespace_free():
    assert T.memory_key(["nb23/beam15:t62", "nb23/beam15:t64"], "S.") == T.memory_key(["beam15:t62"], "S.") == "beam15:t62|S."
    assert T.strip_ns("nb23/dolphin-alex:m000012") == "dolphin-alex:m000012"
    assert T.strip_ns("beam15:t1") == "beam15:t1"


def test_order_and_simultaneity(mems):
    a, b, c = mems[0], mems[1], mems[2]
    assert a.before(b) and not b.before(a)
    assert not b.before(c) and not c.before(b)  # one turn: simultaneous, never superseding each other
    # ties inside one turn break on the key, so the order is total and deterministic
    assert [m.id for m in sorted(reversed(mems), key=lambda m: m.order)] == ["a", "c", "b", "d", "e"]


def test_normalise_aspect():
    assert T.normalise_aspect("Foot-Locker_visit  Time!") == "foot locker visit time"


# ---------------------------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------------------------


def test_exact_aspect_only_earlier_and_normalised(mems):
    c = T.exact_aspect(mems)
    assert c == {"b": {"a": 1.0}}  # "foot-locker visit time" == "Foot Locker visit time"; d/e differ


def test_fuzzy_aspect_finds_reworded_keys(mems):
    c = T.fuzzy_aspect(mems, cutoff=0.8)
    assert "a" in c["b"] and "d" in c["e"]
    assert all(old != new for new, olds in c.items() for old in olds)
    assert "c" not in c.get("e", {})


def test_shared_entity_and_hub_cap(mems):
    assert T.shared_entity(mems) == {"b": {"a": 1.0}}
    many = mems + [mem(f"x{i}", 300 + i, "x", entities=["fl"]) for i in range(5)]
    assert T.shared_entity(many, max_degree=3) == {}


def test_exact_cosines_respect_order_and_k(mems):
    emb = {"a": [1.0, 0.0], "b": [0.9, 0.1], "c": [0.0, 1.0], "d": [0.7, 0.7], "e": [0.6, 0.8]}
    c = T.exact_cosines(mems, emb, k=1)
    assert "a" not in c                      # nothing before the first memory
    assert c["b"] == pytest.approx({"a": c["b"]["a"]}) and "c" not in c["b"]  # c is simultaneous with b
    assert list(c["e"]) == ["d"]


def test_union_cap_ranks_by_score_then_votes():
    vec = {"n": {"o1": 0.9, "o2": 0.5}}
    fz = {"n": {"o3": 0.95, "o2": 0.8}}
    u = T.union(vec, fz, cap=2, rank=vec)
    assert list(u["n"]) == ["o1", "o2"]
    assert T.union(vec, fz)["n"]["o2"] == 2.0
    assert T.pair_set(u) == {("n", "o1"), ("n", "o2")}


def test_candidate_recall():
    pairs = [{"new": ["n1"], "old": ["o1", "o9"]}, {"new": ["n2"], "old": ["o2"]}]
    assert T.candidate_recall(pairs, {"n1": {"o9": 1.0}}) == 0.5
    assert T.candidate_recall([], {}) != T.candidate_recall([], {})  # nan


# ---------------------------------------------------------------------------------------------
# Planning the writes
# ---------------------------------------------------------------------------------------------


def test_end_of_validity_prefers_a_later_valid_from():
    old = mem("o", 1, "x", valid_from="2024-09-01")
    assert T.end_of_validity(old, mem("n", 2, "y", day="2024-12-05", valid_from="2024-09-15")) == "2024-09-15"
    # an earlier or malformed valid_from falls back to when the agent learned it
    assert T.end_of_validity(old, mem("n", 2, "y", day="2024-12-05", valid_from="2024-08-01")) == "2024-12-05"
    assert T.end_of_validity(old, mem("n", 2, "y", day="2024-12-05", valid_from="2024")) == "2024-12-05"


def test_plan_updates_supersedes_once_in_order(mems):
    decisions = [Decision("e", "d", "supersedes", "m"), Decision("b", "a", "supersedes", "m"),
                 Decision("e", "a", "supersedes", "m"), Decision("e", "d", "supersedes", "m")]
    edges, updates = T.plan_updates(mems, decisions)
    assert [(e["new"], e["old"]) for e in edges] == [("b", "a"), ("e", "a"), ("e", "d")]  # ordered, deduplicated
    assert [u["id"] for u in updates] == ["a", "d"]  # a is closed by b (first), not again by e
    assert updates[0]["superseded_by"] == mems[1].key and updates[0]["superseded_at"] == "2024-03-12"


def test_plan_updates_contradiction_keeps_both_current(mems):
    edges, updates = T.plan_updates(mems, [Decision("e", "d", "contradicts", "m"), Decision("e", "d", "reinforces", "m")])
    assert {e["type"] for e in edges} == {"CONTRADICTS", "REINFORCES"} and updates == []


def test_plan_updates_ignores_unrelated_and_backwards_pairs(mems):
    edges, updates = T.plan_updates(mems, [Decision("a", "b", "supersedes", "m"), Decision("b", "c", "supersedes", "m"),
                                           Decision("e", "d", "unrelated", "m")])
    assert edges == [] and updates == []


def test_latest_wins_threshold():
    d = T.latest_wins([], {"n": {"o1": 0.9, "o2": 0.6}}, threshold=0.8)
    assert [(x.new, x.old, x.relation) for x in d] == [("n", "o1", "supersedes")]
    assert len(T.latest_wins([], {"n": {"o1": 0.9, "o2": 0.6}})) == 2


# ---------------------------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------------------------


class FakeLLM:
    model_name = "gpt-5.4-mini-2026-03-17"

    def __init__(self, content: str | Exception) -> None:
        self.content = content
        self.calls: list = []

    async def ainvoke(self, messages, response_format=None):
        self.calls.append((messages, response_format))
        if isinstance(self.content, Exception):
            raise self.content
        return SimpleNamespace(content=self.content,
                               usage=SimpleNamespace(model_dump=lambda: {"request_tokens": 800, "response_tokens": 40}))


def test_render_memory_shows_dates_and_aspect():
    m = mem("n", 204, "Budget is $550 from Sept 15.", aspect="grocery budget", value="$550", day="2024-09-02", valid_from="2024-09-15")
    r = T.render_memory(m)
    assert "said 2024-09-02" in r and "valid from 2024-09-15" in r and "[grocery budget = $550]" in r


def test_judge_maps_keys_back_and_defaults_to_unrelated(mems):
    content = json.dumps({"relations": [{"candidate": "E1", "relation": "supersedes", "reason": "3 PM to 4 PM"},
                                        {"candidate": "[E7]", "relation": "reinforces", "reason": "out of range"}]})
    llm = FakeLLM(content)
    rel, usage = asyncio.run(T.judge(llm, mems[1], [mems[0]]))
    assert rel == {"a": ("supersedes", "3 PM to 4 PM")} and usage["request_tokens"] == 800
    msgs, fmt = llm.calls[0]
    assert fmt is T.Judgment and "[E1]" in msgs[1]["content"] and "NEW MEMORY" in msgs[1]["content"]
    assert T.usage_usd(llm.model_name, usage) == pytest.approx((800 * 0.75 + 40 * 4.5) / 1e6)


def test_judge_failure_relates_nothing(mems):
    rel, usage = asyncio.run(T.judge(FakeLLM(RuntimeError("boom")), mems[1], [mems[0]]))
    assert rel == {} and "boom" in usage["error"]
    assert asyncio.run(T.judge(FakeLLM("{}"), mems[1], [])) == ({}, {})


def test_resolver_is_a_graphrag_component():
    from neo4j_graphrag.components.base import Component

    assert issubclass(T.SupersessionResolver, Component)
    assert set(T.SupersessionResolver.component_inputs) == {"source", "memory_ids"}
    assert "supersedes" in T.SupersessionResolver.component_outputs
    r = T.SupersessionResolver(driver=None, llm=FakeLLM("{}"))
    assert r.method == "llm:gpt-5.4-mini-2026-03-17"
    assert T.SupersessionResolver(driver=None, threshold=0.8).method == "latest-wins:cos>=0.8"


def test_judge_all_records_pairs_and_cost(mems):
    content = json.dumps({"relations": [{"candidate": "E1", "relation": "supersedes", "reason": "r"}]})
    r = T.SupersessionResolver(driver=None, llm=FakeLLM(content))
    by_id = {m.id: m for m in mems}
    out = asyncio.run(r._judge_all(by_id, {"e": {"d": 0.9, "a": 0.2}}))
    # candidates are shown in conversation order: E1 = a (t34), E2 = d (t186)
    assert [(d.new, d.old, d.relation) for d in out] == [("e", "a", "supersedes")]
    assert {p["old"]: p["relation"] for p in r.pairs} == {"a": "supersedes", "d": "unrelated"}
    assert r.usage["calls"] == 1 and r.usage["usd"] > 0


# ---------------------------------------------------------------------------------------------
# Gold
# ---------------------------------------------------------------------------------------------


def test_gold_file_is_consistent():
    g = T.load_gold()
    assert g["how_labelled"] and {"chains", "contradictions", "negatives", "defects"} <= set(g)
    ids = [x["id"] for k in ("chains", "contradictions", "negatives") for x in g[k]]
    assert len(ids) == len(set(ids))
    for c in g["chains"]:
        assert len(c["states"]) >= 2 and all(c["states"])
        for state in c["states"]:
            for ref in state:
                assert set(ref) == {"turn", "statement"} and ":" in ref["turn"]
    assert sum(c["ku_probe"] for c in g["chains"]) == 7
    assert any(not x["genuine"] for x in g["contradictions"])
    assert all(n["relation"] in ("reinforces", "refines", "unrelated", "contradicts") for n in g["negatives"])


def test_resolve_ref_and_gold_pairs(mems):
    gold = {"chains": [{"id": "c", "partition": "p", "states": [[{"turn": "beam15:t186", "statement": mems[3].statement}],
                                                                  [{"turn": "beam15:t212", "statement": mems[4].statement}]]}],
            "contradictions": [{"id": "x", "partition": "p", "genuine": True, "first": [{"turn": "beam15:t34", "statement": mems[0].statement}],
                                "second": [{"turn": "beam15:t56", "statement": mems[1].statement}]},
                               {"id": "y", "partition": "p", "genuine": False, "first": [], "second": []}]}
    pairs = T.gold_pairs(gold, {"p": mems})
    assert [(p["id"], p["old"], p["new"]) for p in pairs] == [("c#1", ["d"], ["e"]), ("x", ["a"], ["b"])]
    with pytest.raises(KeyError):
        T._group(mems, [{"turn": "beam15:t1", "statement": "nope"}])


def test_exact_cosines_current_only_and_key_ties(mems):
    emb = {m.id: [1.0, 0.0] for m in mems}  # all tied: order falls back to the memory key
    mems[0].current = False
    c = T.exact_cosines(mems, emb, k=2, current_only=True)
    assert "a" not in c.get("b", {})
    assert list(c["e"]) == sorted(["b", "c", "d"], key=lambda i: {m.id: m.key for m in mems}[i])[:2]


def test_verifier_downgrades_or_drops_supersessions(mems):
    by_id = {m.id: m for m in mems}

    class Seq(FakeLLM):
        def __init__(self, answers):
            super().__init__("{}")
            self.answers = list(answers)

        async def ainvoke(self, messages, response_format=None):
            self.calls.append((messages, response_format))
            return SimpleNamespace(content=self.answers.pop(0), usage=None)

    v = lambda rel, attr="": json.dumps({"attribute": attr, "old_value": "", "new_value": "", "relation": rel})  # noqa: E731
    r = T.SupersessionResolver(driver=None, llm=FakeLLM("{}"), verifier=Seq([v("supersedes", "budget"), v("refines"), v("unrelated")]))
    assert r.method.endswith("+verify:gpt-5.4-mini-2026-03-17")
    ds = [Decision("e", "d", "supersedes", "m"), Decision("b", "a", "supersedes", "m"),
          Decision("e", "a", "supersedes", "m"), Decision("e", "c", "contradicts", "m")]
    out = asyncio.run(r._verify_all(by_id, ds))
    assert [(d.new, d.old, d.relation) for d in out] == [("e", "d", "supersedes"), ("b", "a", "refines"), ("e", "c", "contradicts")]
    assert len(r.verified) == 3 and r.verifier.calls[0][1] is T.Verification


def test_verifier_failure_is_retried_not_guessed(mems):
    r = T.SupersessionResolver(driver=None, llm=FakeLLM("{}"), verifier=FakeLLM(RuntimeError("down")))
    out = asyncio.run(r._verify_all({m.id: m for m in mems}, [Decision("e", "d", "supersedes", "m")]))
    assert out == [] and r.usage["errors"] == 1 and r.errored == {"e"}


def test_judge_failure_marks_the_memory_errored(mems):
    r = T.SupersessionResolver(driver=None, llm=FakeLLM(RuntimeError("boom")))
    out = asyncio.run(r._judge_all({m.id: m for m in mems}, {"e": {"d": 0.9}}))
    assert out == [] and r.errored == {"e"} and r.pairs == []


def test_cache_miss_propagates_from_judge_and_verifier(mems):
    from kgx import glm

    with pytest.raises(glm.CacheMiss):
        asyncio.run(T.judge(FakeLLM(glm.CacheMiss("offline")), mems[1], [mems[0]]))
    wrapped = RuntimeError("wrapped")
    wrapped.__cause__ = glm.CacheMiss("offline")
    with pytest.raises(RuntimeError):
        asyncio.run(T.verify_supersession(FakeLLM(wrapped), mems[0], mems[1]))


# ---------------------------------------------------------------------------------------------
# run(), ensure_temporal, reset, score — against fakes
# ---------------------------------------------------------------------------------------------


class FakeDriver:
    def __init__(self):
        self.queries: list[tuple[str, dict]] = []

    def execute_query(self, q, params=None, **kw):
        self.queries.append((q, {**(params or {}), **kw}))
        return [], None, None


def _session_mems():
    a = mem("a", 1, "Budget is $100.", aspect="budget")
    b = mem("b", 3, "Budget is $120.", aspect="budget")
    c = mem("c", 5, "Budget is $150.", aspect="budget")
    a.session = b.session = "s0"
    c.session = "s1"
    c.ts = "2024-03-13T00:00:00"
    return [c, b, a]  # deliberately out of order


def test_run_walks_sessions_in_order_and_leaves_errored_memories_unstamped(monkeypatch):
    ms = _session_mems()
    monkeypatch.setattr(T, "read_memories", lambda drv, src: sorted(ms, key=lambda m: m.order))
    monkeypatch.setattr(T, "user_of", lambda drv, src: "u")
    applied = []
    monkeypatch.setattr(T, "apply_decisions", lambda drv, src, mm, ds: applied.append([(d.new, d.old) for d in ds]) or {"closed": len(ds)})

    class Judge(FakeLLM):
        async def ainvoke(self, messages, response_format=None):
            if "$150" in messages[1]["content"].split("NEW MEMORY")[1]:
                raise RuntimeError("rate limited")
            return SimpleNamespace(content=json.dumps({"relations": [{"candidate": "E1", "relation": "supersedes", "reason": "r"}]}),
                                   usage=None)

    drv = FakeDriver()
    r = T.SupersessionResolver(drv, Judge("{}"), fuzzy_cutoff=0.8)
    monkeypatch.setattr(r, "neighbours", lambda src, mm, new, uid: {})
    stats = asyncio.run(r.run("p"))
    assert applied == [[("b", "a")], []]                      # session s0 first; c's failed judgment applies nothing
    stamped = [p["ids"] for q, p in drv.queries if "temporal_checked" in q]
    assert stamped == [["a", "b"], []] and stats.processed == 2 and stats.llm_errors == 1 and r.errored == {"c"}


def test_ensure_temporal_skips_current_resets_stale_and_refuses_incomplete(monkeypatch):
    from kgx.memory import build, store

    state = {"runs": {"p1": T.VERSION, "p2": "2"}, "reset": [], "written": []}

    def query(drv, q, **kw):
        if "TemporalLock" in q:
            return [{"mine": True}]
        if "RETURN r {.*} AS r" in q:
            return [{"r": {"source": kw["s"], "version": kw["v"]}}] if state["runs"].get(kw["s"]) == kw["v"] else []
        if "count(r) AS n" in q:
            return [{"n": int(kw["s"] in state["runs"])}]
        return [{"n": 0}]

    class Res:
        llm = verifier = None
        method = "fake"

        def __init__(self, errors):
            self.errors = errors

        async def run(self, source):
            return T.TemporalStats(source=source, llm_errors=self.errors)

    monkeypatch.setattr(store, "query", query)
    monkeypatch.setattr(T, "reset", lambda drv, s, keep_run=False: state["reset"].append(s))
    monkeypatch.setattr(T, "edge_counts", lambda drv, s: {"SUPERSEDES": 0, "CONTRADICTS": 0, "REINFORCES": 0, "REFINES": 0})
    errors = iter([0, 2])
    monkeypatch.setattr(T, "recommended", lambda drv: Res(next(errors)))
    monkeypatch.setattr(build, "_aclose", lambda llm: asyncio.sleep(0))
    drv = FakeDriver()
    out = T.ensure_temporal(drv, ["p1", "p2", "p3"])
    assert [o.get("skipped") for o in out] == [True, False, False]
    assert state["reset"] == ["p2"]                          # p2 held a version-2 run
    assert out[2].get("incomplete") and not out[1].get("incomplete")
    merges = [p["s"] for q, p in drv.queries if "MERGE (r:TemporalRun" in q]
    assert merges == ["p2"]                                   # p3 had errors: no run recorded


def test_reset_drops_edges_and_restores_validity(monkeypatch):
    from kgx.memory import store

    seen = []
    monkeypatch.setattr(store, "query", lambda drv, q, **kw: seen.append(q) or [{"n": 3}])
    drv = FakeDriver()
    assert T.reset(drv, "p") == {"edges_deleted": 3, "memories_reset": 3}
    assert "DELETE r" in seen[0] and "coalesce(m.extracted_valid_until, m.valid_until)" in seen[1]
    assert "TemporalRun" in drv.queries[0][0]


def test_score_reads_currency_and_edges(monkeypatch, mems):
    ref = lambda m: {"turn": T.strip_ns(m.evidence[0]), "statement": m.statement}  # noqa: E731
    a, b, c, d, e = mems
    d.current = False
    gold = {"chains": [{"id": "ch", "partition": "p", "ku_probe": True, "states": [[ref(d)], [ref(e)]]}],
            "contradictions": [{"id": "x", "partition": "p", "genuine": True, "first": [ref(a)], "second": [ref(c)]}],
            "negatives": [{"id": "n", "partition": "p", "relation": "unrelated", "earlier": ref(a), "later": ref(b)}]}
    monkeypatch.setattr(T, "read_memories", lambda drv, src: mems)
    monkeypatch.setattr(T, "edges_between", lambda drv, src: {("c", "a"): {"CONTRADICTS"}, ("b", "a"): {"SUPERSEDES"}})
    s = T.score(None, gold, {"p": "copy/p"})["summary"]
    assert s["ku_accuracy"] == 1.0 and s["resurrection"] == 0.0
    assert s["contradiction_recall"] == 1.0 and s["contradiction_as_update"] == 0.0
    assert s["negative_superseded"] == 1.0


def test_a_run_whose_written_edges_differ_from_its_decisions_is_not_recorded(monkeypatch):
    """The canonical graph once held leftover edges from a concurrent run; such a state must never get a TemporalRun."""
    from kgx.memory import build, store

    monkeypatch.setattr(store, "query", lambda drv, q, **kw: [{"n": 1}])     # a stale run exists: reset first
    resets = []
    monkeypatch.setattr(T, "reset", lambda drv, s, keep_run=False: resets.append((s, keep_run)))
    monkeypatch.setattr(T, "edge_counts", lambda drv, s: {"SUPERSEDES": 5, "CONTRADICTS": 0, "REINFORCES": 0, "REFINES": 0})

    class Res:
        llm = verifier = None
        method = "fake"

        async def run(self, source):
            return T.TemporalStats(source=source, supersedes=3)

    monkeypatch.setattr(T, "recommended", lambda drv: Res())
    monkeypatch.setattr(build, "_aclose", lambda llm: asyncio.sleep(0))
    drv = FakeDriver()
    with pytest.raises(RuntimeError, match="differ from decided"):
        T._temporal_run(drv, "p")
    assert resets == [("p", False)] and not any("MERGE (r:TemporalRun" in q for q, _ in drv.queries)
    # a repair resets but keeps the run node until it is overwritten
    monkeypatch.setattr(T, "edge_counts", lambda drv, s: {"SUPERSEDES": 3, "CONTRADICTS": 0, "REINFORCES": 0, "REFINES": 0})
    row = T._temporal_run(drv, "p", keep_run=True)
    assert resets[-1] == ("p", True) and row["SUPERSEDES"] == 3
    assert any("MERGE (r:TemporalRun" in q for q, _ in drv.queries)


def test_edges_carry_the_version(monkeypatch, mems):
    drv = FakeDriver()
    T.apply_decisions(drv, "p", mems, [Decision("e", "d", "supersedes", "m")])
    q, params = next((q, p) for q, p in drv.queries if "MERGE (n)-[r:SUPERSEDES]->(o)" in q)
    assert "r.version = $version" in q and params["version"] == T.VERSION
