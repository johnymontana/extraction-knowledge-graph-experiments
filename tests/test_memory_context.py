"""kgx.memory.context: the assembler's sections, deduplication, budget and determinism; the scoring helpers.
No network, no DB; tokens are counted as words so the arithmetic is visible."""

from __future__ import annotations

from types import SimpleNamespace

import neo4j
import pytest
from neo4j_graphrag.types import RetrieverResultItem

from kgx.memory import context as C
from kgx.memory.retrieval import Scope

words = lambda s: len(s.split())  # noqa: E731
SCOPE = Scope("beam:15", "beam-user-15")


def mem(key, statement, kind="fact", **kw):
    return {"type": "memory", "key": key, "statement": statement, "kind": kind, "observed_at": "2024-06-20",
            "current": True, "evidence": [f"beam15:{key}"], "content": statement, **kw}


def test_sections_and_citations():
    a = C.ContextAssembler(10_000, count_tokens=words)
    ctx = a.assemble("q", [mem("a", "Budget is $650."), mem("d", "Chose Adidas.", "decision"),
                           {"type": "topic", "key": "t1", "label": "Shoes", "summary": "About shoes."},
                           {"type": "message", "key": "beam15:t9", "role": "assistant", "ts": "2024-06-20", "text": "Hi"}],
                     profile=[mem("p", "Always confirm dates.", "instruction"), mem("g", "Run 5 miles.", "goal"),
                              mem("c", "Will call Kyle.", "commitment")],
                     recent=[{"type": "message", "key": "beam15:t99", "role": "user", "ts": "2024-08-05", "text": "Bye"}])
    text = ctx.render()
    for title in ("## Profile", "## Active decisions & commitments", "## Current facts", "## Evidence excerpts",
                  "## Topic context", "## Recent turns"):
        assert title in text
    assert text.index("## Profile") < text.index("## Current facts") < text.index("## Recent turns")
    assert "[t:beam15:t9]" in text and "[t:beam15:t99]" in text
    assert ctx.covers == {"beam15:a", "beam15:d", "beam15:p", "beam15:g", "beam15:c", "beam15:t9", "beam15:t99"}
    assert all(c.startswith(("m:", "t:", "topic:")) for c in ctx.citations)
    # the retrieved decision is offered to Commitments too and shown once, in the first section with room
    assert ctx.counts()["profile"] == 2 and ctx.counts()["commitments"] + ctx.counts()["facts"] == 3
    assert text.count("Chose Adidas.") == 1


def test_a_memory_and_a_chain_appear_once():
    newer = {"key": "n", "statement": "Budget is $650.", "observed_at": "2024-06-20", "evidence": ["beam15:n"]}
    old = mem("o", "Budget is $600.", current=False, superseded_by=[newer])
    new = mem("n", "Budget is $650.", supersedes=[{"key": "o", "statement": "Budget is $600.", "observed_at": "2024-06-20",
                                                   "evidence": ["beam15:o"]}])
    a = C.ContextAssembler(10_000, count_tokens=words)
    for items in ([old, new], [new, old], [new, new]):
        ctx = a.assemble("q", items)
        facts = ctx.sections["facts"]
        assert len(facts) == 1, items
        assert "now: Budget is $650." in facts[0].text or "Budget is $650. (fact" in facts[0].text
        assert "Budget is $600." in facts[0].text
        assert ctx.covers == {"beam15:o", "beam15:n"}
    prof = a.assemble("q", [mem("x", "Prefers X.")], profile=[mem("x", "Prefers X.", "preference")])
    assert prof.counts()["profile"] + prof.counts()["facts"] == 1 and prof.render().count("Prefers X.") == 1


def test_a_retrieved_profile_memory_cut_from_facts_is_shown_in_the_profile():
    # Regression (notebook 27 review): retrieved items claimed their memories for Current facts; when the facts share
    # cut one, the Profile skipped it as already shown, and it vanished.
    instr = mem("i", "Always give detailed comparisons of sneaker features.", "instruction")
    filler = [mem(f"f{k}", " ".join(["fact"] * 12)) for k in range(6)]
    a = C.ContextAssembler(120, count_tokens=words, preamble="",
                           shares={"profile": 0.4, "commitments": 0.0, "facts": 0.6, "evidence": 0, "topics": 0, "recent": 0})
    ctx = a.assemble("q", filler + [instr], profile=[instr])
    assert "beam15:i" in ctx.covers and "i" in ctx.shown
    assert ctx.render().count("Always give detailed comparisons") == 1


def test_a_preamble_larger_than_the_budget_does_not_raise():
    a = C.ContextAssembler(5, count_tokens=words, preamble="one two three four five six seven")
    ctx = a.assemble("q", [mem("a", "A b c d e f g h")])
    assert ctx.tokens <= 5


def test_a_retrieved_memory_also_in_the_profile_survives_a_small_profile_share():
    # Regression: the first version filed it under Profile, whose share then cut it, and facts skipped it as seen.
    pref = mem("x", "Prefers neutral colours and a sleek modern style.", "preference")
    standing = [mem(f"i{i}", "Always do something quite specific here.", "instruction") for i in range(5)]
    a = C.ContextAssembler(60, count_tokens=words, preamble="",
                           shares={"profile": 0.1, "commitments": 0.0, "facts": 0.9, "evidence": 0, "topics": 0, "recent": 0})
    ctx = a.assemble("q", [pref], profile=[pref] + standing)
    assert "beam15:x" in ctx.covers


def test_conflicts_are_flagged_once_per_pair_and_each_statement_appears_once():
    a = C.ContextAssembler(10_000, count_tokens=words)
    m1 = mem("a", "Never met Kyle.", conflicts=[{"key": "b", "statement": "Met Kyle at the expo.", "observed_at": "2024-04-02",
                                                 "evidence": ["beam15:b"]}])
    m2 = mem("b", "Met Kyle at the expo.", conflicts=[{"key": "a", "statement": "Never met Kyle.", "observed_at": "2024-06-20",
                                                       "evidence": ["beam15:a"]}])
    ctx = a.assemble("q", [m1, m2])
    text = "\n".join(e.text for e in ctx.sections["facts"])
    assert text.count("CONFLICT") == 1
    assert text.count("Met Kyle at the expo.") == 1 and text.count("Never met Kyle.") == 1
    assert ctx.covers == {"beam15:a", "beam15:b"} and ctx.shown == {"a", "b"}
    off = C.ContextAssembler(10_000, count_tokens=words, conflicts=False).assemble("q", [m1])
    assert not any("CONFLICT" in e.text for e in off.sections["facts"])


def test_turns_are_deduplicated_and_ordered_by_time():
    t = lambda k, ts: {"type": "message", "key": k, "role": "user", "ts": ts, "text": k}  # noqa: E731
    a = C.ContextAssembler(10_000, count_tokens=words)
    ctx = a.assemble("q", [t("x2", "2024-02-01"), t("x1", "2024-01-01")], evidence=[t("x1", "2024-01-01"), t("x3", "2024-03-01")])
    ev = [e.covers[0] for e in ctx.sections["evidence"]]
    assert ev == ["x1", "x2", "x3"]


def test_budget_is_never_exceeded_and_shares_hand_on_what_is_unused():
    items = [mem(f"m{i}", " ".join(["w"] * 10)) for i in range(30)]
    for budget in (40, 80, 200, 500):
        a = C.ContextAssembler(budget, count_tokens=words, preamble="")
        ctx = a.assemble("q", items)
        assert ctx.tokens <= budget
        assert ctx.counts()["facts"] >= 1
    # with nothing else to show, facts get the whole budget, not just their 40% share
    a = C.ContextAssembler(500, count_tokens=words, preamble="")
    assert a.assemble("q", items).tokens > 0.4 * 500


def test_assembly_is_deterministic():
    items = [mem("b", "B"), mem("a", "A"), {"type": "topic", "key": "t", "label": "L", "summary": "S"}]
    a = C.ContextAssembler(1000, count_tokens=words)
    assert a.assemble("q", items).render() == a.assemble("q", list(items)).render()


def test_items_from_built_in_retrievers_are_used_as_rendered():
    item = RetrieverResultItem(content="[fact · 2024-06-20] Budget is $650.", metadata={"key": "e1", "covers": ["beam15:t212"]})
    ctx = C.ContextAssembler(1000, count_tokens=words).assemble("q", [item])
    assert "Budget is $650." in ctx.render() and ctx.covers == {"beam15:t212"}


def test_recall_at_budgets_takes_the_longest_prefix_that_fits():
    items = [{"content": "a b c", "covers": ["g1"]}, {"content": "d e", "covers": ["x"]}, {"content": "f", "covers": ["g2"]}]
    out = C.recall_at_budgets(items, {"g1", "g2"}, [3, 4, 7, 100], count_tokens=words)
    assert out["recall@3"] == 0.0 and out["recall@4"] == 0.5 and out["recall@7"] == 0.5 and out["recall@100"] == 1.0
    assert out["tokens@100"] == 9


def test_fact_recall_and_bootstrap():
    facts = {1: ["m1", "m2"], 2: ["m3"]}
    assert C.fact_recall({"m2"}, [1, 2], facts) == 0.5
    assert C.fact_recall(set(), [], facts) != C.fact_recall(set(), [], facts)  # nan
    lo, hi = C.bootstrap_ci([0.0, 1.0] * 20)
    assert 0.3 < lo < 0.5 < hi < 0.7
    assert C.bootstrap_ci([1.0, 1.0]) == (1.0, 1.0)


def test_context_retriever_returns_one_item_with_the_rendered_context():
    class Inner:
        def search(self, query_text, top_k):
            return SimpleNamespace(items=[RetrieverResultItem(content="x", metadata=mem("a", "Budget is $650."))])

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def run(self, cypher, **p):
            rows = [] if "UNWIND" in cypher else [{"turn": {"id": "beam15:t9", "role": "user", "ts": "2024-08-05", "text": "hi",
                                                             "session": "s", "position": 1}}]
            return SimpleNamespace(data=lambda: rows)

    drv = SimpleNamespace(_pool=SimpleNamespace(pool_config=SimpleNamespace(user_agent="")), session=lambda **k: Session())
    r = C.ContextRetriever(drv, SCOPE, Inner(), C.ContextAssembler(1000, count_tokens=words))
    res = r.search(query_text="budget?")
    assert len(res.items) == 1 and "Budget is $650." in res.items[0].content and "[t:beam15:t9]" in res.items[0].content
    assert set(res.items[0].metadata["covers"]) == {"beam15:a", "beam15:t9"}
    assert set(r.get_parameters().properties) == {"query_text"}


def test_a_chain_whose_other_memory_is_already_shown_falls_back_to_the_memory_alone():
    newer = {"key": "n", "statement": "Budget is $650.", "observed_at": "2024-06-20", "evidence": ["beam15:n"]}
    old = mem("o", "Budget is $600.", current=False, superseded_by=[newer])
    a = C.ContextAssembler(10_000, count_tokens=words)
    ctx = a.assemble("q", [old], profile=[mem("n", "Budget is $650.", "goal")])
    text = ctx.render()
    assert text.count("Budget is $650.") == 1 and "earlier, since replaced: Budget is $600." in text
    assert ctx.shown == {"n", "o"}


def test_paired_tests():
    assert C.sign_test_p([1, 1, 1, 1, 1, 0, 0]) == pytest.approx(2 / 32)
    assert C.sign_test_p([1, -1]) == 1.0 and C.sign_test_p([0, 0]) == 1.0
    assert C.paired_permutation_p([0.5, 0.5, 0.5]) == pytest.approx(2 / 8)
    assert C.paired_permutation_p([0, 0]) == 1.0
    assert C.paired_permutation_p([1.0, -1.0]) == 1.0
    big = [0.5] * 20 + [-0.5] * 2
    assert C.paired_permutation_p(big) < 0.01
