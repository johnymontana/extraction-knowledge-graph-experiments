"""kgx.memory.resolve: names, clustering, scoring, merge planning, the adjudicator. No network, no DB."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from kgx.memory import resolve
from kgx.memory.resolve import EntityGroup, Gold


def _driver() -> SimpleNamespace:
    """Just enough of a neo4j.Driver for graphrag's EntityResolver constructor."""
    return SimpleNamespace(_pool=SimpleNamespace(pool_config=SimpleNamespace()))


# ---------------------------------------------------------------------------------------------
# Names
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("a,b", [
    ("East Janethaven's Foot Locker", "East Janethaven Foot Locker"),
    ("The Finish Line", "Finish Line"),
    ("Cyrus-team", "Cyrus team"),
    ("kibo", "Kibo"),
    ('New Balance 990v5 “Montserrat Blue”', 'New Balance 990v5 "Montserrat Blue"'),
])
def test_name_key_folds_surface_noise(a, b):
    assert resolve.name_key(a) == resolve.name_key(b)


@pytest.mark.parametrize("a,b", [("Adidas", "Adidas Ultraboost"), ("Brooks Ghost", "Brooks Ghost 14"), ("rollup-service", "metric-rollup")])
def test_name_key_keeps_different_names_apart(a, b):
    assert resolve.name_key(a) != resolve.name_key(b)


def test_name_key_keeps_a_lone_determiner():
    assert resolve.name_key("The") == "the"


def test_name_similarity_features():
    s = resolve.name_similarity("Ultraboost", "Adidas Ultraboost")
    assert s["contained"] == 1.0 and s["token_set"] == 1.0 and s["shared_tokens"] == 1.0 and s["ratio"] < 0.8
    t = resolve.name_similarity("shard-keeper", "metrics-router")
    assert t["shared_tokens"] == 0.0 and t["contained"] == 0.0


def test_numbers_distinguish_versions():
    assert resolve._numbers("Brooks Ghost 14") != resolve._numbers("Brooks Ghost 15")
    assert resolve._numbers("Primeknit") == resolve._numbers("Primeknit upper") == set()


def test_canonical_name_frequent_and_sticky():
    forms = ["Ultraboost", "Adidas Ultraboost", "Adidas Ultraboost", "Ultraboost", "Ultraboost"]
    assert resolve.canonical_name(forms, policy="frequent") == "Ultraboost"
    # ties go to the longer form
    assert resolve.canonical_name(["Kyle", "Kyle R"], policy="frequent") == "Kyle R"
    # sticky keeps a current name while some mention still uses it
    assert resolve.canonical_name(forms, current="Adidas Ultraboost", policy="sticky") == "Adidas Ultraboost"
    assert resolve.canonical_name(forms, current="Adidas Ultraboost", policy="frequent") == "Ultraboost"
    assert resolve.canonical_name(forms, current="Gone", policy="sticky") == "Ultraboost"
    assert resolve.canonical_name([], current="X") == "X"


def test_majority_label_and_kinds():
    assert resolve.majority_label(["Product", "Project", "Product"]) == "Product"
    assert resolve.majority_label(["Place", "Organization"]) == "Organization"  # tie → alphabetical
    assert resolve.kinds_compatible(["Organization"], ["Place"])
    assert resolve.kinds_compatible(["Person"], ["Organization"])
    assert not resolve.kinds_compatible(["Event"], ["Product"])
    assert not resolve.kinds_compatible(["Topic"], ["Event"])


def test_strip_ns():
    assert resolve.strip_ns("nb22/beam15:t62") == "beam15:t62"
    assert resolve.strip_ns("beam15:t62") == "beam15:t62"
    assert resolve.strip_ns("dolphin-alex:m000001") == "dolphin-alex:m000001"


# ---------------------------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------------------------


def test_union_find_and_transitive_consolidation():
    pairs = [{"A1", "A2"}, {"B1", "B2"}, {"A2", "B1"}]
    assert resolve.consolidate_transitively(pairs) == [{"A1", "A2", "B1", "B2"}]
    uf = resolve.UnionFind("abc")
    uf.union("a", "b")
    assert uf.find("a") == uf.find("b") != uf.find("c")
    assert sorted(map(sorted, uf.groups())) == [["a", "b"], ["c"]]


def test_overlapping_sets_counts_shared_items():
    assert resolve.overlapping_sets([{"A1", "A2", "B1"}, {"B1", "B2"}]) == 1
    assert resolve.overlapping_sets([{"A1", "A2"}, {"B1", "B2"}]) == 0


def test_constrained_clusters_refuse_a_chain_through_a_cannot_link():
    same = [("a", "b"), ("c", "d"), ("b", "c")]  # b–c would chain {a,b} and {c,d}
    uf, refused = resolve.constrained_clusters("abcd", same, cannot=[("a", "d")])
    assert refused == 1
    assert sorted(map(sorted, uf.groups())) == [["a", "b"], ["c", "d"]]
    uf, refused = resolve.constrained_clusters("abcd", same, cannot=[])
    assert refused == 0 and len(uf.groups()) == 1


# ---------------------------------------------------------------------------------------------
# Gold and scoring
# ---------------------------------------------------------------------------------------------


def _gold() -> Gold:
    return Gold("beam:15", {"m1": "ultraboost", "m2": "ultraboost", "m3": "adidas", "m4": "kyle"},
                [("adidas", "ultraboost", "brand vs product")])


def test_score_perfect_and_violation():
    g = _gold()
    perfect = {"m1": "x", "m2": "x", "m3": "y", "m4": "z"}
    s = resolve.score(perfect, g)
    assert (s["P"], s["R"], s["F1"], s["violations"]) == (1.0, 1.0, 1.0, 0)
    merged = {"m1": "x", "m2": "x", "m3": "x", "m4": "z"}
    s = resolve.score(merged, g)
    assert s["violations"] == 1 and s["P"] < 1.0 and s["R"] == 1.0
    split = {"nb22/m1": "x", "nb22/m2": "y", "m3": "z", "m4": "w"}  # namespaced keys are stripped
    assert resolve.score(split, g)["R"] < 1.0


def test_gold_file_is_consistent():
    gold = resolve.load_gold()
    data = json.loads(resolve.GOLD_PATH.read_text())
    assert "how_labelled" in data and len(data["how_labelled"]) > 200
    assert set(gold) == {"beam:15", "dolphin:alex"}
    for part, g in gold.items():
        clusters = g.clusters
        assert len(g.mentions) > 100
        assert all(":e:" in m and "/" not in m.split(":")[0] for m in g.mentions)
        for a, b, why in g.must_not_merge:
            assert a in clusters and b in clusters and a != b and why
    # a few decisions the notebook relies on
    b15 = gold["beam:15"]
    assert b15.mentions["beam15:t94:e:ultraboost"] == b15.mentions["beam15:t94:e:adidas ultraboost"]
    assert b15.mentions["beam15:t140:e:adidas"] != b15.mentions["beam15:t140:e:adidas ultraboost"]


# ---------------------------------------------------------------------------------------------
# Merge planning
# ---------------------------------------------------------------------------------------------


def _row(i, name, forms, labels, mids, resolved=None, first_seen=""):
    return {"id": i, "name": name, "resolved": resolved, "labels": [labels[0]], "forms": forms, "mlabels": labels,
            "mids": mids, "first_seen": first_seen}


def test_plan_merge_names_and_labels():
    cluster = [
        _row("4:x:9", "Foot Locker", ["Foot Locker"], ["Organization"], ["beam15:t24:e:foot locker"], first_seen="2024-03-01"),
        _row("4:x:2", "Foot Locker", ["Foot Locker"], ["Organization"], ["beam15:t32:e:foot locker"], first_seen="2024-03-05"),
        _row("4:x:5", "East Janethaven Foot Locker", ["East Janethaven Foot Locker"], ["Place"], ["beam15:t196:e:x"]),
    ]
    p = resolve.plan_merge(cluster, policy="frequent")
    assert p["name"] == "Foot Locker" and p["label"] == "Organization" and p["drop_labels"] == ["Place"]
    assert p["aliases"] == ["East Janethaven Foot Locker"] and p["mentions"] == 3
    assert p["target"] == "4:x:9"  # earliest mention, not the smallest element id
    assert p["ids"][0] == p["target"] and p["first_seen"] == "2024-03-01"


def test_plan_merge_keeps_a_resolved_survivor_and_its_name():
    cluster = [
        _row("a", "Adidas Ultraboost", ["Adidas Ultraboost", "Ultraboost"], ["Product", "Product"], ["m1", "m2"], resolved="vector"),
        _row("b", "Ultraboost", ["Ultraboost"], ["Product"], ["m3"]),
        _row("c", "Ultraboost", ["Ultraboost"], ["Product"], ["m4"]),
    ]
    sticky = resolve.plan_merge(cluster, policy="sticky")
    assert sticky["target"] == "a" and sticky["name"] == "Adidas Ultraboost"
    assert resolve.plan_merge(cluster, policy="frequent")["name"] == "Ultraboost"


# ---------------------------------------------------------------------------------------------
# The vector resolver's rules and the adjudicator
# ---------------------------------------------------------------------------------------------


def _group(key, names, labels, desc=("",), messages=()):
    return EntityGroup(key, [key], list(names), list(labels), list(desc), list(messages))


def test_route_rules():
    r = resolve.VectorCandidateResolver(_driver(), "nb22/beam:15", user_id="u")
    assert r.filter_query == "WHERE entity.source = 'nb22/beam:15'"
    d = r.route(_group("brooks ghost 14", ["Brooks Ghost 14"], ["Product"]), _group("brooks ghost 15", ["Brooks Ghost 15"], ["Product"]), 0.95)
    assert d.route == "llm"  # near-identical strings, but the numbers differ: never auto_same
    d = r.route(_group("kyle", ["Kyle"], ["Person"]), _group("finish line", ["Finish Line"], ["Organization"]), 0.6)
    assert d.route == "auto_different"
    d = r.route(_group("ultraboost order", ["Ultraboost order"], ["Event"]), _group("ultraboost", ["Ultraboost"], ["Product"]), 0.9)
    assert d.route == "kind_wall"
    d = r.route(_group("retro sneakers", ["retro sneakers"], ["Topic"]), _group("retro style sneakers", ["retro style sneakers"], ["Topic"]), 0.9)
    assert d.route == "kind_skip"
    d = r.route(_group("ultraboost", ["Ultraboost"], ["Product"]), _group("adidas ultraboost", ["Adidas Ultraboost"], ["Product"]), 0.86)
    assert d.route == "llm"


def test_render_group_is_deterministic_and_cites_turns():
    texts = {"t1": "I love my Ultraboost.", "t2": "Kyle says hi.", "t3": "The Ultraboost arrived."}
    g1 = _group("ultraboost", ["Ultraboost", "Adidas Ultraboost", "Ultraboost"], ["Product"], ["shoe"], ["t1", "t2", "t3"])
    g2 = _group("ultraboost", ["Adidas Ultraboost", "Ultraboost", "Ultraboost"], ["Product"], ["shoe"], ["t1", "t2", "t3"])
    out = resolve.render_group(g1, texts)
    assert out == resolve.render_group(g2, texts)
    assert "names: Ultraboost, Adidas Ultraboost" in out
    assert "Kyle" not in out and out.count("turn:") == 2


class _FakeLLM:
    model_name = "gpt-5.4-nano-2026-03-17"

    def __init__(self, content=None, error=None):
        self.content, self.error, self.calls = content, error, []

    async def ainvoke(self, messages, response_format=None):
        self.calls.append(messages)
        if self.error:
            raise self.error
        usage = SimpleNamespace(model_dump=lambda: {"request_tokens": 400, "response_tokens": 30, "total_tokens": 430})
        return SimpleNamespace(content=self.content, usage=usage)


def test_adjudicate_parses_verdict_and_usage():
    llm = _FakeLLM(json.dumps({"verdict": "same", "reason": "short and long form"}))
    v, usage = asyncio.run(resolve.adjudicate(llm, "names: Cyrus", "names: Cyrus Ahmadi"))
    assert v.verdict == "same" and usage["request_tokens"] == 400
    assert llm.calls[0][0]["content"] == resolve.ADJUDICATOR_SYSTEM


def test_adjudicate_failure_is_unsure_not_a_merge():
    from kgx import glm

    v, usage = asyncio.run(resolve.adjudicate(_FakeLLM(error=glm.CacheMiss("offline")), "a", "b"))
    assert v.verdict == "unsure" and "offline" in v.reason and usage == {}
    v, _ = asyncio.run(resolve.adjudicate(_FakeLLM(error=RuntimeError("boom")), "a", "b"))
    assert v.verdict == "unsure" and v.reason == "RuntimeError"


def test_resolver_accounts_cost_at_list_price():
    from kgx import glm

    r = resolve.VectorCandidateResolver(_driver(), "s", user_id="u", llm=_FakeLLM("{}"))
    r._account({"request_tokens": 1000, "response_tokens": 100})
    assert r.llm_usage["calls"] == 1
    assert r.llm_usage["usd"] == pytest.approx(glm.cost_usd("gpt-5.4-nano-2026-03-17", 1000, 0, 100))
    assert r.method == "vector+llm:gpt-5.4-nano-2026-03-17"


def test_gds_accept_gates():
    r = object.__new__(resolve.GdsResolver)
    r.name_cutoff, r.min_context, r.max_cooccur = 0.8, None, None
    ok = {"token_set": 1.0, "shared_tokens": 1, "same_numbers": True, "kinds_ok": True, "context": 0.0, "cooccur": 1.0}
    assert r.accept(ok)
    assert not r.accept({**ok, "same_numbers": False})
    assert not r.accept({**ok, "kinds_ok": False})
    r.max_cooccur = 0.5
    assert not r.accept(ok)


def test_user_names_from_profiles(monkeypatch):
    from kgx import bench

    monkeypatch.setattr(bench, "beam_conversation", lambda cid: SimpleNamespace(
        user_profile={"user_info": "USER PROFILE:\n    • Name: Darryl Wilson\n    • Age: 32"}))
    assert resolve.user_names("nb22/beam:15") == ["Darryl Wilson", "Darryl"]
    assert resolve.user_names("dolphin:alex") == ["Alex Valdez", "Alex"]
    assert resolve.user_names("state:travel") == []


# ---------------------------------------------------------------------------------------------
# Review fixes: partial clusters, mention ids, ensure_resolved's skip and failure paths
# ---------------------------------------------------------------------------------------------


def test_violations_with_partial_predictions():
    g = Gold("p", {"a1": "A", "a2": "A", "b1": "B", "c1": "C"}, [("A", "B", "x"), ("A", "C", "y")])
    # only a2 and b1 predicted, in one entity: one violation; C absent from predictions: none
    assert resolve.violations({"a2": "e1", "b1": "e1"}, g) == [("A", "B", "x")]
    assert resolve.violations({"a1": "e1", "b1": "e2", "c1": "e3"}, g) == []


def test_score_uses_namespace_free_keys_and_ignores_unlabelled():
    g = Gold("p", {"beam15:t1:e:x": "X", "beam15:t2:e:x": "X"})
    s = resolve.score({"nb22/beam15:t1:e:x": "n1", "beam15:t2:e:x": "n1", "beam15:t9:e:other": "n1"}, g)
    assert s["n"] == 2 and s["F1"] == 1.0


class _RecordingDriver(SimpleNamespace):
    def __init__(self):
        super().__init__(calls=[], _pool=SimpleNamespace(pool_config=SimpleNamespace()))

    def execute_query(self, query, **params):
        self.calls.append((query, params))
        return [], None, None


def test_stamp_mentions_never_reuses_an_id(monkeypatch):
    drv = _RecordingDriver()
    answers = iter([
        [  # entities without a mention: two with the same first turn and name
            {"id": "4:a", "name": "Kyle", "description": "", "first_seen": "", "label": "Person", "messages": ["nb22/beam15:t8"]},
            {"id": "4:b", "name": "Kyle", "description": "", "first_seen": "", "label": "Person", "messages": ["nb22/beam15:t8"]},
        ],
        [{"id": "beam15:t62:e:kyle"}],  # mention ids already in the partition
    ])
    order = []

    def fake_query(_drv, cypher, **params):
        order.append("MATCH (m:Mention" in cypher)
        return next(answers)

    monkeypatch.setattr(resolve.store, "query", fake_query)
    assert resolve.stamp_mentions(drv, "nb22/beam:15") == 2
    ids = [r["mid"] for r in drv.calls[0][1]["rows"]]
    assert ids == ["beam15:t8:e:kyle", "beam15:t8:e:kyle#2"]


class _FakeResolver:
    method = "fake"
    llm = None

    def __init__(self, last):
        self.last = last
        self.ran = False

    async def run(self):
        self.ran = True


def _ensure_setup(monkeypatch, done_row, last):
    drv = _RecordingDriver()
    fake = _FakeResolver(last)
    monkeypatch.setattr(resolve.store, "query", lambda _d, cypher, **p: [done_row] if "ResolutionRun" in cypher else [])
    monkeypatch.setattr(resolve, "stamp_mentions", lambda d, s: 3)
    monkeypatch.setattr(resolve, "entity_count", lambda d, s: 3)
    monkeypatch.setattr(resolve, "link_user_identity", lambda d, s: [])
    monkeypatch.setattr(resolve, "recommended", lambda d, s: fake)
    return drv, fake


def test_ensure_resolved_skips_a_resolved_partition(monkeypatch):
    drv, fake = _ensure_setup(monkeypatch, {"r": {"source": "beam:15", "version": resolve.VERSION}, "unresolved": 0}, {})
    out = resolve.ensure_resolved(drv, ["beam:15"])
    assert out[0]["skipped"] and not fake.ran and drv.calls == []


def test_ensure_resolved_reruns_when_new_entities_arrived(monkeypatch):
    drv, fake = _ensure_setup(monkeypatch, {"r": {"source": "beam:15", "version": resolve.VERSION}, "unresolved": 4},
                              {"llm_failed": 0, "llm_pairs": 2})
    out = resolve.ensure_resolved(drv, ["beam:15"])
    assert fake.ran and out[0]["recorded"] and any("MERGE (r:ResolutionRun" in q for q, _ in drv.calls)


def test_ensure_resolved_records_nothing_after_failed_adjudications(monkeypatch):
    drv, fake = _ensure_setup(monkeypatch, {"r": None, "unresolved": 10}, {"llm_failed": 2})
    out = resolve.ensure_resolved(drv, ["beam:15"])
    assert fake.ran and out[0] == {"source": "beam:15", "skipped": False, "llm_failed": 2, "recorded": False}
    assert not any("ResolutionRun" in q for q, _ in drv.calls)


def test_failed_adjudication_is_routed_as_failed():
    from kgx import glm

    r = resolve.VectorCandidateResolver(_driver(), "s", user_id="u", llm=_FakeLLM(error=glm.CacheMiss("offline")))
    g = {"ultraboost": _group("ultraboost", ["Ultraboost"], ["Product"], messages=()),
         "adidas ultraboost": _group("adidas ultraboost", ["Adidas Ultraboost"], ["Product"], messages=())}
    r.candidates = lambda groups, node_key: {("adidas ultraboost", "ultraboost"): 0.9}
    r._texts = lambda groups, keys: {}
    r._cosines = lambda groups, pairs: {}
    decisions = asyncio.run(r.decide(g, {}))
    assert [d.route for d in decisions] == ["llm_failed"] and decisions[0].verdict == "unsure"


def test_gds_cosine_cutoff_is_converted():
    r = object.__new__(resolve.GdsResolver)
    r.cosine_cutoff = 0.70
    assert (1 + r.cosine_cutoff) / 2 == pytest.approx(0.85)
