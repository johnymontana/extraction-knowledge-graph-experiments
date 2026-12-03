"""kgx.memory.analytics: the pure functions, the projection queries' scoping, topic summaries. No network, no DB."""

from __future__ import annotations

import asyncio
import json
import math
import re
from types import SimpleNamespace

import pytest

from kgx.memory import analytics as an


def test_graph_name_is_catalog_safe():
    assert an.graph_name("nb26", "dolphin:alex", "memory") == "nb26_dolphin_alex_memory"
    assert an.graph_name("", "beam:15", "entities") == "beam_15_entities"


@pytest.mark.parametrize("cos", [-1.0, 0.0, 0.6, 0.8, 1.0])
def test_gds_score_round_trip(cos):
    s = an.to_gds_score(cos)
    assert 0.0 <= s <= 1.0
    assert an.to_cosine(s) == pytest.approx(cos)


def test_gds_score_matches_the_server_scale():
    # Measured in notebook 22/26: knn 0.7703 for raw cosine 0.5405.
    assert an.to_gds_score(0.5405) == pytest.approx(0.77025)


def test_percentile_ranks_with_ties():
    assert an.percentile_ranks([]) == []
    assert an.percentile_ranks([5.0]) == [1.0]
    assert an.percentile_ranks([3.0, 1.0, 2.0]) == [1.0, 0.0, 0.5]
    assert an.percentile_ranks([1.0, 1.0, 2.0]) == [0.25, 0.25, 1.0]


def test_recency_halves_every_half_life_from_the_latest_date():
    r = an.recency_scores(["2024-01-31", "2024-01-01", "2023-12-02", None], half_life_days=30)
    assert r[0] == pytest.approx(1.0)
    assert r[1] == pytest.approx(0.5)
    assert r[2] == pytest.approx(0.25)
    assert r[3] == 0.0


def test_recency_with_explicit_now_and_no_dates():
    assert an.recency_scores(["2024-01-01"], now="2024-01-11", half_life_days=10) == [pytest.approx(0.5)]
    assert an.recency_scores([None, ""]) == [0.0, 0.0]


def test_retention_is_a_weighted_mean():
    assert an.retention(1.0, 0.0, recency_weight=0.5) == 0.5
    assert an.retention(0.2, 1.0, recency_weight=0.0) == 0.2
    assert an.retention(0.2, 1.0, recency_weight=1.0) == 1.0


def test_auc_matches_definition():
    assert an.auc([True, True, False, False], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert an.auc([True, True, False, False], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert an.auc([True, False], [0.5, 0.5]) == 0.5
    # brute force on a messy case
    y = [True, False, True, False, False, True]
    s = [0.3, 0.3, 0.9, 0.1, 0.5, 0.5]
    pairs = [(a, b) for a, ya in zip(s, y) if ya for b, yb in zip(s, y) if not yb]
    brute = sum(1.0 if a > b else 0.5 if a == b else 0.0 for a, b in pairs) / len(pairs)
    assert an.auc(y, s) == pytest.approx(brute)
    assert math.isnan(an.auc([True, True], [0.1, 0.2]))


def test_majority_ignores_nulls_and_breaks_ties_low():
    assert an.majority([3, 1, 3, None, None, None]) == 3
    assert an.majority([2, 1]) == 1
    assert an.majority([None]) is None


def test_hybrid_scores_moves_structural_neighbours_of_the_seeds_up():
    import numpy as np

    text = np.array([[0.9, 0.1, 0.5]])
    structure = np.array([[1.0, 0.9, 0.0], [0.9, 1.0, 0.0], [0.0, 0.0, 1.0]])
    out = an.hybrid_scores(text, structure, n_seeds=1, beta=0.5)
    assert out.shape == (1, 3)
    assert out[0, 1] == pytest.approx(0.1 + 0.5 * 0.9)
    assert out[0, 2] == pytest.approx(0.5)
    assert np.allclose(an.hybrid_scores(text, structure, n_seeds=1, beta=0.0), text)


# ---------------------------------------------------------------------------------------------
# Projections: every node pattern is scoped to the partition
# ---------------------------------------------------------------------------------------------

_NODE = re.compile(r"\((\w*):(Memory|__Entity__|Message|User)\b([^)]*)\)")


@pytest.mark.parametrize("query", [an.MEMORY_GRAPH, an.ENTITY_GRAPH, an.MEMORY_ENTITY_GRAPH])
def test_every_labelled_node_pattern_is_scoped_by_source(query):
    patterns = _NODE.findall(query)
    assert patterns, "no labelled node patterns found"
    for var, label, rest in patterns:
        assert "source: $source" in rest, f"({var}:{label}{rest}) is not scoped to $source"


@pytest.mark.parametrize("query", [an.MEMORY_GRAPH, an.ENTITY_GRAPH, an.MEMORY_ENTITY_GRAPH])
def test_projection_queries_end_in_one_gds_graph_project(query):
    assert query.strip().count("RETURN gds.graph.project(") == 1
    assert "$graph" in query


def test_memory_graph_does_not_project_temporal_edges():
    for rel in ("SUPERSEDES", "CONTRADICTS", "REINFORCES", "current", "valid_until"):
        assert rel not in an.MEMORY_GRAPH and rel not in an.ENTITY_GRAPH


def test_projection_helpers_pass_parameters():
    calls = []

    class Project:
        def cypher(self, query, **params):
            calls.append((query, params))
            return "G", "result"

    gds = SimpleNamespace(graph=SimpleNamespace(project=Project(), exists=lambda name: False))
    an.project_memory_graph(gds, "beam:15", "g1", with_user=True)
    an.project_entity_graph(gds, "beam:15", "g2", message_weight=0)
    an.project_memory_entity_graph(gds, "beam:15", "g3")
    assert calls[0][1] == {"source": "beam:15", "graph": "g1", "skip": an.SKIP_ENTITY_RELS, "with_user": True,
                           "with_spine": False}
    assert calls[1][1]["message_weight"] == 0.0
    assert calls[2][1]["kinds"]["preference"] == "Preference"


# ---------------------------------------------------------------------------------------------
# Topic summaries
# ---------------------------------------------------------------------------------------------


def test_topic_label_is_strict():
    with pytest.raises(Exception):
        an.TopicLabel.model_validate({"label": "x", "summary": "y", "extra": 1})
    schema = an.TopicLabel.model_json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"label", "summary"}


def test_topic_prompt_truncates_and_orders():
    ents = [{"name": f"e{i}", "type": "Person", "description": "d" * 300} for i in range(20)]
    mems = [{"kind": "fact", "observed_at": "2024-01-01", "statement": f"s{i}"} for i in range(30)]
    p = an.topic_prompt(ents, mems, max_entities=3, max_memories=2)
    assert "- e0 (Person)" in p and "- e2 (Person)" in p and "- e3 " not in p
    assert "and 17 more" in p
    assert "s0" in p and "s1" in p and "s2" not in p
    assert "d" * 141 not in p


class _FakeLLM:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, messages, response_format=None):
        self.calls.append((messages, response_format))
        body = {"label": f"topic {len(self.calls)}", "summary": "One. Two."}
        return SimpleNamespace(content=json.dumps(body))


def test_summarize_topics_uses_structured_output():
    llm = _FakeLLM()
    out = asyncio.run(an.summarize_topics(llm, [([{"name": "a"}], [{"statement": "m"}]), ([{"name": "b"}], [])]))
    assert [t.summary for t in out] == ["One. Two.", "One. Two."]
    assert all(rf is an.TopicLabel for _, rf in llm.calls)
    assert llm.calls[0][0][0]["content"] == an.TOPIC_SYSTEM


def test_defaults_state_their_cosine_scale():
    assert an.to_gds_score(an.DEFAULTS["related_cosine"]) == pytest.approx(0.90)


# ---------------------------------------------------------------------------------------------
# Importance: component-scaled PageRank
# ---------------------------------------------------------------------------------------------


def test_component_scaled_sends_fragments_down():
    scores = {1: 1.0, 2: 1.0, 3: 0.5, 4: 2.0, 5: 0.5, 6: 0.9}      # 5, 6: an isolated pair scoring ~1
    comps = {1: "a", 2: "a", 3: "a", 4: "a", 5: "b", 6: "b"}
    out = an.component_scaled(scores, comps)
    assert out[4] == 2.0 and out[1] == 1.0                         # the main component is unchanged
    assert out[6] == pytest.approx(0.9 * 2 / 4)
    assert sorted(out, key=out.get)[-1] == 4
    assert out[6] < out[1]


# ---------------------------------------------------------------------------------------------
# ensure_analytics: fingerprint, skip and stale
# ---------------------------------------------------------------------------------------------


def test_fingerprint_changes_with_state_and_settings():
    st = {"memories": 10, "entities": 5, "about": 12, "from_message": 30, "latest": "2024-01-01", "runs": ["ResolutionRun:1:t"]}
    base = an.fingerprint(st, an.DEFAULTS)
    assert base == an.fingerprint(dict(st), dict(an.DEFAULTS))
    assert base != an.fingerprint({**st, "about": 13}, an.DEFAULTS)                  # re-pointed ABOUT, same counts
    assert base != an.fingerprint({**st, "runs": st["runs"] + ["TemporalRun:1:t"]}, an.DEFAULTS)
    assert base != an.fingerprint(st, {**an.DEFAULTS, "message_weight": 0.5})


class _FakeRuns:
    """Stands in for the DB side of ensure_analytics: graph state per source, and AnalyticsRun rows."""

    def __init__(self):
        self.state = {"memories": 3, "entities": 2, "about": 4, "from_message": 6, "latest": "2024-01-01", "runs": []}
        self.runs = {}
        self.steps = []


@pytest.fixture
def fake(monkeypatch):
    f = _FakeRuns()
    monkeypatch.setattr(an, "state", lambda drv, source: dict(f.state))
    monkeypatch.setattr(an, "_last_run", lambda drv, source: f.runs.get(source))
    monkeypatch.setattr(an, "_record_run", lambda drv, row: f.runs.__setitem__(row["source"], dict(row)))
    monkeypatch.setattr(an, "drop_graphs", lambda gds, prefix: f.steps.append(("drop", prefix)) or [])

    def step(name, **ret):
        def run(drv, gds, source, **kw):
            f.steps.append((name, source, kw.get("prefix")))
            return {"seconds": 0.0, "seconds_leiden": 0.0, **ret}
        return run

    monkeypatch.setattr(an, "write_importance", step("importance", entities=2))
    monkeypatch.setattr(an, "write_communities", step("communities", communities=1, modularity=0.5, topics=1))
    monkeypatch.setattr(an, "write_related", step("related", related=2))
    monkeypatch.setattr(an, "write_fastrp", step("fastrp", written=5))
    return f


def _ensure(**kw):
    return an.ensure_analytics(object(), ["beam:15"], gds=object(), llm=object(), **kw)


def test_ensure_runs_then_skips(fake):
    first = _ensure()
    assert [r["skipped"] for r in first] == [False]
    assert [s[0] for s in fake.steps if s[0] != "drop"] == ["importance", "communities", "related", "fastrp"]
    n = len(fake.steps)
    second = _ensure()
    assert [r["skipped"] for r in second] == [True]
    assert all(s[0] == "drop" for s in fake.steps[n:])


def test_ensure_reruns_when_state_or_settings_change(fake):
    _ensure()
    fake.state["about"] += 1                     # same memory count, re-pointed ABOUT edges
    assert [r["skipped"] for r in _ensure()] == [False]
    assert [r["skipped"] for r in _ensure()] == [True]
    assert [r["skipped"] for r in _ensure(message_weight=0.5)] == [False]
    fake.state["runs"] = ["TemporalRun:1:2026-12-03"]
    assert [r["skipped"] for r in _ensure(message_weight=0.5)] == [False]
    assert [r["skipped"] for r in _ensure(message_weight=0.5, force=True)] == [False]


def test_ensure_uses_a_private_graph_prefix(fake):
    _ensure()
    _ensure(force=True)
    prefixes = {s[2] for s in fake.steps if s[0] == "importance"}
    assert len(prefixes) == 2 and all(p.startswith("analytics_") for p in prefixes)
    assert {s[1] for s in fake.steps if s[0] == "drop"} == prefixes
