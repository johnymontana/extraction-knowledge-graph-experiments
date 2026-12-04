"""kgx.memory.retrievers: the pure functions, the formatter, and the retrievers against a fake driver.
No network, no DB: the driver answers each Cypher statement from a table keyed on a marker in its text."""

from __future__ import annotations

import json
from types import SimpleNamespace

import neo4j
import pytest

from kgx.memory import retrievers as RT
from kgx.memory.retrieval import Scope, score_ranking

SCOPE = Scope("beam:15", "beam-user-15")

# ---------------------------------------------------------------------------------------------
# Pure functions
# ---------------------------------------------------------------------------------------------


def test_rrf_sums_reciprocal_ranks_and_ignores_duplicates():
    out = RT.rrf([["a", "b", "a"], ["b", "c"]], k=0)
    assert out == {"a": 1.0, "b": 0.5 + 1.0, "c": 0.5}
    w = RT.rrf([["a"], ["b"]], k=0, weights=[2.0, 1.0])
    assert w["a"] == 2.0 and w["b"] == 1.0


def test_minmax_and_cosine_scale():
    assert RT.minmax({"a": 2, "b": 4}) == {"a": 0.0, "b": 1.0}
    assert RT.minmax({"a": 3, "b": 3}) == {"a": 1.0, "b": 1.0}
    assert RT.minmax({}) == {}
    assert RT.to_cosine(0.75) == pytest.approx(0.5)


def test_ga_score_is_a_weighted_sum():
    assert RT.ga_score(1.0, 0.5, 0.0, (1.0, 2.0, 3.0)) == pytest.approx(2.0)


def test_mmr_trades_relevance_for_diversity_and_is_deterministic():
    scores = {"a": 1.0, "a2": 0.95, "b": 0.6}
    sim = lambda x, y: 1.0 if {x, y} == {"a", "a2"} else 0.0  # noqa: E731
    assert RT.mmr(["a", "a2", "b"], scores, sim, lam=1.0, top_k=2) == ["a", "a2"]
    assert RT.mmr(["a", "a2", "b"], scores, sim, lam=0.5, top_k=2) == ["a", "b"]
    assert RT.mmr(["x", "y"], {"x": 0.5, "y": 0.5}, lambda a, b: 0.0, top_k=2) == ["x", "y"]


def test_valid_at_reads_the_two_clocks_half_open():
    m = {"valid_from": "2024-03-01", "valid_until": "2024-06-20", "observed_at": "2024-03-12", "superseded_at": "2024-06-20"}
    assert RT.valid_at(m, "2024-03-05", "valid") and not RT.valid_at(m, "2024-03-05", "known")
    assert not RT.valid_at(m, "2024-06-20", "valid") and RT.valid_at(m, "2024-06-19", "known")
    open_ = {"valid_from": "", "valid_until": "", "observed_at": "2024-01-01"}
    assert RT.valid_at(open_, "2030-01-01") and not RT.valid_at(open_, "2023-12-31")
    assert RT.overlaps(m, "2024-06-01", "2024-07-01") and not RT.overlaps(m, "2024-06-20", "2024-07-01")
    with pytest.raises(ValueError):
        RT.valid_at(m, "2024-01-01", "wall")


def test_spread_round_robins_over_groups():
    keys = ["a1", "a2", "a3", "b1", "c1"]
    group = {"a1": "A", "a2": "A", "a3": "A", "b1": "B", "c1": "C"}
    assert RT.spread(keys, group, 4) == ["a1", "b1", "c1", "a2"]
    assert RT.spread(keys, group, 10) == ["a1", "b1", "c1", "a2", "a3"]


def test_clean_window_validates_and_orders_dates():
    W = RT.DateWindow
    assert RT.clean_window(W(kind="range", start="2024-05-31", end="2024-05-01")).start == "2024-05-01"
    assert RT.clean_window(W(kind="point", start="2024-05-03", end="")).end == "2024-05-03"
    assert RT.clean_window(W(kind="range", start="May 2024", end="2024-05-31")).kind == "none"
    assert RT.clean_window(W(kind="range", start="2024-02-30", end="2024-03-01")).kind == "none"
    assert RT.clean_window(W(kind="none", start="2024-01-01", end="x")) == W(kind="none", start="", end="")


def test_tokenize_and_bm25_use_only_the_documents_given():
    assert RT.tokenize("What is my $650 budget, Kyle's?") == ["$650", "budget", "kyle's"]
    docs = {"a": "sneaker budget is $650", "b": "sneaker size is 11", "c": "walked 5 miles"}
    sc = RT.bm25_scores("my sneaker budget", docs)
    assert max(sc, key=sc.get) == "a" and set(sc) == {"a", "b"}          # c has no query term
    assert sc["a"] > sc["b"]
    # the same query against the same user's documents gives the same scores, whatever else exists elsewhere
    assert RT.bm25_scores("my sneaker budget", dict(docs)) == sc
    # a rarer term weighs more: 'budget' (1 doc) outweighs 'sneaker' (2 docs)
    assert RT.bm25_scores("budget", docs)["a"] > RT.bm25_scores("sneaker", docs)["a"]
    assert RT.bm25_scores("the of and", docs) == {} and RT.bm25_scores("x", {}) == {}


def test_cite_ids_are_short_and_stable():
    a = RT.cite_id("memory", "4:abc:12")
    assert a.startswith("m:") and len(a) == 8 and a == RT.cite_id("memory", "4:abc:12")
    assert RT.cite_id("message", "beam15:t3") == "t:beam15:t3"


# ---------------------------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------------------------


def _mem(**kw):
    base = {"type": "memory", "key": "k1", "kind": "fact", "statement": "Budget is $650.", "observed_at": "2024-06-20",
            "current": True, "evidence": ["beam15:t212"], "source": "beam:15", "user_id": "beam-user-15"}
    return {**base, **kw}


def test_format_item_renders_history_and_counts_what_it_renders():
    old = {"key": "k0", "statement": "Budget is $600.", "observed_at": "2024-06-20", "evidence": ["beam15:t186"]}
    item = RT.format_item(neo4j.Record({"item": _mem(supersedes=[old])}))
    assert "was (2024-06-20): Budget is $600." in item.content
    assert item.metadata["covers"] == ["beam15:t212", "beam15:t186"]
    bare = RT.format_item(neo4j.Record({"item": _mem(supersedes=[old], history=False)}))
    assert "was" not in bare.content and bare.metadata["covers"] == ["beam15:t212"]
    newer = {"key": "k2", "statement": "Budget is $700.", "observed_at": "2024-08-05", "evidence": ["beam15:t300"]}
    sup = RT.format_item(neo4j.Record({"item": _mem(current=False, superseded_by=[newer])}))
    assert sup.content.startswith("[fact] was (2024-06-20): Budget is $650. → now (2024-08-05): Budget is $700.")
    conflict = RT.format_item(neo4j.Record({"item": _mem(conflicts=[{"key": "c", "statement": "No budget.", "observed_at": "2024-03-01",
                                                                     "evidence": ["beam15:t2"]}])}))
    assert "conflicts with (2024-03-01): No budget." in conflict.content and "beam15:t2" in conflict.metadata["covers"]


def test_format_item_messages_topics_and_passthrough():
    msg = RT.format_item(neo4j.Record({"item": {"type": "message", "key": "beam15:t5", "role": "user", "ts": "2024-03-12T00:00:00",
                                                "text": "x" * 50, "max_chars": 10}}))
    assert msg.content == "[2024-03-12 · user] xxxxxxxxxx […]" and msg.metadata["covers"] == ["beam15:t5"]
    top = RT.format_item(neo4j.Record({"item": {"type": "topic", "key": "t", "label": "Shoes", "summary": "S."}}))
    assert top.content == "topic «Shoes»: S." and top.metadata["covers"] == []
    passed = RT.format_item(neo4j.Record({"item": {"content": "already rendered", "key": "k", "covers": ["a"]}}))
    assert passed.content == "already rendered" and passed.metadata == {"key": "k", "covers": ["a"]}


# ---------------------------------------------------------------------------------------------
# Retrievers against a fake driver
# ---------------------------------------------------------------------------------------------

MEMS = {
    "m1": dict(statement="Budget is $650.", kind="fact", observed_at="2024-06-20", valid_from="2024-06-20", valid_until="",
               current=True, superseded_at=None, evidence=["beam15:t212"], session="beam15:s3", score=0.9),
    "m0": dict(statement="Budget is $600.", kind="fact", observed_at="2024-06-20", valid_from="2024-06-20", valid_until="2024-06-20",
               current=False, superseded_at="2024-06-20", evidence=["beam15:t186"], session="beam15:s3", score=0.95),
    "m2": dict(statement="Prefers neutral colours.", kind="preference", observed_at="2024-03-12", valid_from="2024-03-12",
               valid_until="", current=True, superseded_at=None, evidence=["beam15:t28"], session="beam15:s1", score=0.5),
    "m3": dict(statement="Always confirm dates.", kind="instruction", observed_at="2024-08-05", valid_from="2024-08-05",
               valid_until="", current=True, superseded_at=None, evidence=["beam15:t266"], session="beam15:s5", score=0.2),
}


class FakeSession:
    def __init__(self, log, raise_on_index=None):
        self.log, self.raise_on_index = log, raise_on_index

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, cypher, **params):
        self.log.append((cypher, params))
        assert params.get("source") == SCOPE.source and params.get("user_id") == SCOPE.user_id, "every query is scoped"
        if self.raise_on_index is not None and "VECTOR INDEX" in cypher:
            raise self.raise_on_index
        return SimpleNamespace(data=lambda: answer(cypher, params))


def answer(cypher, params):
    ranked = sorted(MEMS, key=lambda k: -MEMS[k]["score"])
    if "VECTOR INDEX memory_embedding" in cypher:
        return [{"key": k, "score": (1 + MEMS[k]["score"]) / 2} for k in ranked][: params["k"]]
    if "queryNodes('memory_text'" in cypher:
        return [{"key": "m2", "score": 3.0}, {"key": "m1", "score": 1.0}][: params["k"]]
    if "vector.similarity.cosine(m.embedding, $vector) AS score" in cypher and "observed_at AS observed_at" in cypher:
        return [{"key": k, "score": (1 + MEMS[k]["score"]) / 2, **{f: MEMS[k][f] for f in
                ("observed_at", "valid_from", "valid_until", "superseded_at", "current", "kind")}} for k in ranked]
    if "UNWIND range(0, size($keys) - 1) AS i" in cypher:
        out = []
        for i, k in enumerate(params["keys"]):
            m = MEMS[k]
            out.append({"i": i, "key": k, "memory": {f: m[f] for f in ("statement", "kind", "observed_at", "valid_from", "valid_until",
                                                                           "current", "superseded_at", "evidence")}
                        | {"source": SCOPE.source, "user_id": SCOPE.user_id, "recency": 0.5, "importance": 0.5},
                        "reinforced": 2 if k == "m2" else 0,
                        "superseded_by": [{"key": "m1", "statement": MEMS["m1"]["statement"], "observed_at": "2024-06-20",
                                           "evidence": MEMS["m1"]["evidence"]}] if k == "m0" else [{"key": None}],
                        "supersedes": [{"key": "m0", "statement": MEMS["m0"]["statement"], "observed_at": "2024-06-20",
                                        "evidence": MEMS["m0"]["evidence"]}] if k == "m1" else [],
                        "conflicts": [], "session": m["session"], "ts": m["observed_at"], "position": i})
        return out
    if "m.kind IN $kinds" in cypher:
        return [{"key": k, "kind": MEMS[k]["kind"], "recency": {"m2": 0.1, "m3": 0.9, "m1": 0.5}.get(k, 0.0),
                 "importance": 0.5, "reinforced": 2 if k == "m2" else 0, "observed_at": MEMS[k]["observed_at"], "sim": 0.0}
                for k in sorted(MEMS) if MEMS[k]["current"] and MEMS[k]["kind"] in params["kinds"]]
    if "VECTOR INDEX message_embedding" in cypher or "vector.similarity.cosine(x.embedding, $vector) AS score ORDER BY" in cypher:
        return [{"key": "beam15:t3", "role": "assistant", "ts": "2024-03-12T00:00:00", "text": "A long reply.", "session": "s1",
                 "position": 3, "score": 0.9}][: params["k"]]
    if cypher.strip().endswith("RETURN elementId(m) AS key"):
        return [{"key": k} for k in sorted(MEMS)]
    if "id(n) AS gid" in cypher:
        return [{"key": k, "gid": i} for i, k in enumerate(params["keys"])]
    if "coalesce(m.evidence[0], '')" in cypher:
        return [{"key": k, "statement": MEMS[k]["statement"], "observed_at": MEMS[k]["observed_at"],
                 "first_turn": MEMS[k]["evidence"][0]} for k in sorted(MEMS)]
    if "coalesce(m.statement, '')" in cypher:
        return [{"key": k, "text": MEMS[k]["statement"]} for k in sorted(MEMS)]
    if "max(substring(x.ts" in cypher:
        return [{"d": "2024-08-05"}]
    raise AssertionError(f"unexpected query: {cypher[:80]}")


class FakeDriver:
    def __init__(self, raise_on_index=None):
        self.log = []
        self.raise_on_index = raise_on_index
        self._pool = SimpleNamespace(pool_config=SimpleNamespace(user_agent=""))

    def session(self, **kw):
        return FakeSession(self.log, self.raise_on_index)


class FakeEmbedder:
    def embed_query(self, text):
        return [0.1, 0.2]


def test_hybrid_fuses_vector_and_keyword_and_exposes_only_text_and_top_k():
    for kw in ({}, {"vector_search": "index", "keyword_search": "lucene"}):
        r = RT.HybridMemoryRetriever(FakeDriver(), SCOPE, FakeEmbedder(), **kw)
        res = r.search(query_text="What is my budget?", top_k=3)
        keys = [i.metadata["key"] for i in res.items]
        assert set(keys) <= set(MEMS) and len(keys) == 3, kw
        assert all(i.metadata["source"] == "beam:15" for i in res.items)
        assert set(r.get_parameters().properties) == {"query_text", "top_k"}
    # default (exact + BM25): "budget" matches m0 and m1 only, and m0 has the higher cosine
    r = RT.HybridMemoryRetriever(FakeDriver(), SCOPE, FakeEmbedder())
    assert [i.metadata["key"] for i in r.search(query_text="What is my budget?", top_k=2).items] == ["m0", "m1"]
    log = r.driver.log
    assert not any("VECTOR INDEX" in c or "queryNodes" in c for c, _ in log)
    with pytest.raises(ValueError):
        RT.HybridMemoryRetriever(FakeDriver(), SCOPE, FakeEmbedder(), keyword_search="tfidf")


def test_as_of_defaults_to_what_is_believed_now_and_renders_what_was_replaced():
    r = RT.AsOfRetriever(FakeDriver(), SCOPE, FakeEmbedder())
    res = r.search(query_text="What is my budget?", top_k=5)
    assert res.metadata["clock"] == "known" and res.metadata["as_of"] == "2024-08-05"
    keys = [i.metadata["key"] for i in res.items]
    assert "m0" not in keys and keys[0] == "m1"           # the superseded $600 is not current …
    assert "beam15:t186" in res.items[0].metadata["covers"]  # … but it is rendered as m1's "was"
    past = r.search(query_text="budget", top_k=5, as_of="2024-04-01")
    assert past.metadata["clock"] == "valid" and [i.metadata["key"] for i in past.items] == ["m2"]
    assert {"as_of", "until", "clock"} <= set(r.get_parameters().properties)


def test_as_of_uses_the_date_parser_when_no_date_is_passed():
    class LLM:
        def invoke(self, messages, response_format=None):
            assert "2024-08-05" in messages[0]["content"]
            return SimpleNamespace(content=json.dumps({"kind": "range", "start": "2024-03-01", "end": "2024-03-31"}))

    parser = RT.DateParser(LLM())
    res = RT.AsOfRetriever(FakeDriver(), SCOPE, FakeEmbedder(), date_parser=parser).search(query_text="in March?", top_k=5)
    assert res.metadata["window"] == "range" and [i.metadata["key"] for i in res.items] == ["m2"]
    assert len(parser.memo) == 1


def test_date_parser_failure_means_no_window():
    class Broken:
        def invoke(self, *a, **k):
            raise RuntimeError("down")

    p = RT.DateParser(Broken())
    assert p.parse("when?", "2024-01-01").kind == "none" and p.errors


def test_profile_puts_instructions_first_then_reinforcement_and_recency():
    r = RT.ProfileRetriever(FakeDriver(), SCOPE, FakeEmbedder())
    res = r.search(query_text="", top_k=3)
    assert [i.metadata["key"] for i in res.items][0] == "m3"
    assert "was" not in "".join(i.content for i in res.items)  # the profile renders no history


def test_time_window_spreads_over_sessions_and_orders_by_time():
    r = RT.TimeWindowRetriever(FakeDriver(), SCOPE, FakeEmbedder())
    res = r.search(query_text="in order", top_k=3)
    assert res.metadata["window"] == "none" and res.metadata["sessions"] == 3
    ts = [i.metadata["ts"] for i in res.items]
    assert ts == sorted(ts)


def test_fusion_merges_members_by_key():
    d = FakeDriver()
    members = {"hybrid": RT.HybridMemoryRetriever(d, SCOPE, FakeEmbedder()), "as_of": RT.AsOfRetriever(d, SCOPE, FakeEmbedder())}
    f = RT.FusionRetriever(d, SCOPE, members, fetch_k=5)
    res = f.search(query_text="budget", top_k=4)
    keys = [i.metadata["key"] for i in res.items]
    assert len(keys) == len(set(keys))
    assert res.items[0].metadata["found_by"] == ["hybrid", "as_of"]
    ga = RT.FusionRetriever(d, SCOPE, members, fetch_k=5, ga_weights=(0.0, 1.0, 0.0)).search(query_text="budget", top_k=2)
    assert len(ga.items) == 2


def test_router_and_routed_retriever():
    class LLM:
        def invoke(self, messages, response_format=None):
            assert "knowledge_update" in messages[0]["content"]
            return SimpleNamespace(content=json.dumps({"question_type": "knowledge_update"}))

    router = RT.QuestionRouter(LLM())
    d = FakeDriver()
    routes = {"knowledge_update": RT.AsOfRetriever(d, SCOPE, FakeEmbedder()), "default": RT.HybridMemoryRetriever(d, SCOPE, FakeEmbedder())}
    res = RT.RoutedRetriever(d, SCOPE, router, routes).search(query_text="What is my budget now?", top_k=2)
    assert res.metadata["route"] == "knowledge_update" and res.items[0].metadata["member"] == "as_of"
    with pytest.raises(ValueError):
        RT.RoutedRetriever(d, SCOPE, router, {"x": routes["default"]})
    assert set(RT.RouteChoice.model_json_schema()["properties"]["question_type"]["enum"]) == set(RT.QUESTION_TYPES)


def test_items_score_in_the_shared_harness():
    res = RT.AsOfRetriever(FakeDriver(), SCOPE, FakeEmbedder()).search(query_text="budget", top_k=3)
    row = score_ranking(res.items, {"beam15:t186", "beam15:t28"}, ks=(1, 3), source="beam:15")
    assert row["recall@1"] == 0.5 and row["recall@3"] == 1.0 and row["foreign@3"] == 0.0


def test_graph_retrievers_need_a_gds_client():
    with pytest.raises(ValueError):
        RT.PersonalizedPageRankRetriever(FakeDriver(), SCOPE, FakeEmbedder())
    with pytest.raises(ValueError):
        RT.SteinerRetriever(FakeDriver(), SCOPE, FakeEmbedder())


def test_message_search_returns_message_items():
    res = RT.MessageSearchRetriever(FakeDriver(), SCOPE, FakeEmbedder(), max_chars=6).search(query_text="reply", top_k=3)
    it = res.items[0]
    assert it.metadata["type"] == "message" and it.metadata["covers"] == ["beam15:t3"] and it.content.endswith("A long […]")


def test_steiner_falls_back_and_names_the_reason():
    import pandas as pd

    class G:
        def drop(self):
            pass

    class GDS:
        def __init__(self, effective):
            self.graph = SimpleNamespace(project=SimpleNamespace(cypher=lambda *a, **k: (G(), None)))
            self.prize_steiner_tree = SimpleNamespace(
                stream=lambda *a, **k: pd.DataFrame({"nodeId": [], "parentId": []}),
                stats=lambda *a, **k: SimpleNamespace(effective_node_count=effective))

    for effective, reason in ((0, "empty solution"), (1, "one-node tree")):
        r = RT.SteinerRetriever(FakeDriver(), SCOPE, FakeEmbedder(), gds=GDS(effective))
        res = r.search(query_text="budget", top_k=2)
        assert res.metadata["fallback"] and res.metadata["fallback_reason"] == reason
        assert [i.metadata["key"] for i in res.items] == ["m0", "m1"] and r.reasons == {reason: 1}



def _db_error(code, message):
    return neo4j.exceptions.DatabaseError._hydrate_neo4j(code=code, message=message)


def test_index_search_falls_back_only_on_the_empty_filter_error():
    empty = _db_error("Neo.DatabaseError.Statement.ExecutionFailed", "Index 33554431 out of bounds for length 3")
    r = RT.HybridMemoryRetriever(FakeDriver(raise_on_index=empty), SCOPE, FakeEmbedder(), vector_search="index")
    res = r.search(query_text="budget", top_k=2)
    assert len(res.items) == 2 and r.index_fallbacks == 1 and res.metadata["index_fallbacks"] == 1
    other = _db_error("Neo.DatabaseError.General.UnknownError", "boom")
    r2 = RT.HybridMemoryRetriever(FakeDriver(raise_on_index=other), SCOPE, FakeEmbedder(), vector_search="index")
    with pytest.raises(neo4j.exceptions.DatabaseError):
        r2.search(query_text="budget", top_k=2)


def test_time_window_drops_a_window_with_too_few_memories():
    class LLM:
        def invoke(self, messages, response_format=None):
            return SimpleNamespace(content=json.dumps({"kind": "point", "start": "2024-08-10", "end": "2024-08-10"}))

    parser = RT.DateParser(LLM())
    strict = RT.TimeWindowRetriever(FakeDriver(), SCOPE, FakeEmbedder(), date_parser=parser).search(query_text="next Saturday?", top_k=3)
    assert strict.metadata["in_window"] == 0 and strict.items == []
    guarded = RT.TimeWindowRetriever(FakeDriver(), SCOPE, FakeEmbedder(), date_parser=parser, min_in_window=2)
    res = guarded.search(query_text="next Saturday?", top_k=3)
    assert res.metadata["window_dropped"] and res.metadata["window"] == "none" and len(res.items) == 3


def test_fusion_with_mmr_skips_a_near_duplicate():
    class EmbDriver(FakeDriver):
        def session(self, **kw):
            outer = self

            class S(FakeSession):
                def run(self, cypher, **params):
                    if "m.embedding AS embedding" in cypher:
                        vec = {"m0": [1.0, 0.0], "m1": [1.0, 0.01], "m2": [0.0, 1.0], "m3": [0.7, 0.7]}
                        return SimpleNamespace(data=lambda: [{"key": k, "embedding": vec[k]} for k in params["keys"]])
                    return super().run(cypher, **params)
            return S(outer.log)

    d = EmbDriver()
    members = {"hybrid": RT.HybridMemoryRetriever(d, SCOPE, FakeEmbedder())}
    plain = [i.metadata["key"] for i in RT.FusionRetriever(d, SCOPE, members, fetch_k=4).search(query_text="budget", top_k=2).items]
    diverse = [i.metadata["key"] for i in RT.FusionRetriever(d, SCOPE, members, fetch_k=4, mmr_lambda=0.3).search(
        query_text="budget", top_k=2).items]
    assert plain == ["m0", "m1"]                      # the two budget memories, near-duplicates in embedding space
    assert diverse[0] == "m0" and diverse[1] != "m1"  # MMR takes something different second


def test_ppr_ranks_by_page_rank_from_weighted_seeds():
    import pandas as pd

    gids = {"m0": 10, "m1": 11, "m2": 12, "m3": 13}

    class PPRDriver(FakeDriver):
        def session(self, **kw):
            outer = self

            class S(FakeSession):
                def run(self, cypher, **params):
                    if "id(n) AS gid" in cypher:
                        return SimpleNamespace(data=lambda: [{"key": k, "gid": gids[k]} for k in params["keys"] if k in gids])
                    if "RETURN elementId(m) AS key" in cypher and "Memory {source: $source, user_id: $user_id})" in cypher \
                            and "vector" not in cypher and "coalesce" not in cypher:
                        return SimpleNamespace(data=lambda: [{"key": k} for k in sorted(gids)])
                    if "__Entity__" in cypher:
                        return SimpleNamespace(data=lambda: [])
                    return super().run(cypher, **params)
            return S(outer.log)

    seen = {}

    class GDS:
        graph = SimpleNamespace(drop=lambda *a, **k: None, exists=lambda name: False, get=lambda name: None)
        page_rank = SimpleNamespace(stream=lambda G, **kw: (seen.update(kw), pd.DataFrame(
            {"nodeId": [10, 11, 12, 13], "score": [0.1, 0.2, 0.9, 0.4]}))[1])

    from kgx.memory import analytics
    orig = analytics.project_memory_graph
    analytics.project_memory_graph = lambda gds, source, name: (SimpleNamespace(), None)
    try:
        r = RT.PersonalizedPageRankRetriever(PPRDriver(), SCOPE, FakeEmbedder(), gds=GDS(), n_entities=2)
        res = r.search(query_text="budget", top_k=3)
    finally:
        analytics.project_memory_graph = orig
    assert [i.metadata["key"] for i in res.items] == ["m2", "m3", "m1"]
    assert all(isinstance(w, float) and 0.5 <= w <= 1.0 for _, w in seen["source_nodes"])
    assert res.items[0].metadata["ppr"] == 1.0



def test_ties_are_broken_by_statement_not_element_id():
    # Two profile memories with equal scores: the order must follow their statements, whatever their element ids.
    class TieDriver(FakeDriver):
        def __init__(self, ids):
            super().__init__()
            self.ids = ids  # statement -> element id

        def session(self, **kw):
            outer = self

            class S(FakeSession):
                def run(self, cypher, **params):
                    rows_ = [(outer.ids["Alpha."], "Alpha."), (outer.ids["Beta."], "Beta.")]
                    if "m.kind IN $kinds" in cypher:
                        return SimpleNamespace(data=lambda: [{"key": k, "kind": "preference", "recency": 0.5, "importance": 0.5,
                                                              "reinforced": 0, "observed_at": "2024-01-01", "sim": 0.0} for k, _ in rows_])
                    if "coalesce(m.evidence[0], '')" in cypher:
                        return SimpleNamespace(data=lambda: [{"key": k, "statement": st, "observed_at": "2024-01-01", "first_turn": ""}
                                                             for k, st in rows_])
                    if "UNWIND range(0, size($keys) - 1) AS i" in cypher:
                        st = dict((k, v) for k, v in rows_)
                        return SimpleNamespace(data=lambda: [{"i": i, "key": k, "memory": {"statement": st[k], "kind": "preference",
                                                              "observed_at": "2024-01-01", "evidence": [], "source": SCOPE.source,
                                                              "user_id": SCOPE.user_id}, "reinforced": 0, "superseded_by": [],
                                                              "supersedes": [], "conflicts": [], "session": None, "ts": None,
                                                              "position": 0} for i, k in enumerate(params["keys"])])
                    return super().run(cypher, **params)
            return S(outer.log)

    for ids in ({"Alpha.": "4:x:9", "Beta.": "4:x:1"}, {"Alpha.": "4:x:1", "Beta.": "4:x:9"}):
        res = RT.ProfileRetriever(TieDriver(ids), SCOPE, FakeEmbedder()).search(query_text="", top_k=2)
        assert [i.metadata["statement"] for i in res.items] == ["Alpha.", "Beta."]


def test_ppr_projection_is_made_once_under_concurrency():
    import threading
    import time as _t

    from kgx.memory import analytics

    made, exists = [], set()

    class GDS:
        graph = SimpleNamespace(drop=lambda *a, **k: None, exists=lambda name: name in exists, get=lambda name: ("got", name))

    def project(gds, source, name):
        _t.sleep(0.05)
        if name in exists:
            raise RuntimeError("graph already exists")
        exists.add(name)
        made.append(name)
        return ("G", name), None

    orig = analytics.project_memory_graph
    analytics.project_memory_graph = project
    try:
        rs = [RT.PersonalizedPageRankRetriever(FakeDriver(), SCOPE, FakeEmbedder(), gds=GDS()) for _ in range(2)]
        out = []
        threads = [threading.Thread(target=lambda r=r: out.append(r.graph())) for r in rs for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        analytics.project_memory_graph = orig
    assert len(made) == 1 and len(out) == 6
