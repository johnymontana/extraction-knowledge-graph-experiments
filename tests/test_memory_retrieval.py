"""kgx.memory.retrieval: scope, formatters, templates, the harness, the rubric judge, Text2Cypher helpers.
No network, no DB: graphrag records are faked with dicts, LLMs and drivers with small stand-ins."""

from __future__ import annotations

import asyncio
import json
import re
from types import SimpleNamespace

import neo4j
import pytest

from kgx.memory import retrieval as R

# ---------------------------------------------------------------------------------------------
# Scope
# ---------------------------------------------------------------------------------------------


def test_scope_for_follows_the_conversation_module_conventions():
    assert R.scope_for("beam:15") == R.Scope("beam:15", "beam-user-15")
    assert R.scope_for("dolphin:alex") == R.Scope("dolphin:alex", "dolphin-alex")
    assert R.scope_for("nb23/beam:15") == R.Scope("nb23/beam:15", "nb23/beam-user-15")
    with pytest.raises(ValueError):
        R.scope_for("state:travel")


def test_scope_filters_and_params_carry_both_keys():
    s = R.Scope("beam:16", "beam-user-16")
    assert s.filters(current=True) == {"source": "beam:16", "user_id": "beam-user-16", "current": True}
    assert s.params(k=10) == {"source": "beam:16", "user_id": "beam-user-16", "k": 10}


# ---------------------------------------------------------------------------------------------
# SEARCH path detection and the filterable-properties fix
# ---------------------------------------------------------------------------------------------


def test_search_path_reads_graphrag_log_lines():
    assert R.search_path(["Filter properties ['source'] not declared as filterable on index"]) == "procedure (not filterable)"
    assert R.search_path(["Filters are not compatible with SEARCH clause in-index filtering"]) == "procedure (operator)"
    assert R.search_path(["SEARCH clause failed; falling back"]) == "SEARCH → error → procedure"
    filtered = ("VectorRetriever Cypher query: CYPHER 25 MATCH (node:`Memory`) SEARCH node IN (VECTOR INDEX `m` FOR $v "
                "WHERE node.source = $param_0 LIMIT $top_k * $effective_search_ratio) SCORE AS score")
    plain = "VectorRetriever Cypher query: CYPHER 25 MATCH (node:`Memory`) SEARCH node IN (VECTOR INDEX `m` FOR $v LIMIT $top_k) SCORE"
    assert R.search_path([filtered]) == "SEARCH (in-index filter)"
    assert R.search_path([plain]) == "SEARCH (no filter)"
    assert R.search_path(["VectorRetriever Cypher query: MATCH (node:`Memory`) WHERE node.embedding IS NOT NULL"]) == "procedure"


def test_enable_in_index_filters_reads_the_properties_column(monkeypatch):
    class Drv:
        def execute_query(self, cypher, params):
            assert params == {"name": "memory_embedding"}
            return [{"properties": ["embedding", "user_id", "source", "kind", "current"], "options": {"indexConfig": {}}}], None, None

    r = SimpleNamespace(index_name="memory_embedding", _filterable_properties=[])
    assert R.enable_in_index_filters(r, Drv()) == ["user_id", "source", "kind", "current"]
    assert r._filterable_properties == ["user_id", "source", "kind", "current"]
    hybrid = SimpleNamespace(vector_index_name="memory_embedding")
    assert R.index_name_of(hybrid) == "memory_embedding"


# ---------------------------------------------------------------------------------------------
# Lucene
# ---------------------------------------------------------------------------------------------


def test_lucene_escape_makes_a_question_literal():
    assert R.lucene_escape("What is my budget?") == r"What is my budget\?"
    assert R.lucene_escape('size: 11 "half" (or 11.5)/day') == r'size\: 11 \"half\" \(or 11.5\)\/day'
    assert R.lucene_escape("Nike AND Adidas OR NOT Puma") == "Nike and Adidas or not Puma"
    assert R.lucene_escape("a && b || c") == r"a \&& b \|| c"
    assert R.lucene_escape("plain words") == "plain words"


# ---------------------------------------------------------------------------------------------
# Formatters: what each item covers
# ---------------------------------------------------------------------------------------------


def test_format_memory_line_and_covers():
    rec = {"node": {"statement": "The user's budget is $650.", "kind": "fact", "observed_at": "2024-06-20",
                    "current": False, "evidence": ["beam15:t212"], "source": "beam:15", "user_id": "beam-user-15"},
           "elementId": "4:x:1", "score": 0.91}
    item = R.format_memory(rec)
    assert item.content == "[fact · 2024-06-20 · superseded] The user's budget is $650."
    assert item.metadata == {"covers": ["beam15:t212"], "source": "beam:15", "user_id": "beam-user-15", "key": "4:x:1", "score": 0.91}


def test_format_message_and_entity():
    m = R.format_message({"node": {"id": "beam15:t3", "role": "user", "ts": "2024-03-12T00:00:00", "text": "hi",
                                   "source": "beam:15", "user_id": "u"}, "score": 0.5})
    assert m.content == "[2024-03-12 · user] hi" and m.metadata["covers"] == ["beam15:t3"]
    e = R.format_entity({"node": {"name": "Foot Locker", "description": "a store", "source": "beam:15", "user_id": "u"},
                         "nodeLabels": ["__Entity__", "__KGBuilder__", "Organization"], "covers": ["beam15:t1", "beam15:t1", "beam15:t9"]})
    assert e.content == "Foot Locker (Organization): a store"
    assert e.metadata["covers"] == ["beam15:t1", "beam15:t9"]  # de-duplicated, order kept


def test_format_context_renders_every_template_field_and_covers_what_it_renders():
    rec = {
        "memory": {"statement": "Budget is $600.", "kind": "fact", "observed_at": "2024-06-20", "current": False,
                   "evidence": ["t1"], "source": "beam:15", "user_id": "u"},
        "superseded_by": [{"statement": "Budget is $650.", "observed_at": "2024-08-05", "evidence": ["t9"]}],
        "supersedes": [{"statement": "Budget is $200.", "observed_at": "2024-03-12", "evidence": ["t0"]}],
        "evidence": [{"id": "t1", "role": "user", "ts": "2024-06-20T00:00:00", "text": "my budget is 600"}],
        "replies": [{"id": "t2", "role": "assistant", "ts": "2024-06-20T00:00:00", "text": "noted"}],
        "related": [{"statement": "Prefers Adidas.", "kind": "preference", "observed_at": "2024-04-02", "current": True, "evidence": ["t5"]}],
        "topics": [{"label": "Sneakers", "summary": "All about shoes."}],
        "key": "4:x:2", "score": 0.8,
    }
    item = R.format_context(rec)
    lines = item.content.splitlines()
    assert lines[0] == "[fact] was (2024-06-20): Budget is $600. → now (2024-08-05): Budget is $650."
    assert "    was (2024-03-12): Budget is $200." in lines
    assert any(l.startswith("    said [2024-06-20 · user] my budget is 600") for l in lines)
    assert any(l.startswith("    reply [2024-06-20 · assistant] noted") for l in lines)
    assert any(l.startswith("    also [preference · 2024-04-02] Prefers Adidas.") for l in lines)
    assert lines[-1] == "    topic «Sneakers»: All about shoes."
    assert item.metadata["covers"] == ["t1", "t9", "t0", "t2", "t5"]
    assert item.metadata["key"] == "4:x:2"


def test_format_context_with_only_a_memory():
    item = R.format_context({"memory": {"statement": "S.", "kind": "goal", "observed_at": "2024-01-01", "current": True,
                                        "evidence": ["a", "b"]}, "score": 1.0})
    assert item.content == "[goal · 2024-01-01] S." and item.metadata["covers"] == ["a", "b"]


@pytest.mark.parametrize("name", list(R.TEMPLATES))
def test_templates_aggregate_one_row_per_node_and_order_by_score(name):
    tpl = R.TEMPLATES[name]
    assert tpl.strip().endswith("ORDER BY score DESC")
    assert "AS memory" in tpl and "elementId(node) AS key" in tpl
    # never the whole node: the analytic layer's 128-float fastrp would ride along
    assert "node {.*" not in tpl and "fastrp" not in tpl


def test_traversing_templates_scope_what_they_reach():
    assert "other.source = node.source AND other.user_id = node.user_id" in R.MEMORY_NEIGHBOURS
    assert "$source" in R.HYBRID_SCOPED and "$user_id" in R.HYBRID_SCOPED and "LIMIT $k" in R.HYBRID_SCOPED


# ---------------------------------------------------------------------------------------------
# The harness
# ---------------------------------------------------------------------------------------------


def _item(covers, source="beam:15", content="x y"):
    return R.Item(content=content, covers=tuple(covers), source=source)


def test_score_ranking_recall_hit_rr_tokens_foreign():
    items = [_item(["a"]), _item(["g1", "b"], source="nb23/beam:15"), _item(["g2"]), _item(["g1"])]
    row = R.score_ranking(items, {"g1", "g2", "g3"}, ks=(1, 2, 4), source="beam:15", count_tokens=lambda s: len(s.split()))
    assert row["recall@1"] == 0 and row["hit@1"] == 0
    assert row["recall@2"] == pytest.approx(1 / 3) and row["hit@2"] == 1
    assert row["recall@4"] == pytest.approx(2 / 3)
    assert row["rr"] == pytest.approx(1 / 2) and row["rr_k"] == 4
    assert row["tokens@1"] == 2 and row["tokens@4"] == 8
    assert row["foreign@2"] == pytest.approx(1 / 2) and row["foreign@4"] == pytest.approx(1 / 4)
    assert row["unknown@4"] == 0
    assert row["covered@4"] == 4 and row["n_items"] == 4 and row["n_gold"] == 3


def test_score_ranking_reports_items_without_a_partition_as_unknown():
    items = [_item(["a"], source=None), _item(["b"]), _item(["c"], source="beam:16")]
    row = R.score_ranking(items, {"z"}, ks=(3,), source="beam:15", count_tokens=len)
    assert row["unknown@3"] == pytest.approx(1 / 3) and row["foreign@3"] == pytest.approx(1 / 3)
    # without a scope to compare against, nothing is foreign or unknown
    row = R.score_ranking(items, {"z"}, ks=(3,), count_tokens=len)
    assert row["unknown@3"] == 0 and row["foreign@3"] == 0


def test_rr_counts_only_the_top_max_k():
    items = [_item(["x"])] * 5 + [_item(["g"])]
    assert R.score_ranking(items, {"g"}, ks=(1, 5), count_tokens=len)["rr"] == 0.0
    assert R.score_ranking(items, {"g"}, ks=(1, 6), count_tokens=len)["rr"] == pytest.approx(1 / 6)


def test_score_ranking_with_fewer_items_than_k_and_no_hit():
    row = R.score_ranking([_item(["a"])], {"g"}, ks=(5,), count_tokens=len)
    assert row["recall@5"] == 0 and row["rr"] == 0 and row["foreign@5"] == 0
    empty = R.score_ranking([], {"g"}, ks=(5,), count_tokens=len)
    assert empty["foreign@5"] == 0 and empty["tokens@5"] == 0


def test_as_item_reads_graphrag_items():
    from neo4j_graphrag.types import RetrieverResultItem

    it = R.as_item(RetrieverResultItem(content="c", metadata={"covers": ["m1"], "source": "s", "user_id": "u", "key": "k", "score": 0.2}))
    assert it == R.Item("c", ("m1",), "s", "u", "k", 0.2)
    assert R.as_item(RetrieverResultItem(content="c", metadata=None)).covers == ()


def test_evaluate_scores_every_target_and_records_errors():
    scope = R.Scope("beam:15", "beam-user-15")
    targets = [R.Target("t1", "beam", "knowledge_update", R.Query("q1", scope), frozenset({"g"})),
               R.Target("t2", "beam", "summarization", R.Query("boom", scope), frozenset({"g"}))]

    def fn(query):
        if query.text == "boom":
            raise RuntimeError("no index")
        assert query.scope == scope
        return [_item(["x"]), _item(["g"])]

    df = R.evaluate(fn, targets, ks=(1, 2), name="fake", count_tokens=len)
    assert list(df.target) == ["t1", "t2"] and set(df.config) == {"fake"}
    assert df.loc[0, "recall@2"] == 1.0 and df.loc[0, "rr"] == 0.5 and df.loc[0, "error"] == ""
    assert df.loc[1, "recall@2"] == 0.0 and df.loc[1, "error"].startswith("RuntimeError: no index")
    s = R.summarize(df, by=("config",), ks=(2,))
    assert s.loc["fake", "recall@2"] == 0.5 and s.loc["fake", "errors"] == 1 and s.loc["fake", "n"] == 2
    assert s.loc["fake", "MRR@2"] == 0.25
    with pytest.raises(RuntimeError):
        R.evaluate(fn, targets, ks=(1,), count_tokens=len, catch=False)


def test_beam_and_dolphin_targets_build_gold_ids(monkeypatch):
    from kgx import bench

    conv = SimpleNamespace(probes=[
        bench.Probe("abstention", 0, "q?", "a", ["r"], []),
        bench.Probe("knowledge_update", 1, "What now?", "a", ["r1", "r2"], [34, 56]),
    ])
    monkeypatch.setattr(bench, "beam_conversation", lambda cid: conv)
    ts = R.beam_targets(["15"], embed=lambda text: [float(len(text))])
    assert len(ts) == 1
    t = ts[0]
    assert t.id == "beam:15/knowledge_update#1" and t.group == "knowledge_update"
    assert t.gold == frozenset({"beam15:t34", "beam15:t56"}) and t.query.vector == [9.0]
    assert t.query.scope == R.Scope("beam:15", "beam-user-15") and t.meta["rubric"] == ["r1", "r2"]

    facts = [bench.DolphinFact("alex", 1, "f1", ["000001"], ["000002"]), bench.DolphinFact("alex", 2, "f2", ["000003"], [])]
    tests = [bench.DolphinTest("alex", "007", "2028-01-01", "do it", [1, 2], [], {})]
    monkeypatch.setattr(bench, "dolphin_slice", lambda persona, n: {"facts": facts, "tests": tests, "messages": []})
    d = R.dolphin_targets()
    assert d[0].gold == frozenset({"dolphin-alex:m000001", "dolphin-alex:m000002", "dolphin-alex:m000003"})
    assert d[0].group == "007" and d[0].query.scope.user_id == "dolphin-alex" and d[0].query.vector is None


# ---------------------------------------------------------------------------------------------
# ScopedRetriever
# ---------------------------------------------------------------------------------------------


class _FakeDriver:
    def __init__(self):
        self._pool = SimpleNamespace(pool_config=SimpleNamespace(user_agent=None))


class _Inner:
    def __init__(self, kind):
        self.driver = _FakeDriver()
        self.kind = kind
        self.seen = []

    def get_result_formatter(self):
        return lambda rec: R.RetrieverResultItem(content=str(rec["n"]))


class _Vector(_Inner):
    def get_search_results(self, query_vector=None, query_text=None, top_k=5, effective_search_ratio=1, filters=None):
        self.seen.append(dict(query_vector=query_vector, query_text=query_text, top_k=top_k, filters=filters))
        return R.RawSearchResult(records=[neo4j.Record({"n": i}) for i in range(top_k)], metadata={"query_vector": query_vector})


class _HybridCypher(_Inner):
    def get_search_results(self, query_text, query_vector=None, top_k=5, effective_search_ratio=1, query_params=None,
                           ranker="naive", alpha=None):
        self.seen.append(dict(query_text=query_text, top_k=top_k, query_params=query_params, ranker=ranker, alpha=alpha,
                              query_vector=query_vector))
        return R.RawSearchResult(records=[neo4j.Record({"n": i}) for i in range(query_params["k"])])


class _T2C(_Inner):
    def get_search_results(self, query_text, prompt_params=None):
        self.seen.append(dict(query_text=query_text, prompt_params=prompt_params))
        return R.RawSearchResult(records=[neo4j.Record({"n": 1})], metadata={"cypher": "RETURN 1"})


def test_scoped_retriever_binds_filters_for_vector_retrievers():
    inner = _Vector("v")
    s = R.ScopedRetriever(inner, R.Scope("beam:15", "beam-user-15"), filters={"current": True}, vectors={"hello": [0.1, 0.2]})
    res = s.search(query_text="hello", top_k=3)
    assert [i.content for i in res.items] == ["0", "1", "2"]
    assert inner.seen[-1]["filters"] == {"source": "beam:15", "user_id": "beam-user-15", "current": True}
    assert inner.seen[-1]["query_vector"] == [0.1, 0.2] and inner.seen[-1]["query_text"] is None  # one of the two
    assert res.metadata["scope"] == "beam:15" and s.calls == [{"query_text": "hello", "top_k": 3}]


def test_scoped_retriever_overfetches_hybrid_cypher_and_escapes():
    inner = _HybridCypher("h")
    s = R.ScopedRetriever(inner, R.Scope("dolphin:alex", "dolphin-alex"), overfetch=10, escape=True,
                          search_kwargs={"ranker": "linear", "alpha": 0.75})
    res = s.get_search_results("What now?", top_k=4)
    seen = inner.seen[-1]
    assert seen["top_k"] == 40 and seen["query_params"] == {"source": "dolphin:alex", "user_id": "dolphin-alex", "k": 4}
    assert seen["query_text"] == r"What now\?" and seen["ranker"] == "linear" and seen["alpha"] == 0.75
    assert len(res.records) == 4


def test_scoped_retriever_passes_the_user_to_text2cypher_prompts():
    inner = _T2C("t")
    s = R.ScopedRetriever(inner, R.Scope("beam:17", "beam-user-17"))
    s.get_search_results("How many goals?")
    assert inner.seen[-1]["prompt_params"] == {"user_id": "beam-user-17", "source": "beam:17"}


def test_scoped_retriever_tool_exposes_only_query_text_and_top_k():
    tool = R.ScopedRetriever(_Vector("v"), R.Scope("beam:15", "beam-user-15")).convert_to_tool(
        name="search", description="d", parameter_descriptions={"query_text": "what", "top_k": "how many"})
    params = tool.get_parameters()
    assert set(params["properties"]) == {"query_text", "top_k"}
    assert params["required"] == ["query_text"]


# ---------------------------------------------------------------------------------------------
# Rubric judge
# ---------------------------------------------------------------------------------------------


class _FakeLLM:
    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    async def ainvoke(self, messages, response_format=None):
        self.calls.append((messages, response_format))
        return SimpleNamespace(content=json.dumps(self.payload))


def test_judge_rubric_prompt_and_parse():
    llm = _FakeLLM({"items": [{"item": 1, "verdict": "met", "reason": "ok"}, {"item": 2, "verdict": "partial", "reason": "half"}]})
    v = asyncio.run(R.judge_rubric(llm, "How many sizes?", "Two: 11 and 11.5", ["states two sizes", "names 11 and 11.5"]))
    assert [x.verdict for x in v.items] == ["met", "partial"]
    messages, fmt = llm.calls[0]
    assert fmt is R.RubricVerdict and messages[0]["content"] == R.RUBRIC_SYSTEM
    assert "1. states two sizes\n2. names 11 and 11.5" in messages[1]["content"]
    assert messages[1]["content"].endswith("ANSWER:\nTwo: 11 and 11.5")
    assert R.rubric_score(v, 2) == pytest.approx(0.75)


def test_judge_rubric_skips_an_empty_rubric():
    llm = _FakeLLM({})
    assert asyncio.run(R.judge_rubric(llm, "q", "a", [])).items == [] and llm.calls == []


def test_rubric_score_counts_missing_items_as_zero_and_duplicates_once():
    v = R.RubricVerdict(items=[R.RubricItem(item=1, verdict="met", reason=""), R.RubricItem(item=1, verdict="missed", reason=""),
                               R.RubricItem(item=7, verdict="met", reason="")])
    assert R.rubric_score(v, 3) == pytest.approx(1 / 3)
    assert R.rubric_score(R.RubricVerdict(items=[]), 0) != R.rubric_score(R.RubricVerdict(items=[]), 0)  # nan


def test_rubric_models_are_strict_schema_compatible():
    schema = R.RubricVerdict.model_json_schema()
    item = schema["$defs"]["RubricItem"]
    assert item["additionalProperties"] is False and set(item["required"]) == {"item", "verdict", "reason"}
    assert schema["additionalProperties"] is False


# ---------------------------------------------------------------------------------------------
# Text2Cypher helpers
# ---------------------------------------------------------------------------------------------


def test_compare_rows_categories():
    exp = [{"s": "a"}, {"s": "b"}]
    assert R.compare_rows(exp, [{"x": "b"}, {"x": "a"}]) == "exact"
    assert R.compare_rows(exp, [{"s": "a", "d": "2024"}, {"s": "b", "d": "2025"}]) == "superset"
    assert R.compare_rows(exp, [{"s": "a"}]) == "subset"
    assert R.compare_rows(exp, [{"s": "a"}, {"s": "c"}]) == "overlap"
    assert R.compare_rows(exp, [{"s": "z"}]) == "differ"
    assert R.compare_rows(exp, []) == "empty"
    assert R.compare_rows([{"n": 40}], [{"count(m)": 40}]) == "exact"
    assert R.compare_rows([{"l": ["a", "b"]}], [{"l": ["a", "b"]}]) == "exact"


def test_t2c_prompt_and_examples_fit_the_template():
    from neo4j_graphrag.generation.prompts import Text2CypherTemplate

    text = Text2CypherTemplate(template=R.T2C_PROMPT).format(schema="S", examples="E", query_text="Q?", user_id="beam-user-15",
                                                                 source="beam:15")
    assert "user_id is 'beam-user-15'" in text and "{user_id: 'beam-user-15', source: 'beam:15'}" in text and "Q?" in text
    assert all("$" not in e for e in R.T2C_EXAMPLES)  # literals only: the retriever passes no parameters
    for label in ("Memory", "Message", "Session", "TopicSummary", "SUPERSEDES", "HAS_MEMORY"):
        assert label in R.MEMORY_SCHEMA_TEXT


# ---------------------------------------------------------------------------------------------
# Qdrant points
# ---------------------------------------------------------------------------------------------


def test_qdrant_points_have_stable_uuid_ids_and_the_join_payload():
    rows = [{"eid": "4:abc:1", "embedding": [0.1, 0.2], "statement": "S", "source": "beam:15", "user_id": "u", "kind": "fact",
             "current": True}]
    (p,) = R.qdrant_points(rows)
    assert p.id == R.point_id("4:abc:1") and re.fullmatch(r"[0-9a-f-]{36}", p.id)
    assert p.vector == [0.1, 0.2]
    assert p.payload == {"eid": "4:abc:1", "statement": "S", "source": "beam:15", "user_id": "u", "kind": "fact", "current": True}


def test_summarize_groups_means_medians_and_names_mrr_by_depth():
    import pandas as pd

    df = pd.DataFrame([
        {"config": "a", "dataset": "beam", "recall@5": 1.0, "hit@5": 1.0, "rr": 1.0, "rr_k": 20, "tokens@5": 10,
         "foreign@5": 0.0, "ms": 1.0, "error": ""},
        {"config": "a", "dataset": "beam", "recall@5": 0.0, "hit@5": 0.0, "rr": 0.0, "rr_k": 20, "tokens@5": 30,
         "foreign@5": 0.5, "ms": 3.0, "error": "x"},
        {"config": "a", "dataset": "dolphin", "recall@5": 0.5, "hit@5": 1.0, "rr": 0.5, "rr_k": 20, "tokens@5": 20,
         "foreign@5": 0.0, "ms": 2.0, "error": ""},
    ])
    out = R.summarize(df, ks=(5,), extra=["foreign@5"])
    beam = out.loc[("a", "beam")]
    assert beam["recall@5"] == 0.5 and beam["MRR@20"] == 0.5 and beam["tokens@5"] == 20 and beam["foreign@5"] == 0.25
    assert beam["ms (median)"] == 2.0 and beam["errors"] == 1 and beam["n"] == 2
    assert out.loc[("a", "dolphin"), "n"] == 1
    assert "MRR" not in out.columns  # always named with its depth


# ---------------------------------------------------------------------------------------------
# The empty-filter guard
# ---------------------------------------------------------------------------------------------


def _empty_filter_error():
    return neo4j.exceptions.DatabaseError._hydrate_neo4j(
        code="Neo.DatabaseError.Statement.ExecutionFailed", message="Index 33554431 out of bounds for length 55")


class _FakeVectorBase:
    """Behaves like graphrag on this server: SEARCH (filterable properties known) raises for an empty scope."""

    def __init__(self):
        self._filterable_properties = ["user_id", "source"]
        self.paths = []

    def get_search_results(self, query_vector=None, query_text=None, top_k=5, effective_search_ratio=1, filters=None):
        path = "search" if self._filterable_properties else "procedure"
        self.paths.append(path)
        if path == "search" and filters and filters.get("source") == "empty":
            raise _empty_filter_error()
        return R.RawSearchResult(records=[], metadata={"path": path})


def test_empty_filter_error_is_recognised_narrowly():
    assert R.is_empty_filter_error(_empty_filter_error())
    other = neo4j.exceptions.DatabaseError._hydrate_neo4j(code="Neo.DatabaseError.General.UnknownError", message="boom")
    assert not R.is_empty_filter_error(other)
    assert not R.is_empty_filter_error(RuntimeError("Index 1 out of bounds"))


def test_guarded_retriever_retries_an_empty_scope_on_the_procedure_path():
    import inspect

    cls = R.guarded_class(_FakeVectorBase)
    assert cls is R.guarded_class(_FakeVectorBase)  # one subclass per base
    r = cls()
    res = r.get_search_results(query_vector=[0.1], filters={"source": "empty", "user_id": "u"})
    assert res.records == [] and res.metadata["path"] == "procedure" and r.paths == ["search", "procedure"]
    assert r.empty_filter_retries == 1 and r._filterable_properties == ["user_id", "source"]  # restored
    r.get_search_results(query_vector=[0.1], filters={"source": "beam:15"})
    assert r.paths[-1] == "search" and r.empty_filter_retries == 1
    # the signature graphrag's tool conversion and ScopedRetriever inspect is the base class's
    assert list(inspect.signature(r.get_search_results).parameters) == [
        "query_vector", "query_text", "top_k", "effective_search_ratio", "filters"]


def test_guarded_retriever_reraises_other_errors_and_unfiltered_ones():
    class Base(_FakeVectorBase):
        def get_search_results(self, query_vector=None, query_text=None, top_k=5, effective_search_ratio=1, filters=None):
            raise _empty_filter_error() if filters is None else ValueError("bad")

    r = R.guarded_class(Base)()
    with pytest.raises(neo4j.exceptions.DatabaseError):
        r.get_search_results(query_vector=[0.1])          # no filters: nothing to fall back from
    with pytest.raises(ValueError):
        r.get_search_results(query_vector=[0.1], filters={"source": "x"})


def test_scoped_retriever_caps_text2cypher_rows_at_top_k():
    class ManyRows(_T2C):
        def get_search_results(self, query_text, prompt_params=None):
            return R.RawSearchResult(records=[neo4j.Record({"n": i}) for i in range(300)], metadata={"cypher": "RETURN 1"})

    res = R.ScopedRetriever(ManyRows("t"), R.Scope("dolphin:alex", "dolphin-alex")).get_search_results("topics?", top_k=7)
    assert len(res.records) == 7 and res.metadata["rows"] == 300 and res.metadata["cypher"] == "RETURN 1"


def test_scoped_retriever_escape_embeds_the_original_text_when_no_vector_is_known():
    inner = _HybridCypher("h")
    seen = []
    inner.embedder = SimpleNamespace(embed_query=lambda text: seen.append(text) or [0.5])
    s = R.ScopedRetriever(inner, R.Scope("beam:15", "beam-user-15"), escape=True, vectors={"known?": [0.9]})
    s.get_search_results("a rewritten query?", top_k=2)
    assert inner.seen[-1]["query_text"] == r"a rewritten query\?" and inner.seen[-1]["query_vector"] == [0.5]
    assert seen == ["a rewritten query?"]  # embedded unescaped
    s.get_search_results("known?", top_k=2)
    assert inner.seen[-1]["query_vector"] == [0.9] and seen == ["a rewritten query?"]
