"""kgx.memory.schemas without a database or an LLM."""

from __future__ import annotations

import asyncio
import json

import pytest
from neo4j_graphrag.components.graph_pruning import GraphPruning
from neo4j_graphrag.components.schema import GraphSchema
from neo4j_graphrag.components.types import Neo4jGraph, Neo4jNode, Neo4jRelationship
from neo4j_graphrag.exceptions import SchemaValidationError
from pydantic import ValidationError

from kgx.memory import schemas as S
from kgx.memory.schema import MEMORY_LABELS, MemoryExtraction, graph_schema


def test_graph_schema_additional_sets_type_level_flags():
    strict, loose = graph_schema(), graph_schema(additional=True)
    assert not any(n.additional_properties for n in strict.node_types)
    assert all(n.additional_properties for n in loose.node_types)
    assert loose.additional_node_types and loose.additional_patterns and loose.additional_relationship_types


def test_memory_schema_constraints_and_episodic_layer():
    s = S.memory_schema()
    assert s.key_property_names_for_node("Message") == {"id"}
    assert s.uniqueness_property_names_for_node("User") == {"id"}
    assert all(s.existence_property_names_for_node(lb) == {"statement"} for lb in MEMORY_LABELS.values())
    assert ("Message", "IN_SESSION", "Session") in s.patterns
    bare = S.memory_schema(episodic=False)
    assert bare.node_type_from_label("Message") is None
    assert bare.key_property_names_for_node("Message") == set()


def test_revalidate_runs_validators_where_model_copy_does_not():
    s = S.memory_schema(constraints=False)
    bad = {"type": "UNIQUENESS", "node_type": "User", "property_names": ["email"]}
    copied = s.model_copy(update={"constraints": (bad,)})  # pydantic skips validation
    assert copied.constraints == (bad,)
    with pytest.raises(SchemaValidationError):
        S.with_constraints(s, [bad])


def test_with_flags_sets_type_level_properties():
    s = S.with_flags(S.memory_schema(), node_types=True, properties=True)
    assert s.additional_node_types and all(n.additional_properties for n in s.node_types)
    with pytest.raises(ValidationError):
        S.with_flags(S.memory_schema(), relationship_types=True, patterns=False)


def test_diff_ignores_case_and_reports_sides():
    a = GraphSchema.model_validate({"node_types": ["Person", "Product"], "relationship_types": ["WORKS_AT"],
                                    "patterns": [("Person", "WORKS_AT", "Product")]})
    b = GraphSchema.model_validate({"node_types": ["person", "Shoe"], "relationship_types": ["works_at", "OWNS"],
                                    "patterns": [("person", "OWNS", "Shoe")]})
    d = S.diff(a, b)
    assert d.nodes.shared == ["Person"] and d.nodes.only_a == ["Product"] and d.nodes.only_b == ["Shoe"]
    assert d.relationships.only_b == ["OWNS"]
    assert d.patterns.shared == []
    assert d.properties["Person"].shared == ["name"]
    assert S.diff(a, b, ignore_case=False).nodes.shared == []
    rows = {r["what"]: r for r in d.summary()}
    assert rows["node labels"]["shared"] == 1 and rows["node labels"]["only learned"] == 1


def test_mermaid_er_marks_constraints_and_groups():
    s = S.memory_schema()
    text = S.to_mermaid(s, groups={"Memory": list(MEMORY_LABELS.values())})
    assert text.startswith("erDiagram")
    assert "STRING id PK" in text  # Message KEY
    assert "STRING id UK" in text  # User UNIQUENESS
    assert 'STRING statement "NOT NULL"' in text
    assert text.count('"HAS_MEMORY"') == 1  # six kinds collapsed into one edge
    assert "Preference" not in text
    flow = S.to_mermaid(s, style="flowchart", include=["User"])
    assert flow.startswith("flowchart LR") and "-->|HAS_MEMORY|" in flow and "IN_SESSION" not in flow


def test_constraint_ddl_renames_and_types():
    s = S.memory_schema()
    ddl = {(d.kind, d.label): d for d in S.constraint_ddl(s, rename=lambda x: "Nb20" + x, property_types=True)}
    assert ddl[("KEY", "Nb20Message")].cypher.endswith("REQUIRE n.`id` IS NODE KEY")
    assert "IS UNIQUE" in ddl[("UNIQUENESS", "Nb20User")].cypher
    assert "IS NOT NULL" in ddl[("EXISTENCE", "Nb20Preference")].cypher
    assert any(d.kind == "PROPERTY_TYPE" and "IS :: INTEGER" in d.cypher for d in ddl.values())
    composite = GraphSchema.model_validate({
        "node_types": [{"label": "A", "properties": [{"name": "x", "type": "STRING"}, {"name": "y", "type": "STRING"}]}],
        "relationship_types": [{"label": "R", "properties": [{"name": "k", "type": "STRING"}]}],
        "constraints": [{"type": "UNIQUENESS", "node_type": "A", "property_names": ["x", "y"]},
                        {"type": "KEY", "relationship_type": "R", "property_names": ["k"]}]})
    c = S.constraint_ddl(composite, if_not_exists=False)
    assert c[0].cypher.endswith("REQUIRE (n.`x`, n.`y`) IS UNIQUE") and "IF NOT EXISTS" not in c[0].cypher
    assert c[1].cypher.endswith("FOR ()-[r:`R`]-() REQUIRE r.`k` IS RELATIONSHIP KEY")


def test_pruning_rows_and_coverage():
    s = S.memory_schema(episodic=False)
    g = Neo4jGraph(
        nodes=[Neo4jNode(id="1", label="Preference", properties={"aspect": "brand"}),
               Neo4jNode(id="2", label="Mood", properties={"name": "happy"}),
               Neo4jNode(id="3", label="Product", properties={"name": "Nike", "colour": "red"})],
        relationships=[Neo4jRelationship(start_node_id="3", end_node_id="2", type="ABOUT")],
    )
    res = asyncio.run(GraphPruning().run(g, s))
    counts = S.pruning_counts(res.pruning_stats)
    assert counts[("node", "MISSING_REQUIRED_PROPERTY")] == 1
    assert counts[("node", "NOT_IN_SCHEMA")] == 1
    assert counts[("property", "NOT_IN_SCHEMA")] == 1
    assert counts[("relationship", "INVALID_START_OR_END_NODE")] == 1
    cov = {r["id"]: r for r in S.property_coverage(g, s)}
    assert cov["1"]["present"] == 1 and "statement" in cov["1"]["missing"]
    assert cov["3"]["undeclared"] == ["colour"] and "2" not in cov


def test_counts_raw_and_schema():
    raw = {"node_types": [{"label": "A", "properties": [{"name": "x", "type": "STRING"}]}, {"label": "A", "properties": []}],
           "relationship_types": [], "patterns": [{"source": "A", "relationship": "R", "target": "A"}], "constraints": []}
    assert S.raw_counts(raw) == {"node types": 2, "relationship types": 0, "patterns": 1, "properties": 1, "constraints": 0}
    assert S.schema_counts(S.memory_schema())["constraints"] == 9


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class _FakeLLM:
    supports_structured_output = True
    model_name = "fake"

    def invoke(self, *args, **kwargs):
        return _FakeResponse("{}")

    async def ainvoke(self, *args, **kwargs):
        return _FakeResponse('{"a": 1}')


def test_recording_llm_passes_through_and_records():
    rec = S.RecordingLLM(_FakeLLM())
    assert rec.supports_structured_output and rec.model_name == "fake"
    rec.invoke("hi")
    asyncio.run(rec.ainvoke([], response_format=MemoryExtraction))
    assert [c["response_format"] for c in rec.calls] == [None, "MemoryExtraction"]
    assert json.loads(rec.calls[1]["content"]) == {"a": 1}


def test_response_format_payload_is_strict():
    p = S.response_format_payload(MemoryExtraction)
    assert p["json_schema"]["strict"] is True and p["json_schema"]["name"] == "MemoryExtraction"
    assert p["json_schema"]["schema"]["additionalProperties"] is False


def test_type_mapping_existing_graph_extractor():
    ex = S.existing_graph_extractor(driver=None)
    d = ex._to_schema_entity_dict("M", [{"property": "ts", "type": "DATE_TIME"}, {"property": "l", "type": "LOCAL_DATE_TIME"},
                                         {"property": "t", "type": "TIME"}, {"property": "s", "type": "STRING"}])
    assert [p["type"] for p in d["properties"]] == ["ZONED_DATETIME", "LOCAL_DATETIME", "ZONED_TIME", "STRING"]
    GraphSchema.model_validate({"node_types": [d]})


def test_subschema_filters_by_label():
    s = S.subschema(S.memory_schema(), lambda x: x in {"Message", "Session", "IN_SESSION", "NEXT_MESSAGE"})
    assert {n.label for n in s.node_types} == {"Message", "Session"}
    assert len(s.patterns) == 2 and S.schema_counts(s)["constraints"] == 2


def test_graph_schema_additional_relationship_flags():
    strict, loose = graph_schema(), graph_schema(additional=True)
    assert all(r.additional_properties for r in strict.relationship_types)  # no properties declared → forced True
    assert all(r.additional_properties for r in loose.relationship_types)
    assert not strict.additional_relationship_types and loose.additional_relationship_types


def test_mermaid_flowchart_with_groups():
    flow = S.to_mermaid(S.memory_schema(), style="flowchart", groups={"Memory": list(MEMORY_LABELS.values())})
    assert 'n_Memory["Memory<br/><small>' in flow
    assert flow.count("n_User -->|HAS_MEMORY| n_Memory") == 1
    assert "n_Preference" not in flow


def test_subschema_keeps_relationship_scoped_constraint():
    s = GraphSchema.model_validate({
        "node_types": [{"label": "A", "properties": [{"name": "x", "type": "STRING"}]},
                       {"label": "B", "properties": [{"name": "x", "type": "STRING"}]}],
        "relationship_types": [{"label": "R", "properties": [{"name": "k", "type": "STRING"}]}, "Q"],
        "patterns": [("A", "R", "A"), ("A", "Q", "B")],
        "constraints": [{"type": "UNIQUENESS", "relationship_type": "R", "property_names": ["k"]},
                        {"type": "UNIQUENESS", "node_type": "B", "property_names": ["x"]}]})
    sub = S.subschema(s, lambda x: x in {"A", "R"})
    assert [c.relationship_type for c in sub.constraints] == ["R"]
    assert [tuple(p) for p in sub.patterns] == [("A", "R", "A")]


def test_recording_llm_getattr_does_not_recurse():
    import copy

    rec = S.RecordingLLM(_FakeLLM())
    blank = S.RecordingLLM.__new__(S.RecordingLLM)
    with pytest.raises(AttributeError):
        blank.model_name
    assert copy.copy(rec).model_name == "fake"
