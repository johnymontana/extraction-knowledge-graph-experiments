"""Working with graphrag ``GraphSchema`` objects: build, compare, draw, apply (notebook 20).

:mod:`kgx.memory.schema` holds the memory *ontology*. This module holds the tools around a
``GraphSchema`` that the package does not ship:

* :func:`memory_schema` — the ontology plus the episodic layer (``Session``, ``Message``) and the
  constraints that make it a database design (KEY on ``Message.id``, UNIQUENESS on ``User.id`` and
  ``Session.id``, EXISTENCE on every memory's ``statement``).
* :func:`revalidate` / :func:`with_flags` / :func:`with_constraints` — ``GraphSchema`` is frozen and
  ``model_copy(update=...)`` skips its validators, so every change goes back through
  ``model_validate``.
* :func:`diff` — two schemas side by side: labels, relationship types, patterns, properties,
  constraints (a learned schema against the designed one).
* :func:`to_mermaid` — an ``erDiagram`` or ``flowchart`` generated from the object, with optional
  grouping (six memory kinds drawn as one box).
* :func:`constraint_ddl` — the schema's constraints as Cypher DDL, optionally relabelled so an
  experiment never touches shared labels.
* :func:`pruning_rows`, :func:`property_coverage` — ``PruningStats`` and declared-property
  coverage as plain rows for a DataFrame.
* :class:`RecordingLLM` — wraps a graphrag LLM and keeps every raw response, so the raw JSON a
  schema extractor received can be compared with the ``GraphSchema`` it returned.
* :func:`response_format_payload` — the exact ``response_format`` ``OpenAILLM`` sends for a
  Pydantic model.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from neo4j_graphrag.components.schema import GraphSchema

from kgx.memory.schema import ENTITY_TYPES, MEMORY_LABELS, graph_schema

# =============================================================================================
# Building
# =============================================================================================

#: The episodic layer, as node types the ontology does not declare (the lexical graph builder
#: writes them; a schema that wants constraints on them has to declare them).
EPISODIC_NODE_TYPES: list[dict[str, Any]] = [
    {"label": "Session", "description": "one conversation session",
     "properties": [{"name": "id", "type": "STRING"}, {"name": "title", "type": "STRING"},
                    {"name": "started_at", "type": "STRING", "description": "ISO timestamp"}]},
    {"label": "Message", "description": "one turn: what the user or assistant said",
     "properties": [{"name": "id", "type": "STRING"}, {"name": "role", "type": "STRING"},
                    {"name": "text", "type": "STRING"}, {"name": "ts", "type": "STRING", "description": "ISO timestamp"},
                    {"name": "position", "type": "INTEGER"}]},
]
EPISODIC_RELATIONSHIP_TYPES: list[dict[str, Any]] = [
    {"label": "IN_SESSION", "description": "a message belongs to a session"},
    {"label": "NEXT_MESSAGE", "description": "turn order inside a session"},
    {"label": "FROM_MESSAGE", "description": "an entity or memory was extracted from this message"},
]


def memory_constraints(*, episodic: bool = True) -> list[dict[str, Any]]:
    """The constraints the memory design wants, as ``ConstraintType`` dicts."""
    out: list[dict[str, Any]] = [{"type": "UNIQUENESS", "node_type": "User", "property_names": ["id"]}]
    if episodic:
        out += [
            {"type": "KEY", "node_type": "Message", "property_names": ["id"]},
            {"type": "UNIQUENESS", "node_type": "Session", "property_names": ["id"]},
        ]
    out += [{"type": "EXISTENCE", "node_type": label, "property_names": ["statement"]} for label in MEMORY_LABELS.values()]
    return out


def memory_schema(*, episodic: bool = True, constraints: bool = True, additional: bool = False) -> GraphSchema:
    """The designed memory schema: :func:`kgx.memory.schema.graph_schema` + episodic layer + constraints.

    ``episodic=False`` leaves out ``Session``/``Message`` — the schema to hand an extractor, which
    should not invent messages (graphrag's lexical graph builder writes them). ``User`` gains an
    ``id`` property in both, so the UNIQUENESS constraint has something to stand on.
    """
    base = graph_schema(additional=additional).model_dump(mode="json")
    for nt in base["node_types"]:
        if nt["label"] == "User":
            nt["properties"].insert(0, {"name": "id", "type": "STRING", "description": "stable user id"})
    if episodic:
        base["node_types"] += [{**nt, "additional_properties": additional} for nt in EPISODIC_NODE_TYPES]
        base["relationship_types"] += [{**rt, "additional_properties": True} for rt in EPISODIC_RELATIONSHIP_TYPES]
        base["patterns"] += [
            {"source": "Message", "relationship": "IN_SESSION", "target": "Session"},
            {"source": "Message", "relationship": "NEXT_MESSAGE", "target": "Message"},
        ]
        base["patterns"] += [
            {"source": label, "relationship": "FROM_MESSAGE", "target": "Message"}
            for label in [*MEMORY_LABELS.values(), *ENTITY_TYPES]
        ]
    base["constraints"] = memory_constraints(episodic=episodic) if constraints else []
    return GraphSchema.model_validate(_strip_deprecated(base))


def _strip_deprecated(data: dict[str, Any]) -> dict[str, Any]:
    """Drop ``required`` (deprecated) and ``property_name`` (deprecated) from a dumped schema."""
    for key in ("node_types", "relationship_types"):
        for t in data.get(key) or []:
            for p in t.get("properties") or []:
                p.pop("required", None)
    for c in data.get("constraints") or []:
        c.pop("property_name", None)
    return data


def schema_dict(schema: GraphSchema) -> dict[str, Any]:
    """A ``GraphSchema`` as a plain dict that ``GraphSchema.model_validate`` accepts again."""
    return _strip_deprecated(schema.model_dump(mode="json"))


def revalidate(schema: GraphSchema, **updates: Any) -> GraphSchema:
    """``schema`` with top-level fields replaced, *through the validators*.

    ``GraphSchema`` is frozen, and pydantic's ``model_copy(update=...)`` does not run validators,
    so a copy made that way can hold a constraint on an undefined property and nobody notices.
    """
    data = schema_dict(schema)
    data.update(updates)
    return GraphSchema.model_validate(_strip_deprecated(data))


def with_constraints(schema: GraphSchema, constraints: Iterable[Mapping[str, Any]], *, replace: bool = False) -> GraphSchema:
    current = [] if replace else schema_dict(schema)["constraints"]
    return revalidate(schema, constraints=[*current, *[dict(c) for c in constraints]])


def with_flags(
    schema: GraphSchema,
    *,
    node_types: bool | None = None,
    relationship_types: bool | None = None,
    patterns: bool | None = None,
    properties: bool | None = None,
) -> GraphSchema:
    """Set the ``additional_*`` flags. ``properties`` is per type, so it is applied to every type.

    Relationship types with no declared properties keep ``additional_properties=True`` whatever is
    asked: graphrag's ``RelationshipType`` validator forces it.
    """
    data = schema_dict(schema)
    for key, value in (("additional_node_types", node_types), ("additional_relationship_types", relationship_types),
                       ("additional_patterns", patterns)):
        if value is not None:
            data[key] = value
    if properties is not None:
        for key in ("node_types", "relationship_types"):
            for t in data[key]:
                t["additional_properties"] = properties
    return GraphSchema.model_validate(data)


# =============================================================================================
# Comparing
# =============================================================================================


def _key(label: str, ignore_case: bool) -> str:
    return re.sub(r"[\s_-]", "", label).lower() if ignore_case else label


@dataclass
class SetDiff:
    shared: list[str] = field(default_factory=list)
    only_a: list[str] = field(default_factory=list)
    only_b: list[str] = field(default_factory=list)

    @property
    def jaccard(self) -> float:
        n = len(self.shared) + len(self.only_a) + len(self.only_b)
        return len(self.shared) / n if n else 1.0


def _set_diff(a: Iterable[str], b: Iterable[str], ignore_case: bool) -> SetDiff:
    ka = {_key(x, ignore_case): x for x in a}
    kb = {_key(x, ignore_case): x for x in b}
    return SetDiff(
        shared=sorted(ka[k] for k in ka.keys() & kb.keys()),
        only_a=sorted(ka[k] for k in ka.keys() - kb.keys()),
        only_b=sorted(kb[k] for k in kb.keys() - ka.keys()),
    )


def _constraint_str(c: Any) -> str:
    scope = c.node_type or f"[{c.relationship_type}]"
    return f"{c.type} {scope}({', '.join(c.property_names)})"


@dataclass
class SchemaDiff:
    """``a`` (usually the designed schema) against ``b`` (usually a learned one)."""

    nodes: SetDiff
    relationships: SetDiff
    patterns: SetDiff
    constraints: SetDiff
    properties: dict[str, SetDiff]  # per shared node label (named as in ``a``)

    def summary(self) -> list[dict[str, Any]]:
        rows = []
        for name, d in (("node labels", self.nodes), ("relationship types", self.relationships),
                        ("patterns", self.patterns), ("constraints", self.constraints)):
            rows.append({"what": name, "shared": len(d.shared), "only designed": len(d.only_a),
                         "only learned": len(d.only_b), "jaccard": round(d.jaccard, 2)})
        props = SetDiff(
            shared=[f"{k}.{p}" for k, d in self.properties.items() for p in d.shared],
            only_a=[f"{k}.{p}" for k, d in self.properties.items() for p in d.only_a],
            only_b=[f"{k}.{p}" for k, d in self.properties.items() for p in d.only_b],
        )
        rows.append({"what": "properties (shared labels)", "shared": len(props.shared), "only designed": len(props.only_a),
                     "only learned": len(props.only_b), "jaccard": round(props.jaccard, 2)})
        return rows


def diff(a: GraphSchema, b: GraphSchema, *, ignore_case: bool = True) -> SchemaDiff:
    """Compare two schemas. ``ignore_case`` matches ``WorksAt``/``WORKS_AT``-style spelling variants."""
    nodes = _set_diff([n.label for n in a.node_types], [n.label for n in b.node_types], ignore_case)
    rels = _set_diff([r.label for r in a.relationship_types], [r.label for r in b.relationship_types], ignore_case)
    pat = lambda p: f"({p.source})-[{p.relationship}]->({p.target})"  # noqa: E731
    patterns = _set_diff([pat(p) for p in a.patterns], [pat(p) for p in b.patterns], ignore_case)
    constraints = _set_diff([_constraint_str(c) for c in a.constraints], [_constraint_str(c) for c in b.constraints], ignore_case)
    b_nodes = {_key(n.label, ignore_case): n for n in b.node_types}
    properties = {}
    for n in a.node_types:
        other = b_nodes.get(_key(n.label, ignore_case))
        if other is not None:
            properties[n.label] = _set_diff([p.name for p in n.properties], [p.name for p in other.properties], ignore_case)
    return SchemaDiff(nodes, rels, patterns, constraints, properties)


def schema_counts(schema: GraphSchema) -> dict[str, int]:
    return {
        "node types": len(schema.node_types),
        "relationship types": len(schema.relationship_types),
        "patterns": len(schema.patterns),
        "properties": sum(len(n.properties) for n in schema.node_types) + sum(len(r.properties) for r in schema.relationship_types),
        "constraints": len(schema.constraints),
    }


def raw_counts(raw: Mapping[str, Any]) -> dict[str, int]:
    """The same counts for a raw extraction dict (what the LLM returned, before graphrag's clean-up)."""
    nodes = [n for n in raw.get("node_types") or [] if isinstance(n, dict)]
    rels = [r for r in raw.get("relationship_types") or [] if isinstance(r, dict)]
    return {
        "node types": len(raw.get("node_types") or []),
        "relationship types": len(raw.get("relationship_types") or []),
        "patterns": len(raw.get("patterns") or []),
        "properties": sum(len(n.get("properties") or []) for n in nodes) + sum(len(r.get("properties") or []) for r in rels),
        "constraints": len(raw.get("constraints") or []),
    }


# =============================================================================================
# Drawing
# =============================================================================================

_MERMAID_ID = re.compile(r"[^A-Za-z0-9_]")


def _mid(label: str) -> str:
    return _MERMAID_ID.sub("_", label)


def to_mermaid(
    schema: GraphSchema,
    *,
    style: str = "er",
    groups: Mapping[str, Iterable[str]] | None = None,
    include: Iterable[str] | None = None,
    properties: bool = True,
    direction: str = "LR",
) -> str:
    """A Mermaid diagram generated from a ``GraphSchema``.

    ``style="er"`` draws an ``erDiagram``: one box per node type with its typed properties, KEY as
    ``PK``, UNIQUENESS as ``UK``, EXISTENCE as a ``"NOT NULL"`` comment; one line per pattern.
    ``style="flowchart"`` draws labels and patterns only. ``groups`` maps a display name to member
    labels (``{"Memory": ["Preference", ...]}``): members are drawn as one box, their properties
    unioned and their patterns de-duplicated. ``include`` keeps only patterns touching those labels.
    """
    member_of: dict[str, str] = {}
    for g, members in (groups or {}).items():
        for m in members:
            member_of[m] = g
    disp = lambda label: member_of.get(label, label)  # noqa: E731
    keep = set(include) if include is not None else None

    edges: list[tuple[str, str, str]] = []
    touched: set[str] = set(keep or ())
    for p in schema.patterns:
        if keep is not None and p.source not in keep and p.target not in keep:
            continue
        touched |= {p.source, p.target}
        e = (disp(p.source), p.relationship, disp(p.target))
        if e not in edges:
            edges.append(e)
    shown: list[str] = []
    for n in schema.node_types:
        if (keep is None or n.label in touched) and disp(n.label) not in shown:
            shown.append(disp(n.label))

    if style == "flowchart":
        lines = [f"flowchart {direction}"]
        for name in shown:
            members = [m for m, g in member_of.items() if g == name]
            text = f"{name}<br/><small>{' · '.join(members)}</small>" if members else name
            lines.append(f'    n_{_mid(name)}["{text}"]')  # prefixed ids: a label like "end" is reserved
        for s, r, t in edges:
            lines.append(f"    n_{_mid(s)} -->|{r}| n_{_mid(t)}")
        return "\n".join(lines)

    if style != "er":
        raise ValueError(f"style must be 'er' or 'flowchart', not {style!r}")
    lines = ["erDiagram"]
    for s, r, t in edges:
        lines.append(f'    {_mid(s)} }}o--o{{ {_mid(t)} : "{r}"')
    if properties:
        for name in shown:
            labels = [n.label for n in schema.node_types if disp(n.label) == name]
            props: dict[str, str] = {}
            for label in labels:
                nt = schema.node_type_from_label(label)
                for p in nt.properties if nt else []:
                    props.setdefault(p.name, p.type)
            key = set().union(*(schema.key_property_names_for_node(lb) for lb in labels)) if labels else set()
            uniq = set().union(*(schema.uniqueness_property_names_for_node(lb) for lb in labels)) if labels else set()
            exist = set().union(*(schema.existence_property_names_for_node(lb) for lb in labels)) if labels else set()
            lines.append(f"    {_mid(name)} {{")
            for pname, ptype in props.items():
                marks = [m for m, on in (("PK", pname in key), ("UK", pname in uniq)) if on]
                note = ' "NOT NULL"' if pname in exist else ""
                lines.append(f"        {ptype} {_mid(pname)}{' ' + ', '.join(marks) if marks else ''}{note}")
            lines.append("    }")
    return "\n".join(lines)


# =============================================================================================
# Applying to Neo4j
# =============================================================================================

#: GraphSchema property types → Cypher property-type-constraint types (``IS :: <type>``).
CYPHER_TYPES = {
    "BOOLEAN": "BOOLEAN", "DATE": "DATE", "DURATION": "DURATION", "FLOAT": "FLOAT", "INTEGER": "INTEGER",
    "LOCAL_DATETIME": "LOCAL DATETIME", "LOCAL_TIME": "LOCAL TIME", "POINT": "POINT", "STRING": "STRING",
    "ZONED_DATETIME": "ZONED DATETIME", "ZONED_TIME": "ZONED TIME",
}


@dataclass
class DDL:
    name: str
    kind: str  # UNIQUENESS | KEY | EXISTENCE | PROPERTY_TYPE
    scope: str  # node | relationship
    label: str
    properties: tuple[str, ...]
    cypher: str


def _ddl_name(prefix: str, kind: str, label: str, props: Iterable[str]) -> str:
    return re.sub(r"[^a-z0-9_]", "_", f"{prefix}{label}_{'_'.join(props)}_{kind}".lower())


def constraint_ddl(
    schema: GraphSchema,
    *,
    rename: Callable[[str], str] | Mapping[str, str] | None = None,
    name_prefix: str = "",
    property_types: bool = False,
    if_not_exists: bool = True,
) -> list[DDL]:
    """The schema's constraints as ``CREATE CONSTRAINT`` statements (Neo4j 5 / Cypher 25 syntax).

    ``rename`` maps labels and relationship types (``lambda l: "Nb20" + l``) so an experiment can
    apply a schema without putting constraints on labels other code writes. ``property_types``
    adds one ``IS :: <TYPE>`` constraint per declared property (``LIST`` is skipped: Cypher needs
    the element type). Community accepts only the UNIQUENESS statements; KEY, EXISTENCE and
    property-type constraints are Enterprise features.
    """
    if rename is None:
        ren: Callable[[str], str] = lambda x: x  # noqa: E731
    elif callable(rename):
        ren = rename
    else:
        mapping = dict(rename)
        ren = lambda x: mapping.get(x, x)  # noqa: E731
    ine = " IF NOT EXISTS" if if_not_exists else ""
    out: list[DDL] = []

    def pattern(scope: str, label: str) -> tuple[str, str]:
        return ("n", f"(n:`{label}`)") if scope == "node" else ("r", f"()-[r:`{label}`]-()")

    def props_expr(var: str, props: tuple[str, ...]) -> str:
        items = [f"{var}.`{p}`" for p in props]
        return items[0] if len(items) == 1 else f"({', '.join(items)})"

    for c in schema.constraints:
        scope = "node" if c.node_type else "relationship"
        label = ren(c.node_type or c.relationship_type or "")
        var, pat = pattern(scope, label)
        props = tuple(c.property_names)
        if c.type == "UNIQUENESS":
            req = f"{props_expr(var, props)} IS UNIQUE"
        elif c.type == "KEY":
            req = f"{props_expr(var, props)} IS {'NODE' if scope == 'node' else 'RELATIONSHIP'} KEY"
        else:
            req = f"{props_expr(var, props)} IS NOT NULL"
        name = _ddl_name(name_prefix, str(c.type), label, props)
        out.append(DDL(name, str(c.type), scope, label, props, f"CREATE CONSTRAINT {name}{ine} FOR {pat} REQUIRE {req}"))

    if property_types:
        for scope, types in (("node", schema.node_types), ("relationship", schema.relationship_types)):
            for t in types:
                label = ren(t.label)
                var, pat = pattern(scope, label)
                for p in t.properties:
                    if p.type not in CYPHER_TYPES:
                        continue
                    name = _ddl_name(name_prefix, "type", label, [p.name])
                    out.append(DDL(name, "PROPERTY_TYPE", scope, label, (p.name,),
                                   f"CREATE CONSTRAINT {name}{ine} FOR {pat} REQUIRE {var}.`{p.name}` IS :: {CYPHER_TYPES[p.type]}"))
    return out


# =============================================================================================
# Pruning and coverage, as rows
# =============================================================================================


def pruning_rows(stats: Any) -> list[dict[str, Any]]:
    """One row per pruned node, relationship or property in a graphrag ``PruningStats``."""
    rows = []
    for kind, items in (("node", stats.pruned_nodes), ("relationship", stats.pruned_relationships),
                        ("property", stats.pruned_properties)):
        for it in items:
            reason = getattr(it.pruned_reason, "value", it.pruned_reason)
            rows.append({"kind": kind, "label": it.label, "reason": reason,
                         "item": it.item if kind == "property" else getattr(it.item, "id", None) or
                         f"{getattr(it.item, 'start_node_id', '')}->{getattr(it.item, 'end_node_id', '')}",
                         "metadata": dict(it.metadata)})
    return rows


def pruning_counts(stats: Any) -> Counter:
    """``Counter`` of ``(kind, reason)``."""
    return Counter((r["kind"], r["reason"]) for r in pruning_rows(stats))


def property_coverage(graph: Any, schema: GraphSchema, labels: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """For each node of a declared type: which declared properties it carries (non-empty) and lacks."""
    wanted = set(labels) if labels is not None else None
    rows = []
    for node in graph.nodes:
        if wanted is not None and node.label not in wanted:
            continue
        nt = schema.node_type_from_label(node.label)
        if nt is None:
            continue
        declared = [p.name for p in nt.properties]
        present = [p for p in declared if node.properties.get(p) not in (None, "", [])]
        rows.append({"id": node.id, "label": node.label, "declared": len(declared), "present": len(present),
                     "missing": [p for p in declared if p not in present],
                     "undeclared": sorted(set(node.properties) - set(declared))})
    return rows


# =============================================================================================
# LLM plumbing
# =============================================================================================


class RecordingLLM:
    """A graphrag LLM that remembers what it returned.

    Wraps any ``LLMInterface``; ``invoke``/``ainvoke`` pass through and append
    ``{"response_format", "content"}`` to :attr:`calls`. Everything else (``supports_structured_output``,
    ``model_name``, ...) is forwarded, so a component cannot tell the difference.
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        if name == "_llm":  # not yet set (copy/pickle): fail instead of recursing
            raise AttributeError(name)
        return getattr(self._llm, name)

    def _record(self, kwargs: dict[str, Any], response: Any) -> Any:
        rf = kwargs.get("response_format")
        self.calls.append({"response_format": getattr(rf, "__name__", rf), "content": response.content})
        return response

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        return self._record(kwargs, self._llm.invoke(*args, **kwargs))

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        return self._record(kwargs, await self._llm.ainvoke(*args, **kwargs))


def response_format_payload(model: type) -> dict[str, Any]:
    """The ``response_format`` graphrag's ``OpenAILLM`` (v2 path) sends for a Pydantic model."""
    return {"type": "json_schema", "json_schema": {"name": model.__name__, "strict": True, "schema": model.model_json_schema()}}


# =============================================================================================
# Reading a schema from a live graph
# =============================================================================================

#: ``apoc.meta.data`` spells three temporal types differently from ``GraphSchema``'s
#: ``Neo4jPropertyTypeName``. graphrag 1.24's ``SchemaFromExistingGraphExtractor`` passes them
#: through unmapped, so one ``datetime()`` property anywhere in the database makes it raise.
APOC_TO_GRAPHSCHEMA_TYPES = {"DATE_TIME": "ZONED_DATETIME", "LOCAL_DATE_TIME": "LOCAL_DATETIME", "TIME": "ZONED_TIME"}


def _existing_graph_extractor_class() -> type:
    from neo4j_graphrag.components.schema import SchemaFromExistingGraphExtractor

    class TypeMappingSchemaFromExistingGraphExtractor(SchemaFromExistingGraphExtractor):
        """``SchemaFromExistingGraphExtractor`` with APOC's temporal type names mapped to GraphSchema's."""

        def _to_schema_entity_dict(self, key: str, property_dict: list[dict[str, Any]]) -> dict[str, Any]:
            mapped = [{**p, "type": APOC_TO_GRAPHSCHEMA_TYPES.get(p["type"], p["type"])} for p in property_dict]
            return super()._to_schema_entity_dict(key, mapped)

    return TypeMappingSchemaFromExistingGraphExtractor


def existing_graph_extractor(driver: Any, **kwargs: Any) -> Any:
    """A ``SchemaFromExistingGraphExtractor`` that survives ``datetime``/``localdatetime``/``time`` properties."""
    return _existing_graph_extractor_class()(driver, **kwargs)


def subschema(schema: GraphSchema, keep: Callable[[str], bool]) -> GraphSchema:
    """The part of ``schema`` whose node labels / relationship types satisfy ``keep``.

    ``SchemaFromExistingGraphExtractor`` reads the whole database; on Community (one database)
    that is every notebook's partition, so a notebook filters to its own labels.
    """
    data = schema_dict(schema)
    data["node_types"] = [n for n in data["node_types"] if keep(n["label"])]
    data["relationship_types"] = [r for r in data["relationship_types"] if keep(r["label"])]
    data["patterns"] = [p for p in data["patterns"] if keep(p["source"]) and keep(p["target"]) and keep(p["relationship"])]
    data["constraints"] = [c for c in data["constraints"] if keep(c.get("node_type") or c.get("relationship_type") or "")]
    return GraphSchema.model_validate(data)
