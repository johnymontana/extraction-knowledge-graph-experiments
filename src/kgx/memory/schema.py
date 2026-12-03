"""The memory ontology: entity types, memory kinds, and the shapes extraction returns.

Two compilations of one design:

* :data:`MEMORY_SCHEMA` — a graphrag ``GraphSchema`` (node types with typed properties,
  relationship types, patterns, constraints), which drives ``LLMEntityRelationExtractor``,
  ``GraphPruning``, ``Text2CypherRetriever`` and the schema notebook (20).
* :class:`MemoryExtraction` — the Pydantic model the series' own extractor asks the LLM to fill
  under OpenAI strict structured output. It carries what a triple cannot: polarity, certainty,
  an aspect key for supersession, validity dates and the turns that evidence each memory.

The first probe of graphrag's extractor in this repo showed why both exist: *"I prefer Adidas
Ultraboost over Nike"* came back as ``(Kyle)-[:PREFERS]->(Adidas Ultraboost)`` **and**
``(Kyle)-[:PREFERS]->(Nike)``. A triple has nowhere to put "over".
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

#: Entity labels and what each covers. Every entity also gets graphrag's ``__Entity__`` label.
ENTITY_TYPES: dict[str, str] = {
    "Person": "a named person other than the user (a friend, colleague, family member, expert)",
    "Organization": "a company, team, institution, store or agency",
    "Place": "a city, address, venue, region or country",
    "Product": "a product, brand, model, tool, app or service",
    "Project": "a named project, initiative, case or ongoing effort",
    "Event": "a dated occurrence: a trip, meeting, appointment, purchase, release",
    "Artifact": "an identifiable item: document, file, account, booking, order, ticket, repo, policy",
    "Topic": "a subject area the user discusses (budgeting, running shoes, patent law)",
}

#: Memory kinds. Each memory node gets the label ``Memory`` and its kind's label.
MEMORY_KINDS: dict[str, str] = {
    "preference": "a like, dislike, taste or standing preference of the user (prefers neutral colours; tabs not spaces)",
    "decision": "a choice the user has made, or a plan they settled on (chose Ultraboost over React Infinity)",
    "fact": "a durable fact about the user or their world (lives in East Janethaven; sister is Lauren; budget is $150)",
    "goal": "something the user is trying to achieve (wants to run a half marathon by June)",
    "commitment": "a scheduled or promised action with a time or deadline (visit Foot Locker Saturday at 3 PM)",
    "instruction": "how the user wants the assistant to behave or format answers (always quote prices in EUR)",
}
MEMORY_LABELS: dict[str, str] = {k: k.capitalize() for k in MEMORY_KINDS}

#: Entity-to-entity relationship types. Small on purpose: conversational memory is mostly
#: *about* things; the richness is in the memory nodes, not in a large relation vocabulary.
RELATION_TYPES: dict[str, str] = {
    "WORKS_AT": "person works at / is employed by organization",
    "KNOWS": "person knows person (friend, colleague, family)",
    "LOCATED_IN": "thing is located in place",
    "PART_OF": "thing is part of / belongs to another thing",
    "MADE_BY": "product made by organization",
    "INVOLVES": "event or project involves a person, organization, product or place",
    "RELATED_TO": "any other relation worth keeping",
}

Kind = Literal["preference", "decision", "fact", "goal", "commitment", "instruction"]
EntityType = Literal["Person", "Organization", "Place", "Product", "Project", "Event", "Artifact", "Topic"]
RelType = Literal["WORKS_AT", "KNOWS", "LOCATED_IN", "PART_OF", "MADE_BY", "INVOLVES", "RELATED_TO"]


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="The name as used in the conversation, most complete form")
    type: EntityType
    description: str = Field(description="Under 15 words: who or what this is, from the conversation")


class MemoryItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Kind
    statement: str = Field(description="One self-contained third-person sentence ('The user prefers ...')")
    subject: str = Field(description="Who it is about: 'user', or the entity name")
    aspect: str = Field(
        description="A short stable key for what this is about, so a later memory on the same "
        "aspect can replace it (e.g. 'sneaker brand', 'Foot Locker visit time', 'monthly budget')"
    )
    value: str = Field(description="The value for that aspect, as short as possible ('4 PM', 'Adidas Ultraboost')")
    polarity: Literal["positive", "negative", "neutral"]
    certainty: Literal["stated", "tentative", "hypothetical", "negated"] = Field(
        description="stated = asserted; tentative = 'thinking about', 'might'; hypothetical = 'if'; "
        "negated = explicitly not the case"
    )
    valid_from: str = Field(description="ISO date when this became true, if the text says or implies one, else ''")
    valid_until: str = Field(description="ISO date when this stops being true, if stated, else ''")
    about: list[str] = Field(description="Names of entities this memory is about (must appear in `entities`)")
    evidence: list[str] = Field(description="Ids of the turns that state it, e.g. ['t62']")


class Relation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: str
    type: RelType
    target: str
    evidence: list[str]


class MemoryExtraction(BaseModel):
    """What one extraction call returns, for a window of turns."""

    model_config = ConfigDict(extra="forbid")
    entities: list[Entity]
    memories: list[MemoryItem]
    relations: list[Relation]


# ---------------------------------------------------------------------------------------------
# The same design as a graphrag GraphSchema
# ---------------------------------------------------------------------------------------------

_MEMORY_PROPERTIES = [
    {"name": "statement", "type": "STRING", "description": "self-contained third-person sentence"},
    {"name": "aspect", "type": "STRING", "description": "short stable key for supersession"},
    {"name": "value", "type": "STRING"},
    {"name": "polarity", "type": "STRING"},
    {"name": "certainty", "type": "STRING"},
    {"name": "valid_from", "type": "STRING"},
    {"name": "valid_until", "type": "STRING"},
]


def graph_schema(*, with_memory_nodes: bool = True, additional: bool = False):
    """The memory ontology as a graphrag ``GraphSchema``.

    ``with_memory_nodes=False`` gives the entity-only schema (what a plain KG builder extracts);
    ``additional`` toggles all four ``additional_*`` flags (types/patterns/properties beyond the
    schema allowed, so ``GraphPruning`` keeps them).
    """
    from neo4j_graphrag.components.schema import GraphSchema

    node_types: list[dict] = [{"label": "User", "description": "the person talking to the assistant",
                               "properties": [{"name": "name", "type": "STRING"}]}]
    node_types += [
        {"label": label, "description": desc,
         "properties": [{"name": "name", "type": "STRING", "description": "most complete name"},
                        {"name": "description", "type": "STRING"}]}
        for label, desc in ENTITY_TYPES.items()
    ]
    rel_types: list[dict] = [{"label": r, "description": d} for r, d in RELATION_TYPES.items()]
    patterns = [
        ("Person", "WORKS_AT", "Organization"), ("Person", "KNOWS", "Person"), ("User", "KNOWS", "Person"),
        ("Organization", "LOCATED_IN", "Place"), ("Place", "LOCATED_IN", "Place"), ("User", "LOCATED_IN", "Place"),
        ("Product", "MADE_BY", "Organization"), ("Project", "PART_OF", "Organization"),
        ("Event", "INVOLVES", "Person"), ("Event", "INVOLVES", "Place"), ("Event", "INVOLVES", "Product"),
        ("Project", "INVOLVES", "Person"), ("User", "WORKS_AT", "Organization"),
    ]
    if with_memory_nodes:
        node_types += [
            {"label": label, "description": MEMORY_KINDS[kind], "properties": _MEMORY_PROPERTIES}
            for kind, label in MEMORY_LABELS.items()
        ]
        rel_types += [
            {"label": "HAS_MEMORY", "description": "the user holds this preference/decision/fact/goal/commitment/instruction"},
            {"label": "ABOUT", "description": "a memory is about an entity"},
        ]
        for label in MEMORY_LABELS.values():
            patterns.append(("User", "HAS_MEMORY", label))
            patterns += [(label, "ABOUT", e) for e in ENTITY_TYPES]
    # ``additional_properties`` lives on each NodeType/RelationshipType, not on GraphSchema: a
    # top-level key is silently ignored by pydantic (notebook 20, §1).
    flags = {k: additional for k in ("additional_node_types", "additional_relationship_types", "additional_patterns")}
    for t in node_types + rel_types:
        t["additional_properties"] = additional or not t.get("properties")
    return GraphSchema.model_validate(
        {"node_types": node_types, "relationship_types": rel_types, "patterns": patterns, **flags}
    )
