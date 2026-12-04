"""The Neo4j that notebooks 18–30 share: connection, partitions, indexes.

One database (Community has one), many experiments. Everything the series writes carries a
``source`` property naming its partition — ``beam:15``, ``dolphin:alex``, ``state:travel`` — and
a ``user_id``. ``clear(source)`` deletes one partition and nothing else, so a notebook can rebuild
its slice without touching another notebook's.

The memory container is started by ``scripts/neo4j_memory_up.sh`` (2026.10, APOC + GDS + GenAI,
bolt 7691). Override with ``NEO4J_MEMORY_URI`` / ``NEO4J_MEMORY_USER`` / ``NEO4J_MEMORY_PASSWORD``.
"""

from __future__ import annotations

from typing import Any, Iterable

import neo4j

from kgx.env import getenv

URI = "bolt://localhost:7691"
AUTH = ("neo4j", "memory-kg")

#: The graph model's labels and relationship types, in one place.
SESSION, MESSAGE, USER = "Session", "Message", "User"
MEMORY = "Memory"
IN_SESSION, NEXT_MESSAGE, FROM_MESSAGE = "IN_SESSION", "NEXT_MESSAGE", "FROM_MESSAGE"
HAS_MEMORY, ABOUT = "HAS_MEMORY", "ABOUT"

#: Index names. Each is created once per database; see ``setup``.
MESSAGE_VECTOR = "message_embedding"
MEMORY_VECTOR = "memory_embedding"
ENTITY_VECTOR = "entity_embedding"
MESSAGE_FULLTEXT = "message_text"
MEMORY_FULLTEXT = "memory_text"
ENTITY_FULLTEXT = "entity_name"


def driver() -> neo4j.Driver:
    uri = getenv("NEO4J_MEMORY_URI") or URI
    auth = (getenv("NEO4J_MEMORY_USER") or AUTH[0], getenv("NEO4J_MEMORY_PASSWORD") or AUTH[1])
    drv = neo4j.GraphDatabase.driver(uri, auth=auth)
    drv.verify_connectivity()
    return drv


def query(drv: neo4j.Driver, cypher: str, **params: Any) -> list[dict[str, Any]]:
    """Run a query and return plain dicts (the notebooks' everyday read helper)."""
    records, _, _ = drv.execute_query(cypher, params)
    return [r.data() for r in records]


def server_info(drv: neo4j.Driver) -> dict[str, Any]:
    row = query(drv, "CALL dbms.components() YIELD versions, edition RETURN versions[0] AS neo4j, edition")[0]
    for name, fn in (("apoc", "apoc.version()"), ("gds", "gds.version()")):
        try:
            row[name] = query(drv, f"RETURN {fn} AS v")[0]["v"]
        except neo4j.exceptions.ClientError:
            row[name] = None
    row["ai_functions"] = len(query(drv, "SHOW FUNCTIONS YIELD name WHERE name STARTS WITH 'ai.' RETURN name"))
    return row


def clear(drv: neo4j.Driver, source: str | None = None, *, batch: int = 5000) -> int:
    """Delete one partition (``source``), or everything the series wrote when ``source`` is None.

    Deletes in batches (``CALL {} IN TRANSACTIONS``) so a large partition does not need one huge
    transaction. Indexes and constraints are left alone.
    """
    where = "WHERE n.source = $source" if source else ""
    total = 0
    with drv.session() as session:
        result = session.run(
            f"MATCH (n) {where} CALL (n) {{ DETACH DELETE n }} IN TRANSACTIONS OF {batch} ROWS "
            "RETURN count(*) AS deleted",
            source=source,
        )
        total = result.single()["deleted"]
    return total


def counts(drv: neo4j.Driver, source: str | None = None) -> dict[str, int]:
    """Node counts by label, optionally inside one partition."""
    where = "WHERE n.source = $source" if source else ""
    rows = query(
        drv,
        f"MATCH (n) {where} UNWIND labels(n) AS label "
        "WITH label WHERE NOT label STARTS WITH '__' RETURN label, count(*) AS n ORDER BY n DESC",
        source=source,
    )
    return {r["label"]: r["n"] for r in rows}


def setup(drv: neo4j.Driver, dims: int = 1536, *, labels_for_entities: Iterable[str] = ("__Entity__",)) -> list[str]:
    """Constraints, vector and fulltext indexes for the series. Idempotent.

    Vector indexes are created with ``filterable_properties`` so graphrag's retrievers can use the
    Cypher 25 ``SEARCH`` clause and filter *inside* the index on ``user_id``/``source``/``kind``
    (see notebook 25). Note the trap from notebook 02: ``IF NOT EXISTS`` is satisfied by an
    equivalent index under another name, so ``setup`` checks by name afterwards.
    """
    from neo4j_graphrag.indexes import create_fulltext_index, create_vector_index

    drv.execute_query(f"CREATE CONSTRAINT message_id IF NOT EXISTS FOR (m:{MESSAGE}) REQUIRE m.id IS UNIQUE")
    drv.execute_query(f"CREATE CONSTRAINT session_id IF NOT EXISTS FOR (s:{SESSION}) REQUIRE s.id IS UNIQUE")
    drv.execute_query(f"CREATE CONSTRAINT user_id IF NOT EXISTS FOR (u:{USER}) REQUIRE u.id IS UNIQUE")
    drv.execute_query(f"CREATE INDEX memory_source IF NOT EXISTS FOR (m:{MEMORY}) ON (m.source)")
    drv.execute_query("CREATE INDEX entity_source IF NOT EXISTS FOR (e:__Entity__) ON (e.source)")
    for name, label, filters in (
        (MESSAGE_VECTOR, MESSAGE, ["user_id", "source", "role", "session"]),
        (MEMORY_VECTOR, MEMORY, ["user_id", "source", "kind", "current"]),
        (ENTITY_VECTOR, "__Entity__", ["user_id", "source"]),
    ):
        create_vector_index(
            drv, name, label=label, embedding_property="embedding", dimensions=dims,
            similarity_fn="cosine", filterable_properties=filters,
        )
    create_fulltext_index(drv, MESSAGE_FULLTEXT, label=MESSAGE, node_properties=["text"])
    create_fulltext_index(drv, MEMORY_FULLTEXT, label=MEMORY, node_properties=["statement", "aspect", "value"])
    create_fulltext_index(drv, ENTITY_FULLTEXT, label="__Entity__", node_properties=["name"])
    drv.execute_query("CALL db.awaitIndexes(300)")
    names = {r["name"] for r in query(drv, "SHOW INDEXES YIELD name RETURN name")}
    wanted = [MESSAGE_VECTOR, MEMORY_VECTOR, ENTITY_VECTOR, MESSAGE_FULLTEXT, MEMORY_FULLTEXT, ENTITY_FULLTEXT]
    missing = [n for n in wanted if n not in names]
    if missing:
        raise RuntimeError(f"indexes missing after setup (an equivalent index under another name?): {missing}")
    return wanted


def link_users(drv: neo4j.Driver, source: str) -> dict[str, int]:
    """Give each user in a partition one ``(:User)`` node and hang its memories off it.

    graphrag's writer only ever ``CREATE``s, so the user node is merged here, after the write,
    the same way its resolvers work after the write.
    """
    rows = query(
        drv,
        f"""
        MATCH (m:{MEMORY} {{source: $source}}) WHERE m.user_id IS NOT NULL
        MERGE (u:{USER} {{id: m.user_id}}) ON CREATE SET u.source = $source
        MERGE (u)-[:{HAS_MEMORY}]->(m)
        RETURN count(DISTINCT u) AS users, count(m) AS memories
        """,
        source=source,
    )
    return rows[0]
