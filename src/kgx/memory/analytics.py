"""The analytic layer: what the GDS client (2.4) adds to a user's memory graph.

Notebook 26 measures each piece on the canonical partitions; this module is the part an agent
would run between sessions ("sleep-time consolidation"), plus the projections and the small pure
functions the notebook measures with.

==============================  ===============================================================
piece                           what it writes (per partition, i.e. per user)
==============================  ===============================================================
:func:`write_importance`        ``pagerank`` (``gds.page_rank`` on the memory graph) and
                                ``component`` (``gds.wcc``) on Memory and Entity nodes;
                                ``importance`` = percentile, within partition and label, of
                                PageRank scaled by component size; ``recency`` and ``retention`` on Memory
:func:`write_communities`       ``community`` (``gds.leiden`` on the entity co-mention graph) on
                                entities, the majority community of a memory's entities on the
                                memory, and one ``(:TopicSummary {label, summary})`` per community
                                of ``min_size`` or more entities, ``(entity)-[:IN_TOPIC]->(topic)``
:func:`write_related`           ``(:Memory)-[:RELATED {score}]->(:Memory)`` from ``gds.knn`` on the
                                statement embeddings (score on the ``(1 + cos) / 2`` scale)
:func:`write_fastrp`            ``fastrp`` (``gds.fast_rp``, a structural embedding) on Memory and
                                Entity nodes, and the ``memory_fastrp`` vector index over it
:func:`ensure_analytics`        all four, once per partition; an ``(:AnalyticsRun)`` node with a
                                fingerprint (graph state + settings) makes a re-run a no-op
                                until something it depends on changes
==============================  ===============================================================

Every projection is a **Cypher projection scoped to one partition** (``{source: $source}`` on every
node pattern): a native projection loads every node with a label, and GDS cannot project the
string ``source`` property to filter on afterwards (notebook 26 §2). Graph names carry a prefix and
are dropped when a step ends.

The entity type ``Topic`` already exists in the schema (notebook 20), so a community's summary node
is ``(:TopicSummary)``, not ``(:Topic)``: a ``MATCH (t:Topic)`` would otherwise mix the two.

What notebook 26 measured, so the layer is read correctly: ``importance`` (PageRank) does not predict
which memories BEAM probes or DolphinBench tests need (AUC near 0.5 on BEAM), and recency predicts it
backwards (0.33), so ``retention`` is a ranking, not a deletion policy. ``RELATED`` at cosine ≥ 0.80
means "read together"; near-duplicates start at cosine ≥ 0.90. Every property written on ``Memory``
(``fastrp`` included) appears in graphrag ``VectorRetriever`` content unless ``return_properties`` is set.
Properties written by notebook 23 (``current``, ``valid_until``, ``SUPERSEDES`` …) are neither
projected nor read here.
"""

from __future__ import annotations

import asyncio
import math
import re
import time
from collections import Counter, defaultdict
from datetime import date
from typing import Any, Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field

from kgx.memory import store
from kgx.memory.schema import MEMORY_LABELS

VERSION = "1"
ANALYTICS_RUN = "AnalyticsRun"
TOPIC, IN_TOPIC, RELATED = "TopicSummary", "IN_TOPIC", "RELATED"
FASTRP_PROPERTY, FASTRP_INDEX, FASTRP_DIM = "fastrp", "memory_fastrp", 128

#: The partitions that hold memories (``state:travel`` holds tool calls and no memories).
PARTITIONS = ("beam:15", "beam:16", "beam:11", "beam:17", "dolphin:alex")

#: Relationships between entities that are bookkeeping, not meaning: never projected as edges.
SKIP_ENTITY_RELS = ["HAS_MENTION", "SAME_AS", IN_TOPIC, "FROM_MESSAGE"]

#: The settings notebook 26 measured and :func:`ensure_analytics` uses.
DEFAULTS: dict[str, Any] = {
    "importance_signal": "page_rank",  # page_rank | article_rank | degree
    "half_life_days": 30.0,  # recency halves every 30 days before the partition's latest memory
    "recency_weight": 0.5,  # retention = (1 - w) * importance + w * recency
    "message_weight": 0.25,  # co-mention graph: weight of one shared evidence turn (a shared memory is 1)
    "min_topic_size": 3,  # communities this large get a TopicSummary
    "related_top_k": 5,
    "related_cosine": 0.80,  # RELATED edges at cosine ≥ 0.80, i.e. GDS score ≥ 0.90
    "fastrp_dim": FASTRP_DIM,
    "random_seed": 42,
}


# =============================================================================================
# Small pure functions (unit-tested)
# =============================================================================================


def graph_name(prefix: str, source: str, kind: str) -> str:
    """``("nb26", "dolphin:alex", "memory")`` → ``nb26_dolphin_alex_memory``."""
    return "_".join(p for p in (prefix, re.sub(r"[^A-Za-z0-9]", "_", source), kind) if p)


def to_gds_score(cosine: float) -> float:
    """GDS ``knn`` (like Neo4j's ``SEARCH`` and ``vector.similarity.cosine``) reports ``(1 + cos) / 2``."""
    return (1.0 + cosine) / 2.0


def to_cosine(score: float) -> float:
    return 2.0 * score - 1.0


def percentile_ranks(values: Sequence[float]) -> list[float]:
    """Each value's rank as a fraction in [0, 1] (0 = smallest, 1 = largest); ties share their mean rank."""
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        mean_rank = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = mean_rank / (n - 1)
        i = j + 1
    return ranks


def _as_date(value: Any) -> date | None:
    if not value:
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def recency_scores(dates: Sequence[Any], *, now: Any = None, half_life_days: float = 30.0) -> list[float]:
    """``0.5 ** (age / half_life)``, age in days before ``now`` (default: the latest date given).

    The agent's "now" is the partition's latest memory, not the wall clock: a benchmark user's
    conversations happened years ago. A missing date scores 0.
    """
    parsed = [_as_date(d) for d in dates]
    ref = _as_date(now) or max((d for d in parsed if d), default=None)
    if ref is None:
        return [0.0] * len(parsed)
    return [0.0 if d is None else 0.5 ** (max(0, (ref - d).days) / half_life_days) for d in parsed]


def retention(importance: float, recency: float, *, recency_weight: float = 0.5) -> float:
    """What a forgetting policy would keep: a weighted mean of importance and recency, both in [0, 1]."""
    return (1.0 - recency_weight) * importance + recency_weight * recency


def auc(labels: Sequence[bool], scores: Sequence[float]) -> float:
    """ROC AUC (Mann–Whitney U): the chance a random positive outscores a random negative; ties count half."""
    pos = [s for y, s in zip(labels, scores) if y]
    neg = [s for y, s in zip(labels, scores) if not y]
    if not pos or not neg:
        return float("nan")
    ranks = percentile_ranks(list(scores))
    n = len(scores)
    # percentile_ranks gives (rank - 1) / (n - 1) with tie-averaged ranks; undo it.
    rank_sum = sum((r * (n - 1) + 1) for y, r in zip(labels, ranks) if y)
    u = rank_sum - len(pos) * (len(pos) + 1) / 2.0
    return u / (len(pos) * len(neg))


def majority(values: Iterable[Any]) -> Any:
    """Most frequent non-null value; ties go to the smallest. ``None`` when there is none."""
    c = Counter(v for v in values if v is not None)
    if not c:
        return None
    return sorted(c, key=lambda v: (-c[v], v))[0]


def hybrid_scores(text: Any, structure: Any, *, n_seeds: int = 5, beta: float = 0.25) -> Any:
    """Text similarity plus ``beta`` × the mean structural similarity to the top ``n_seeds`` text hits.

    ``text``: queries × items (cosine to the query); ``structure``: items × items (cosine of the
    structural embeddings). A memory that is close in the graph to the memories the query already
    finds by text moves up. Returns queries × items.
    """
    import numpy as np

    text = np.asarray(text, dtype=float)
    structure = np.asarray(structure, dtype=float)
    out = np.empty_like(text)
    for q, row in enumerate(text):
        seeds = np.argsort(-row)[:n_seeds]
        out[q] = row + beta * structure[seeds].mean(axis=0)
    return out


# =============================================================================================
# Projections (one partition each)
# =============================================================================================


def _label(var: str) -> str:
    return (f"CASE WHEN {var} IS NULL THEN null WHEN {var}:Memory THEN 'Memory' WHEN {var}:__Entity__ THEN 'Entity' "
            f"WHEN {var}:User THEN 'User' ELSE 'Message' END")


#: One user's memory graph: memories, the entities they are about, the turns that evidence them, and
#: the extracted entity relations. ``$with_user`` adds ``(:User)-[:HAS_MEMORY]->``; ``$with_spine``
#: adds the ``NEXT_MESSAGE`` chain. Every memory is a node even when it has no edge. Undirected.
MEMORY_GRAPH = f"""
CALL () {{
  MATCH (m:Memory {{source: $source}})-[:ABOUT]->(e:__Entity__ {{source: $source}})
  RETURN m AS a, e AS b, 'ABOUT' AS type
  UNION ALL
  MATCH (m:Memory {{source: $source}})-[:FROM_MESSAGE]->(x:Message {{source: $source}})
  RETURN m AS a, x AS b, 'EVIDENCE' AS type
  UNION ALL
  MATCH (e:__Entity__ {{source: $source}})-[:FROM_MESSAGE]->(x:Message {{source: $source}})
  RETURN e AS a, x AS b, 'MENTIONED_IN' AS type
  UNION ALL
  MATCH (e:__Entity__ {{source: $source}})-[r]->(f:__Entity__ {{source: $source}}) WHERE NOT type(r) IN $skip
  RETURN e AS a, f AS b, 'RELATES' AS type
  UNION ALL
  MATCH (u:User {{source: $source}})-[:HAS_MEMORY]->(m:Memory {{source: $source}}) WHERE $with_user
  RETURN u AS a, m AS b, 'HAS_MEMORY' AS type
  UNION ALL
  MATCH (x:Message {{source: $source}})-[:NEXT_MESSAGE]->(y:Message {{source: $source}}) WHERE $with_spine
  RETURN x AS a, y AS b, 'NEXT_MESSAGE' AS type
  UNION ALL
  MATCH (m:Memory {{source: $source}})
  RETURN m AS a, null AS b, null AS type
}}
WITH a, b, type, {_label('a')} AS la, {_label('b')} AS lb
RETURN gds.graph.project($graph, a, b,
  {{sourceNodeLabels: la, targetNodeLabels: lb, relationshipType: type}},
  {{undirectedRelationshipTypes: ['*']}})
"""

#: Entities linked by what they share: 1 per memory about both, 1 per extracted relation, and
#: ``$message_weight`` per evidence turn both were extracted from. Undirected, ``weight`` on edges;
#: an entity that shares nothing is still a node.
ENTITY_GRAPH = """
MATCH (e:__Entity__ {source: $source})
CALL (e) {
  MATCH (e)<-[:ABOUT]-(:Memory {source: $source})-[:ABOUT]->(f:__Entity__ {source: $source})
  WHERE elementId(e) < elementId(f)
  RETURN f, 1.0 AS w
  UNION ALL
  MATCH (e)-[r]-(f:__Entity__ {source: $source}) WHERE elementId(e) < elementId(f) AND NOT type(r) IN $skip
  RETURN f, 1.0 AS w
  UNION ALL
  MATCH (e)-[:FROM_MESSAGE]->(:Message {source: $source})<-[:FROM_MESSAGE]-(f:__Entity__ {source: $source})
  WHERE $message_weight > 0 AND elementId(e) < elementId(f)
  RETURN f, $message_weight AS w
  UNION ALL
  RETURN null AS f, 0.0 AS w
}
WITH e, f, sum(w) AS weight
RETURN gds.graph.project($graph, e, f,
  {sourceNodeLabels: ['Entity'], targetNodeLabels: ['Entity'], relationshipProperties: {weight: weight}},
  {undirectedRelationshipTypes: ['*']})
"""

#: Memories (with their statement ``embedding`` and their kind as a second label) → the entities
#: they are about. Directed, so ``node_similarity`` compares memories by the entities they share.
MEMORY_ENTITY_GRAPH = """
MATCH (m:Memory {source: $source})
OPTIONAL MATCH (m)-[:ABOUT]->(e:__Entity__ {source: $source})
RETURN gds.graph.project($graph, m, e,
  {sourceNodeLabels: ['Memory', $kinds[m.kind]], targetNodeLabels: ['Entity'],
   sourceNodeProperties: m {.embedding}, targetNodeProperties: {}, relationshipType: 'ABOUT'})
"""


def _drop(gds: Any, name: str) -> None:
    if gds.graph.exists(name):
        gds.graph.drop(name)


def project_memory_graph(gds: Any, source: str, name: str, *, with_user: bool = False,
                         with_spine: bool = False) -> tuple[Any, Any]:
    _drop(gds, name)
    return gds.graph.project.cypher(MEMORY_GRAPH, source=source, graph=name, skip=SKIP_ENTITY_RELS,
                                    with_user=with_user, with_spine=with_spine)


def project_entity_graph(gds: Any, source: str, name: str, *, message_weight: float = 0.25) -> tuple[Any, Any]:
    _drop(gds, name)
    return gds.graph.project.cypher(ENTITY_GRAPH, source=source, graph=name, skip=SKIP_ENTITY_RELS,
                                    message_weight=float(message_weight))


def project_memory_entity_graph(gds: Any, source: str, name: str) -> tuple[Any, Any]:
    _drop(gds, name)
    return gds.graph.project.cypher(MEMORY_ENTITY_GRAPH, source=source, graph=name, kinds=MEMORY_LABELS)


def element_ids(drv: Any, ids: Iterable[int]) -> dict[int, str]:
    """GDS node ids (Neo4j's internal ids) → element ids. ``id()`` is deprecated, so its notice is muted."""
    with drv.session(notifications_min_severity="OFF") as s:
        rows = s.run("UNWIND $ids AS n MATCH (x) WHERE id(x) = n RETURN n, elementId(x) AS id",
                     ids=sorted({int(i) for i in ids})).data()
    return {r["n"]: r["id"] for r in rows}


def drop_graphs(gds: Any, prefix: str) -> list[str]:
    """Drop every catalog graph whose name starts with ``prefix``; returns their names."""
    names = [g.graph_name for g in gds.graph.list() if g.graph_name.startswith(prefix)]
    for n in names:
        gds.graph.drop(n, fail_if_missing=False)
    return names


# =============================================================================================
# Importance and retention
# =============================================================================================

_SIGNALS = {"page_rank": "page_rank", "article_rank": "article_rank", "degree": "degree"}


def importance_scores(gds: Any, G: Any, signal: str = "page_rank", **kw: Any) -> Any:
    """One centrality over the projected graph, as a DataFrame ``nodeId, score``."""
    if signal not in _SIGNALS:
        raise ValueError(f"signal must be one of {sorted(_SIGNALS)}")
    return getattr(gds, _SIGNALS[signal]).stream(G, **kw)


def component_scaled(scores: Mapping[Any, float], components: Mapping[Any, Any]) -> dict[Any, float]:
    """PageRank × (size of the node's weakly connected component / size of the largest).

    GDS PageRank is unnormalised: a node's score is about 1 on average *within its component*, so the
    two nodes of an isolated memory–turn pair score about 1, above most of the user's main graph
    (notebook 26 §4: the top-PageRank memory of dolphin:alex was such a pair). Scaling by component
    size keeps the ranking inside the main component and sends fragments toward 0.
    """
    sizes = Counter(components.values())
    largest = max(sizes.values()) if sizes else 1
    return {n: float(scores[n]) * sizes[components[n]] / largest for n in scores if n in components}


def write_importance(drv: Any, gds: Any, source: str, *, prefix: str = "analytics", signal: str = "page_rank",
                     half_life_days: float = 30.0, recency_weight: float = 0.5) -> dict[str, Any]:
    """``pagerank`` (raw) and ``component`` on Memory and Entity; ``importance`` = percentile (per label)
    of the component-scaled score (:func:`component_scaled`); ``recency``, ``retention`` on Memory.

    The raw score and the component id go back with ``gds.graph.node_properties.write`` restricted to
    Memory and Entity (``.write`` on the algorithm would also write every Message in the projection).
    """
    started = time.perf_counter()
    name = graph_name(prefix, source, "memory")
    G, _ = project_memory_graph(gds, source, name)
    prop = "pagerank" if signal == "page_rank" else signal
    try:
        getattr(gds, _SIGNALS[signal]).mutate(G, mutate_property=prop)
        gds.wcc.mutate(G, mutate_property="component", concurrency=1)
        gds.graph.node_properties.write(G, [prop, "component"], node_labels=["Memory", "Entity"])
        allc = gds.graph.node_properties.stream(G, ["component"])
        comp_all = dict(zip(allc.nodeId, allc.component))
    finally:
        G.drop()
    rows = store.query(drv, f"""
        MATCH (n {{source: $source}}) WHERE (n:Memory OR n:__Entity__) AND n.{prop} IS NOT NULL
        RETURN elementId(n) AS id, CASE WHEN n:Memory THEN 'Memory' ELSE 'Entity' END AS label,
               n.{prop} AS score, n.component AS component, n.observed_at AS observed_at""", source=source)
    sizes = Counter(comp_all.values())
    largest = max(sizes.values()) if sizes else 1
    out: list[dict[str, Any]] = []
    for label in ("Memory", "Entity"):
        group = [r for r in rows if r["label"] == label]
        scaled = [r["score"] * sizes.get(r["component"], 1) / largest for r in group]
        imp = percentile_ranks(scaled)
        rec = recency_scores([r["observed_at"] for r in group], half_life_days=half_life_days) if label == "Memory" else [None] * len(group)
        for r, i, c in zip(group, imp, rec):
            out.append({"id": r["id"], "importance": i, "recency": c,
                        "retention": None if c is None else retention(i, c, recency_weight=recency_weight)})
    drv.execute_query("""
        UNWIND $rows AS r MATCH (n) WHERE elementId(n) = r.id
        SET n.importance = r.importance, n.recency = r.recency, n.retention = r.retention""", rows=out)
    return {"memories": sum(r["label"] == "Memory" for r in rows), "entities": sum(r["label"] == "Entity" for r in rows),
            "outside_main_component": sum(sizes.get(r["component"], 1) < largest for r in rows),
            "signal": signal, "seconds": time.perf_counter() - started}


# =============================================================================================
# Communities and topic summaries
# =============================================================================================


class TopicLabel(BaseModel):
    """What the LLM writes for one community (strict structured output)."""

    model_config = ConfigDict(extra="forbid")
    label: str = Field(description="A 2-6 word name for what this group of things in the user's life is about")
    summary: str = Field(description="Exactly two sentences: what the topic is, and what the user's memories say about it")


TOPIC_SYSTEM = """You name and summarise one topic in a personal assistant's memory of its user.

You are given the entities that cluster together in the user's memory graph (names, types, short descriptions) and the user's memories that mention them, most central first.
Write a short label (2-6 words) for what ties them together, and a summary of exactly two sentences: what the topic is, then what the memories say about the user in it (decisions, preferences, plans, people). Use only what is given. Refer to the person as "the user"."""


def topic_prompt(entities: Sequence[Mapping[str, Any]], memories: Sequence[Mapping[str, Any]], *,
                 max_entities: int = 15, max_memories: int = 12) -> str:
    """The user message for :data:`TOPIC_SYSTEM`. Entities and memories should come most important first."""
    lines = ["ENTITIES:"]
    for e in list(entities)[:max_entities]:
        desc = (e.get("description") or "").strip()
        lines.append(f"- {e.get('name')} ({e.get('type') or 'thing'})" + (f": {desc[:140]}" if desc else ""))
    if len(entities) > max_entities:
        lines.append(f"- … and {len(entities) - max_entities} more")
    lines.append("\nMEMORIES:")
    for m in list(memories)[:max_memories]:
        lines.append(f"- ({m.get('kind', '?')}, {m.get('observed_at', '?')}) {m.get('statement', '')}")
    return "\n".join(lines)


async def summarize_topic(llm: Any, entities: Sequence[Mapping[str, Any]], memories: Sequence[Mapping[str, Any]]) -> TopicLabel:
    messages = [{"role": "system", "content": TOPIC_SYSTEM}, {"role": "user", "content": topic_prompt(entities, memories)}]
    response = await llm.ainvoke(messages, response_format=TopicLabel)
    return TopicLabel.model_validate_json(response.content)


async def summarize_topics(llm: Any, inputs: Sequence[tuple[Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]]], *,
                           limit: int = 8) -> list[TopicLabel]:
    sem = asyncio.Semaphore(limit)

    async def one(ents: Any, mems: Any) -> TopicLabel:
        async with sem:
            return await summarize_topic(llm, ents, mems)

    return list(await asyncio.gather(*(one(e, m) for e, m in inputs)))


def community_members(drv: Any, source: str, *, property: str = "community") -> dict[int, dict[str, Any]]:
    """Each community's entities and the memories about them, most important first."""
    ents = store.query(drv, f"""
        MATCH (e:__Entity__ {{source: $source}}) WHERE e.{property} IS NOT NULL
        RETURN e.{property} AS c, elementId(e) AS id, e.name AS name, e.description AS description,
               [l IN labels(e) WHERE NOT l IN ['__Entity__', '__KGBuilder__']][0] AS type,
               coalesce(e.importance, 0.0) AS importance
        ORDER BY c, importance DESC, name""", source=source)
    mems = store.query(drv, f"""
        MATCH (m:Memory {{source: $source}})-[:ABOUT]->(e:__Entity__ {{source: $source}}) WHERE e.{property} IS NOT NULL
        WITH e.{property} AS c, m, count(e) AS hits
        RETURN c, m.statement AS statement, m.kind AS kind, m.observed_at AS observed_at,
               coalesce(m.importance, 0.0) AS importance, hits
        ORDER BY c, hits DESC, importance DESC, statement""", source=source)
    out: dict[int, dict[str, Any]] = defaultdict(lambda: {"entities": [], "memories": []})
    for e in ents:
        out[int(e["c"])]["entities"].append(e)
    for m in mems:
        out[int(m["c"])]["memories"].append(m)
    return dict(out)


def write_communities(drv: Any, gds: Any, source: str, *, prefix: str = "analytics", llm: Any = None,
                      message_weight: float = 0.25, min_topic_size: int = 3, random_seed: int = 42,
                      tag: str | None = None) -> dict[str, Any]:
    """Leiden on the co-mention graph → ``community``; memories inherit their entities' majority;
    ``(:TopicSummary)`` nodes for communities of ``min_topic_size`` or more, if an ``llm`` is given."""
    from kgx import glm
    from kgx.memory.build import _aclose, _run

    started = time.perf_counter()
    name = graph_name(prefix, source, "entities")
    G, _ = project_entity_graph(gds, source, name, message_weight=message_weight)
    try:
        res = gds.leiden.mutate(G, mutate_property="community", relationship_weight_property="weight",
                                random_seed=random_seed, concurrency=1, consecutive_ids=True)
        gds.graph.node_properties.write(G, ["community"])
    finally:
        G.drop()
    drv.execute_query("""
        MATCH (m:Memory {source: $source})
        OPTIONAL MATCH (m)-[:ABOUT]->(e:__Entity__ {source: $source})
        WITH m, e.community AS c, count(e) AS n ORDER BY n DESC, c
        WITH m, [x IN collect(c) WHERE x IS NOT NULL][0] AS c
        SET m.community = c""", source=source)
    seconds_leiden = time.perf_counter() - started
    topics = 0
    if llm is not None:
        members = community_members(drv, source)
        todo = sorted(c for c, v in members.items() if len(v["entities"]) >= min_topic_size)
        user = store.query(drv, "MATCH (u:User {source: $source}) RETURN u.id AS id", source=source)

        async def go() -> list[TopicLabel]:
            try:
                return await summarize_topics(llm, [(members[c]["entities"], members[c]["memories"]) for c in todo])
            finally:
                await _aclose(llm)

        with glm.tag(tag or f"nb26.topics.{source}"):
            labels = _run(go())
        rows = [{"key": f"{source}:topic:{c}", "community": c, "label": t.label, "summary": t.summary,
                 "size": len(members[c]["entities"]), "memories": len(members[c]["memories"]),
                 "ids": [e["id"] for e in members[c]["entities"]]} for c, t in zip(todo, labels)]
        drv.execute_query(f"MATCH (t:{TOPIC} {{source: $source}}) DETACH DELETE t", source=source)
        drv.execute_query(f"""
            UNWIND $rows AS r
            CREATE (t:{TOPIC} {{id: r.key, source: $source, user_id: $user, community: r.community, label: r.label,
                                summary: r.summary, size: r.size, memories: r.memories, method: 'leiden'}})
            WITH t, r UNWIND r.ids AS eid MATCH (e) WHERE elementId(e) = eid
            MERGE (e)-[:{IN_TOPIC}]->(t)""", rows=rows, source=source, user=user[0]["id"] if user else None)
        topics = len(rows)
    return {"communities": res.community_count, "modularity": res.modularity, "topics": topics,
            "seconds_leiden": seconds_leiden, "seconds": time.perf_counter() - started}


# =============================================================================================
# RELATED edges and structural embeddings
# =============================================================================================


def write_related(drv: Any, gds: Any, source: str, *, prefix: str = "analytics", top_k: int = 5,
                  cosine: float = 0.80, random_seed: int = 42) -> dict[str, Any]:
    """``gds.knn`` over statement embeddings → ``(:Memory)-[:RELATED {score}]->(:Memory)``, replacing old ones.

    Edges are directed (one per memory and each of its ``top_k`` neighbours), so a mutual pair has two;
    read them undirected. ``score`` is GDS's ``(1 + cos) / 2``.
    """
    started = time.perf_counter()
    name = graph_name(prefix, source, "memories")
    drv.execute_query(f"MATCH (:Memory {{source: $source}})-[r:{RELATED}]->() DELETE r", source=source)
    G, _ = project_memory_entity_graph(gds, source, name)
    try:
        res = gds.knn.write(G, write_relationship_type=RELATED, write_property="score", node_properties="embedding",
                            top_k=top_k, similarity_cutoff=to_gds_score(cosine), node_labels=["Memory"],
                            random_seed=random_seed, concurrency=1)
    finally:
        G.drop()
    return {"related": res.relationships_written, "seconds": time.perf_counter() - started}


def ensure_fastrp_index(drv: Any, dims: int = FASTRP_DIM) -> str:
    from neo4j_graphrag.indexes import create_vector_index

    create_vector_index(drv, FASTRP_INDEX, label=store.MEMORY, embedding_property=FASTRP_PROPERTY, dimensions=dims,
                        similarity_fn="cosine", filterable_properties=["user_id", "source", "kind"])
    drv.execute_query("CALL db.awaitIndexes(300)")
    return FASTRP_INDEX


def write_fastrp(drv: Any, gds: Any, source: str, *, prefix: str = "analytics", dims: int = FASTRP_DIM,
                 random_seed: int = 42) -> dict[str, Any]:
    """``gds.fast_rp`` on the memory graph → ``fastrp`` on Memory and Entity, and the vector index."""
    started = time.perf_counter()
    name = graph_name(prefix, source, "memory")
    G, _ = project_memory_graph(gds, source, name)
    try:
        gds.fast_rp.mutate(G, mutate_property=FASTRP_PROPERTY, embedding_dimension=dims, random_seed=random_seed,
                           concurrency=1)
        res = gds.graph.node_properties.write(G, [FASTRP_PROPERTY], node_labels=["Memory", "Entity"])
    finally:
        G.drop()
    ensure_fastrp_index(drv, dims)
    return {"written": res.properties_written, "seconds": time.perf_counter() - started}


# =============================================================================================
# Sleep-time consolidation
# =============================================================================================


def analytics_runs(drv: Any) -> list[dict[str, Any]]:
    return store.query(drv, f"MATCH (r:{ANALYTICS_RUN}) RETURN r {{.*}} AS run ORDER BY r.source")


def state(drv: Any, source: str) -> dict[str, Any]:
    """What the layer depends on, for staleness: counts, the latest memory, and the runs that rewrite the graph.

    Equal memory counts are not enough: re-resolution re-points ``ABOUT`` at equal counts, and
    notebook 23's temporal pass rewrites memories without adding any.
    """
    row = store.query(drv, """
        CALL () { MATCH (m:Memory {source: $s}) RETURN count(m) AS memories, max(m.observed_at) AS latest }
        CALL () { MATCH (e:__Entity__ {source: $s}) RETURN count(e) AS entities }
        CALL () { MATCH (:Memory {source: $s})-[r:ABOUT]->() RETURN count(r) AS about }
        CALL () { MATCH (n {source: $s})-[r:FROM_MESSAGE]->() WHERE n:Memory OR n:__Entity__ RETURN count(r) AS from_message }
        CALL () { OPTIONAL MATCH (r {source: $s}) WHERE r:ResolutionRun OR r:TemporalRun
                  RETURN collect(labels(r)[0] + ':' + coalesce(r.version, '') + ':' + toString(r.at)) AS runs }
        RETURN memories, latest, entities, about, from_message, runs""", s=source)[0]
    row["runs"] = sorted(row["runs"])
    return row


def fingerprint(state_row: Mapping[str, Any], cfg: Mapping[str, Any]) -> str:
    """A stable hash of the graph state and the settings: a run is current only if both match."""
    import hashlib
    import json

    body = json.dumps({"state": dict(state_row), "settings": {k: cfg[k] for k in sorted(cfg)}, "version": VERSION},
                      sort_keys=True, default=str)
    return hashlib.sha256(body.encode()).hexdigest()[:16]


def _last_run(drv: Any, source: str) -> dict[str, Any] | None:
    rows = store.query(drv, f"MATCH (r:{ANALYTICS_RUN} {{source: $s}}) RETURN r {{.*}} AS r", s=source)
    return rows[0]["r"] if rows else None


def _record_run(drv: Any, row: Mapping[str, Any]) -> None:
    drv.execute_query(f"MERGE (r:{ANALYTICS_RUN} {{source: $s}}) SET r = $row, r.at = datetime()", s=row["source"], row=dict(row))


def ensure_analytics(drv: Any, sources: Iterable[str] | None = None, *, force: bool = False, gds: Any = None,
                     llm: Any = None, prefix: str | None = None, **settings: Any) -> list[dict[str, Any]]:
    """Write the analytic layer to each partition: importance, communities + topics, RELATED, fastrp.

    A partition is skipped when its ``(:AnalyticsRun)`` carries the same :func:`fingerprint` (graph
    :func:`state` + settings + :data:`VERSION`), unless ``force``. GDS graphs are named with a
    per-call prefix (``analytics_<random>`` by default), so a concurrent run's graphs are never
    dropped. ``llm`` defaults to ``glm.llm("small")`` for topic summaries (cached; tag
    ``nb26.ensure.<source>``). Returns one row per partition with the seconds each step took.
    """
    import uuid

    cfg = {**DEFAULTS, **settings}
    prefix = prefix or f"analytics_{uuid.uuid4().hex[:8]}"
    out = []
    for source in sources or PARTITIONS:
        st = state(drv, source)
        fp = fingerprint(st, cfg)
        done = _last_run(drv, source)
        if done and not force and done.get("fingerprint") == fp:
            out.append({**done, "skipped": True})
            continue
        if gds is None:
            from graphdatascience import GraphDataScience

            gds = GraphDataScience(drv, show_progress=False, arrow=False)
        if llm is None:
            from kgx import glm

            llm = glm.llm("small")
        started = time.perf_counter()
        imp = write_importance(drv, gds, source, prefix=prefix, signal=cfg["importance_signal"],
                               half_life_days=cfg["half_life_days"], recency_weight=cfg["recency_weight"])
        com = write_communities(drv, gds, source, prefix=prefix, llm=llm, message_weight=cfg["message_weight"],
                                min_topic_size=cfg["min_topic_size"], random_seed=cfg["random_seed"],
                                tag=f"nb26.ensure.{source}")
        rel = write_related(drv, gds, source, prefix=prefix, top_k=cfg["related_top_k"], cosine=cfg["related_cosine"],
                            random_seed=cfg["random_seed"])
        frp = write_fastrp(drv, gds, source, prefix=prefix, dims=cfg["fastrp_dim"], random_seed=cfg["random_seed"])
        row = {"source": source, "version": VERSION, "fingerprint": fp,
               "memories": st["memories"], "entities": imp["entities"],
               "communities": com["communities"], "modularity": round(com["modularity"], 4), "topics": com["topics"],
               "related": rel["related"], "fastrp_written": frp["written"],
               "s_importance": round(imp["seconds"], 3), "s_communities": round(com["seconds_leiden"], 3),
               "s_topics": round(com["seconds"] - com["seconds_leiden"], 3), "s_related": round(rel["seconds"], 3),
               "s_fastrp": round(frp["seconds"], 3), "seconds": round(time.perf_counter() - started, 3),
               "settings": str({k: cfg[k] for k in sorted(cfg)})}
        _record_run(drv, row)
        out.append({**row, "skipped": False})
    if gds is not None:
        drop_graphs(gds, prefix)
    return out


def layer_counts(drv: Any, sources: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """What the analytic layer holds per partition (for checking a run)."""
    return store.query(drv, f"""
        UNWIND $sources AS s
        CALL (s) {{
          MATCH (m:Memory {{source: s}})
          RETURN count(m) AS memories, count(m.importance) AS with_importance, count(m.retention) AS with_retention,
                 count(m.community) AS with_community, count(m.{FASTRP_PROPERTY}) AS with_fastrp
        }}
        CALL (s) {{ MATCH (e:__Entity__ {{source: s}}) RETURN count(e.community) AS entities_with_community }}
        CALL (s) {{ OPTIONAL MATCH (t:{TOPIC} {{source: s}}) RETURN count(t) AS topics }}
        CALL (s) {{ OPTIONAL MATCH (:Memory {{source: s}})-[r:{RELATED}]->() RETURN count(r) AS related }}
        RETURN s AS source, memories, with_importance, with_retention, with_community, with_fastrp,
               entities_with_community, topics, related""", sources=list(sources or PARTITIONS))


def mean_or_nan(xs: Iterable[float]) -> float:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    return sum(xs) / len(xs) if xs else float("nan")
