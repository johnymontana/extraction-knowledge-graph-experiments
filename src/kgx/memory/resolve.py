"""Entity resolution for agent memory: per-window mentions → one entity per real thing, per user.

The ``MemoryExtractor`` writes one entity node per extraction window, so *Kyle* mentioned in
twelve windows is twelve nodes. This module turns them into one, and keeps the twelve as
evidence. Notebook 22 measures it against hand-labelled gold (``kgx/data/memory_er_gold.json``).

The model, after resolution::

    (:Mention {id, name, label, description, messages})<-[:HAS_MENTION]-(:__Entity__ {name, aliases, mentions})

==============================  ===============================================================
piece                           what it does
==============================  ===============================================================
:func:`stamp_mentions`          gives every unresolved entity node a stable, namespace-free
                                mention id (``beam15:t62:e:kyle``) and a ``:Mention`` node that
                                survives any merge (nb 17: the mention layer is what makes
                                scoring possible, and resolution incremental)
:func:`read_clusters`           the clustering as ``mention id → entity``, for scoring
:class:`Gold` / :func:`score`   B-cubed P/R/F1 (``kgx.resolve.bcubed``) and must-not-merge
                                violations against the gold file
:func:`merge_clusters`          ``apoc.refactor.mergeNodes`` with a chosen survivor, a canonical
                                name, ``aliases``, one type label, and no self-loops
:func:`canonical_name`          the naming policy: ``frequent`` or ``sticky`` (a resolved
                                entity keeps its name as new mentions arrive)
:class:`VectorCandidateResolver`  graphrag ``EntityResolver``: exact-key groups, candidates from
                                the ``entity_embedding`` index (``SEARCH`` with an in-index
                                ``WHERE source/user_id``) and shared name tokens, rules for the
                                clear cases, an LLM adjudicator for the uncertain band only
:class:`GdsResolver`            graphrag ``EntityResolver``: GDS ``knn`` on embeddings, gated by
                                name similarity, ``node_similarity`` on shared messages as a
                                measured signal, ``SAME_AS`` relationships, ``wcc`` clusters
:func:`link_user_identity`      entities that *are* the user → ``(:User)-[:SAME_AS]->(entity)``
:func:`ensure_resolved`         the canonical partitions, resolved once with the recommended
                                method; a ``(:ResolutionRun)`` node makes re-runs no-ops
==============================  ===============================================================

Every resolver here is scoped to one partition and one user: entities of two users are never
compared, so two users' *Lauren* stay two people.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

from neo4j_graphrag.components.resolver import EntityResolver
from neo4j_graphrag.components.types import ResolutionStats
from pydantic import BaseModel, ConfigDict, Field

from kgx.memory import store

MENTION, HAS_MENTION, SAME_AS = "Mention", "HAS_MENTION", "SAME_AS"
RESOLUTION_RUN = "ResolutionRun"
GOLD_PATH = Path(__file__).resolve().parents[1] / "data" / "memory_er_gold.json"
RESERVED_LABELS = ("__Entity__", "__KGBuilder__")

#: Bump when the recommended method or its settings change: ``ensure_resolved`` re-resolves.
VERSION = "2"

Policy = Literal["frequent", "sticky"]


# =============================================================================================
# Names
# =============================================================================================

_DETERMINERS = {"the", "a", "an", "my", "our", "his", "her", "their"}
_QUOTES = "\"'“”‘’«»`"
#: Which labels may be merged with which. Things cross freely (a store typed Organization in one
#: window is typed Place in the next); an Event or a Topic only merges with its own kind.
KIND = {"Person": "thing", "Organization": "thing", "Place": "thing", "Product": "thing", "Project": "thing",
        "Artifact": "thing", "Event": "Event", "Topic": "Topic"}


def kinds_compatible(a: Iterable[str], b: Iterable[str]) -> bool:
    """Do two entities' labels allow a merge? Majority label of each side, mapped by :data:`KIND`."""
    ka, kb = KIND.get(majority_label(list(a)), "thing"), KIND.get(majority_label(list(b)), "thing")
    return ka == kb


#: Tokens too common to block on: a shared "team" or "doc" says nothing about identity.
STOP_TOKENS = {"the", "a", "an", "of", "on", "in", "at", "for", "with", "and", "to", "by", "my", "s"}


def name_key(name: str) -> str:
    """The exact-match key: casefolded, quotes and possessives dropped, ``-_/`` as spaces.

    ``East Janethaven's Foot Locker`` and ``East Janethaven Foot Locker`` share a key, as do
    ``The Finish Line`` and ``Finish Line`` and ``Cyrus-team`` and ``Cyrus team``. Nothing
    else is folded: a key match is the one merge this module makes without other evidence.
    """
    s = unicodedata.normalize("NFKC", name).casefold()
    s = re.sub(r"['’]s\b", "", s)
    s = s.translate({ord(c): None for c in _QUOTES})
    s = re.sub(r"[-_/]", " ", s)
    s = re.sub(r"[^\w\s&+.@#]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    tokens = s.split(" ")
    while len(tokens) > 1 and tokens[0] in _DETERMINERS:
        tokens.pop(0)
    return " ".join(tokens)


def tokens(name: str) -> set[str]:
    return {t for t in name_key(name).split() if t and t not in STOP_TOKENS}


def name_similarity(a: str, b: str) -> dict[str, float]:
    """String features for a pair of names: rapidfuzz ratio and token-set ratio, containment."""
    from rapidfuzz import fuzz

    ka, kb = name_key(a), name_key(b)
    ta, tb = tokens(a), tokens(b)
    return {
        "ratio": fuzz.ratio(ka, kb) / 100.0,
        "token_set": fuzz.token_set_ratio(ka, kb) / 100.0,
        "shared_tokens": float(len(ta & tb)),
        "contained": float(bool(ta and tb) and (ta <= tb or tb <= ta)),
    }


def canonical_name(forms: Sequence[str], *, current: str | None = None, policy: Policy = "sticky") -> str:
    """Pick an entity's display name from its mentions' surface forms.

    ``frequent``: the most frequent form; ties go to the longer form, then alphabetical.
    ``sticky``: an entity that already has a name (``current``) keeps it as long as some mention
    still uses that form, so a name does not flip when a later session uses another form more.
    """
    if not forms:
        return current or ""
    if policy == "sticky" and current and current in forms:
        return current
    counts = Counter(f.strip() for f in forms if f and f.strip())
    return sorted(counts, key=lambda f: (-counts[f], -len(f), f))[0]


def majority_label(labels: Sequence[str]) -> str:
    counts = Counter(labels)
    return sorted(counts, key=lambda lab: (-counts[lab], lab))[0]


def strip_ns(value: str) -> str:
    """``nb22/beam15:t62`` → ``beam15:t62``: gold keys are namespace-free."""
    head, sep, tail = value.partition("/")
    return tail if sep and ":" not in head else value


# =============================================================================================
# Clustering helpers
# =============================================================================================


class UnionFind:
    """Transitive merge sets. graphrag's ``_consolidate_sets`` is a single pass that is not
    transitive (notebook 17 §5.4); this is the fix."""

    def __init__(self, items: Iterable[str] = ()) -> None:
        self.parent: dict[str, str] = {}
        for i in items:
            self.add(i)

    def add(self, x: str) -> None:
        self.parent.setdefault(x, x)

    def find(self, x: str) -> str:
        self.add(x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)

    def groups(self) -> list[set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for x in self.parent:
            out[self.find(x)].add(x)
        return sorted(out.values(), key=lambda s: sorted(s)[0])


def constrained_clusters(items: Iterable[str], same: Sequence[tuple[str, str]], cannot: Iterable[tuple[str, str]]) -> tuple[UnionFind, int]:
    """Union-find over ``same`` edges, in the order given, refusing any union that would put a
    ``cannot`` pair in one cluster. Returns the clusters and how many unions were refused.

    Plain transitive closure lets one wrong ``same`` chain two large clusters together; every
    ``different`` decision already made is a cannot-link that stops it.
    """
    uf = UnionFind(items)
    members: dict[str, set[str]] = {x: {x} for x in uf.parent}
    banned: dict[str, set[str]] = defaultdict(set)
    for a, b in cannot:
        banned[a].add(b)
        banned[b].add(a)
    refused = 0
    for a, b in same:
        ra, rb = uf.find(a), uf.find(b)
        if ra == rb:
            continue
        small, big = (members[ra], members[rb]) if len(members[ra]) <= len(members[rb]) else (members[rb], members[ra])
        if any(banned[x] & big for x in small):
            refused += 1
            continue
        merged = members.pop(ra) | members.pop(rb)
        uf.union(ra, rb)
        members[uf.find(ra)] = merged
    return uf, refused


def consolidate_transitively(pairs: Iterable[set[str]]) -> list[set[str]]:
    uf = UnionFind()
    for p in pairs:
        items = sorted(p)
        for x in items:
            uf.add(x)
        for x in items[1:]:
            uf.union(items[0], x)
    return [g for g in uf.groups() if len(g) > 1]


def overlapping_sets(sets: Sequence[set[str]]) -> int:
    """How many items sit in more than one merge set (graphrag's latent bug, nb 17 §5.4)."""
    seen = Counter(x for s in sets for x in s)
    return sum(1 for n in seen.values() if n > 1)


# =============================================================================================
# Gold and scoring
# =============================================================================================


@dataclass
class Gold:
    """Hand-labelled clusters for one partition. Keys are namespace-free mention ids."""

    partition: str
    mentions: dict[str, str]  # mention id -> gold cluster
    must_not_merge: list[tuple[str, str, str]] = field(default_factory=list)  # (cluster, cluster, why)
    canonical: dict[str, str] = field(default_factory=dict)  # cluster -> canonical name
    selection: str = ""

    @property
    def clusters(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for m, c in self.mentions.items():
            out[c].add(m)
        return dict(out)


def load_gold(path: Path | None = None) -> dict[str, Gold]:
    data = json.loads((path or GOLD_PATH).read_text())
    out = {}
    for part, g in data["partitions"].items():
        out[part] = Gold(part, dict(g["mentions"]), [tuple(x) for x in g.get("must_not_merge", [])],
                         dict(g.get("canonical", {})), g.get("selection", ""))
    return out


def violations(predicted: Mapping[str, str], gold: Gold) -> list[tuple[str, str, str]]:
    """Must-not-merge gold pairs whose mentions share a predicted entity."""
    members = gold.clusters
    out = []
    for a, b, why in gold.must_not_merge:
        pa = {predicted[m] for m in members.get(a, ()) if m in predicted}
        pb = {predicted[m] for m in members.get(b, ()) if m in predicted}
        if pa & pb:
            out.append((a, b, why))
    return out


def score(predicted: Mapping[str, str], gold: Gold) -> dict[str, Any]:
    """B-cubed P/R/F1 over the gold mentions, plus must-not-merge violations."""
    from kgx.resolve import bcubed

    pred = {strip_ns(k): v for k, v in predicted.items()}
    s = bcubed(pred, gold.mentions)
    viol = violations(pred, gold)
    return {"P": s["precision"], "R": s["recall"], "F1": s["f1"], "n": s["n"],
            "must_not_merge": len(gold.must_not_merge), "violations": len(viol)}


# =============================================================================================
# The mention layer
# =============================================================================================


def stamp_mentions(drv: Any, source: str) -> int:
    """Give each entity in ``source`` that has none a ``:Mention`` node and ``mention_id``.

    The id is ``<first evidence turn>:e:<normalised name>`` (namespace stripped), which is unique
    per extraction window and identical in the canonical partition and in any namespaced copy,
    so one gold file scores both. An id already taken in the partition gets a ``#2`` suffix
    (never observed on the series' data). Idempotent.
    """
    from kgx.memory.extract import norm

    rows = store.query(drv, """
        MATCH (e:__Entity__ {source: $source}) WHERE e.mention_id IS NULL AND NOT (e)-[:HAS_MENTION]->()
        OPTIONAL MATCH (e)-[:FROM_MESSAGE]->(m:Message)
        WITH e, m ORDER BY m.position
        RETURN elementId(e) AS id, e.name AS name, e.description AS description, e.first_seen AS first_seen,
               [l IN labels(e) WHERE NOT l IN $reserved][0] AS label, collect(m.id) AS messages
    """, source=source, reserved=list(RESERVED_LABELS))
    taken = {r["id"] for r in store.query(drv, f"MATCH (m:{MENTION} {{source: $source}}) RETURN m.id AS id", source=source)}
    batch = []
    for r in rows:
        first = strip_ns(r["messages"][0]) if r["messages"] else r["id"]
        mid = base = f"{first}:e:{norm(r['name'] or '')}"
        n = 2
        while mid in taken:  # never two mentions with one id (would merge them in scoring)
            mid, n = f"{base}#{n}", n + 1
        taken.add(mid)
        batch.append({"id": r["id"], "mid": mid, "name": r["name"],
                      "label": r["label"], "description": r["description"] or "", "first_seen": r["first_seen"] or "",
                      "messages": r["messages"]})
    if batch:
        drv.execute_query(f"""
            UNWIND $rows AS row
            MATCH (e) WHERE elementId(e) = row.id
            SET e.mention_id = row.mid
            CREATE (e)-[:{HAS_MENTION}]->(:{MENTION} {{id: row.mid, name: row.name, label: row.label,
                description: row.description, first_seen: row.first_seen, messages: row.messages,
                source: e.source, user_id: e.user_id}})
        """, rows=batch)
    return len(batch)


def read_clusters(drv: Any, source: str) -> dict[str, str]:
    """``mention id → elementId of the entity that holds it`` for every mention in ``source``."""
    rows = store.query(drv, f"""
        MATCH (e:__Entity__ {{source: $source}})-[:{HAS_MENTION}]->(m:{MENTION})
        RETURN m.id AS m, elementId(e) AS e""", source=source)
    return {strip_ns(r["m"]): r["e"] for r in rows}


def unlabelled_merges(drv: Any, source: str, gold: Gold) -> list[dict[str, Any]]:
    """Merged entities gold cannot see: two or more distinct name keys, no gold-labelled mention.

    B-cubed only scores the labelled subset; this lists what a resolver did everywhere else.
    """
    rows = store.query(drv, f"""
        MATCH (e:__Entity__ {{source: $source}})-[:{HAS_MENTION}]->(m:{MENTION})
        WITH e, collect(m.id) AS ids, collect(DISTINCT m.name) AS forms, collect(DISTINCT m.label) AS labels
        WHERE size(ids) > 1
        RETURN e.name AS name, ids, forms, labels""", source=source)
    out = []
    for r in rows:
        if any(strip_ns(i) in gold.mentions for i in r["ids"]):
            continue
        if len({name_key(f) for f in r["forms"]}) > 1:
            out.append({"name": r["name"], "labels": sorted(r["labels"]), "mentions": len(r["ids"]),
                        "forms": sorted(r["forms"], key=str.casefold)})
    return sorted(out, key=lambda x: (-x["mentions"], x["name"]))


def entity_count(drv: Any, source: str) -> int:
    return store.query(drv, "MATCH (e:__Entity__ {source: $source}) RETURN count(e) AS n", source=source)[0]["n"]


# =============================================================================================
# Snapshots: reset a namespaced copy without re-ingesting it
# =============================================================================================


def snapshot(drv: Any, source: str) -> dict[str, Any]:
    """Every node of a partition and every relationship between two of them, in memory."""
    nodes = store.query(drv, """
        MATCH (n {source: $source})
        RETURN elementId(n) AS key, labels(n) AS labels, properties(n) AS props ORDER BY key""", source=source)
    rels = store.query(drv, """
        MATCH (a {source: $source})-[r]->(b {source: $source})
        RETURN elementId(a) AS a, elementId(b) AS b, type(r) AS type, properties(r) AS props""", source=source)
    return {"source": source, "nodes": nodes, "rels": rels}


def restore(drv: Any, snap: dict[str, Any], *, batch: int = 500) -> dict[str, int]:
    """Clear the partition and recreate it from :func:`snapshot`. Fresh element ids, same graph."""
    source = snap["source"]
    store.clear(drv, source)
    for i in range(0, len(snap["nodes"]), batch):
        rows = [{"key": n["key"], "labels": n["labels"], "props": n["props"]} for n in snap["nodes"][i:i + batch]]
        drv.execute_query("""CYPHER 25
            UNWIND $rows AS row
            CREATE (n:$(row.labels))
            SET n = row.props, n._snap = row.key""", rows=rows)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in snap["rels"]:
        by_type[r["type"]].append(r)
    for rtype, rels in by_type.items():
        for i in range(0, len(rels), batch * 4):
            drv.execute_query(f"""
                UNWIND $rows AS row
                MATCH (a {{_snap: row.a, source: $source}}), (b {{_snap: row.b, source: $source}})
                CREATE (a)-[r:`{rtype}`]->(b) SET r = row.props""", rows=rels[i:i + batch * 4], source=source)
    drv.execute_query("MATCH (n {source: $source}) WHERE n._snap IS NOT NULL REMOVE n._snap", source=source)
    drv.execute_query("CALL db.awaitIndexes(300)")
    return {"nodes": len(snap["nodes"]), "rels": len(snap["rels"])}


# =============================================================================================
# Merging
# =============================================================================================


def _entity_rows(drv: Any, ids: Sequence[str]) -> dict[str, dict[str, Any]]:
    rows = store.query(drv, f"""
        MATCH (e) WHERE elementId(e) IN $ids
        OPTIONAL MATCH (e)-[:{HAS_MENTION}]->(m:{MENTION})
        RETURN elementId(e) AS id, e.name AS name, e.resolved_by AS resolved, e.first_seen AS first_seen,
               [l IN labels(e) WHERE NOT l IN $reserved] AS labels,
               collect(m.name) AS forms, collect(m.label) AS mlabels, collect(m.id) AS mids""",
                       ids=list(ids), reserved=list(RESERVED_LABELS))
    return {r["id"]: r for r in rows}


def plan_merge(cluster: Sequence[dict[str, Any]], *, policy: Policy = "sticky") -> dict[str, Any]:
    """Decide the survivor, name, aliases and type label for one cluster of entity rows.

    Pure: rows are what :func:`_entity_rows` returns (``id, name, resolved, labels, forms,
    mlabels, mids, first_seen``). The survivor is the already-resolved node with the most mentions
    if there is one (so an entity's element id is stable across incremental runs), else the node
    whose name is the canonical name, else the first by id.
    """
    forms = [f for r in cluster for f in (r["forms"] or [r["name"]])]
    resolved = sorted((r for r in cluster if r.get("resolved")), key=lambda r: (-len(r["mids"] or []), min(r["mids"] or [r["id"]])))
    current = resolved[0]["name"] if resolved else None
    name = canonical_name(forms, current=current, policy=policy)
    if resolved:
        target = resolved[0]
    else:
        # deterministic across re-ingests: the earliest mention, not the element id, breaks ties
        first = lambda r: min(r["mids"] or [r["id"]])  # noqa: E731
        named = sorted((r for r in cluster if r["name"] == name), key=first)
        target = named[0] if named else sorted(cluster, key=first)[0]
    mlabels = [lab for r in cluster for lab in (r["mlabels"] or r["labels"])]
    label = majority_label(mlabels) if mlabels else (target["labels"] or ["Topic"])[0]
    all_labels = {lab for r in cluster for lab in r["labels"]}
    seen = [r["first_seen"] for r in cluster if r.get("first_seen")]
    return {
        "target": target["id"], "ids": [target["id"]] + sorted(r["id"] for r in cluster if r["id"] != target["id"]),
        "name": name, "aliases": sorted({f for f in forms if f and f != name}), "mentions": len(forms),
        "label": label, "drop_labels": sorted(all_labels - {label}), "first_seen": min(seen) if seen else "",
    }


def merge_clusters(drv: Any, clusters: Sequence[Sequence[str]], *, method: str, policy: Policy = "sticky") -> dict[str, Any]:
    """Merge each cluster of entity element ids into one node with ``apoc.refactor.mergeNodes``.

    ``properties: 'discard'`` keeps the survivor's properties (its ``description`` and
    ``embedding``); ``name``, ``aliases``, ``mentions``, ``first_seen`` and ``resolved_by`` are then
    set explicitly, so nothing depends on which node APOC saw first. ``mergeRels: true`` collapses
    parallel relationships of one type to one target; a relationship between two merged nodes
    becomes a self-loop, which is deleted. The node keeps one type label (the mentions' majority).
    The survivor's ``embedding`` is one window's ``name: description`` vector, not a centroid of
    the cluster: a retriever over ``entity_embedding`` sees the survivor's description only.
    Singleton clusters are named too (``resolved_by``), so the sticky policy has a name to keep.
    """
    clusters = [list(c) for c in clusters if c]
    rows = _entity_rows(drv, [i for c in clusters for i in c])
    plans = [plan_merge([rows[i] for i in c if i in rows], policy=policy) for c in clusters if any(i in rows for i in c)]
    merges = [p for p in plans if len(p["ids"]) > 1]
    names_changed = 0
    for i in range(0, len(plans), 200):
        part = plans[i:i + 200]
        res = store.query(drv, f"""
            UNWIND $plans AS p
            MATCH (n) WHERE elementId(n) IN p.ids
            WITH p, n ORDER BY CASE WHEN elementId(n) = p.target THEN 0 ELSE 1 END
            WITH p, collect(n) AS nodes
            WITH p, nodes, nodes[0].name AS before
            CALL apoc.refactor.mergeNodes(nodes, {{properties: 'discard', mergeRels: true}}) YIELD node
            SET node.name = p.name, node.aliases = p.aliases, node.mentions = p.mentions,
                node.first_seen = p.first_seen, node.resolved_by = $method
            WITH p, node, before
            CALL apoc.create.removeLabels(node, p.drop_labels) YIELD node AS n1
            CALL apoc.create.addLabels(n1, [p.label]) YIELD node AS n2
            CALL (n2) {{ MATCH (n2)-[loop]->(n2) WHERE type(loop) <> '{HAS_MENTION}' DELETE loop }}
            RETURN count(DISTINCT n2) AS nodes, sum(CASE WHEN before <> p.name THEN 1 ELSE 0 END) AS renamed""",
                          plans=part, method=method)
        names_changed += sum(r["renamed"] for r in res)
    return {"clusters": len(plans), "merges": len(merges), "nodes_merged": sum(len(p["ids"]) - 1 for p in merges),
            "renamed": names_changed, "plans": plans}


# =============================================================================================
# Reading a partition's entities
# =============================================================================================


@dataclass
class EntityGroup:
    """Entity nodes that share an exact name key: the unit the candidate stage compares."""

    key: str
    ids: list[str]
    names: list[str]
    labels: list[str]
    descriptions: list[str]
    messages: list[str]

    @property
    def name(self) -> str:
        return canonical_name(self.names, policy="frequent")

    @property
    def label(self) -> str:
        return majority_label(self.labels)


def read_groups(drv: Any, source: str) -> tuple[dict[str, EntityGroup], dict[str, str]]:
    """Entities of ``source`` grouped by :func:`name_key` (over the name and every alias).

    Returns ``groups`` by key and ``node → key``. A resolved node with aliases joins the group of
    its canonical name; its aliases are kept on the group's ``names``, so a later comparison sees
    every surface form the entity has had, not one (nb 17 §5.3: node-level resolvers lose them).
    """
    rows = store.query(drv, f"""
        MATCH (e:__Entity__ {{source: $source}})
        OPTIONAL MATCH (e)-[:{HAS_MENTION}]->(m:{MENTION})
        WITH e, collect(m) AS ms
        RETURN elementId(e) AS id, e.name AS name, coalesce(e.aliases, []) AS aliases,
               [l IN labels(e) WHERE NOT l IN $reserved][0] AS label,
               coalesce(e.description, '') AS description,
               [m IN ms | m.name] AS forms, [m IN ms | m.label] AS mlabels,
               [m IN ms | m.description] AS mdesc, reduce(acc = [], m IN ms | acc + coalesce(m.messages, [])) AS messages
        ORDER BY id""", source=source, reserved=list(RESERVED_LABELS))
    uf = UnionFind()
    by_key_nodes: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        uf.add(r["id"])
        for form in {r["name"], *r["aliases"]}:
            if form:
                by_key_nodes[name_key(form)].append(r["id"])
    for ids in by_key_nodes.values():
        for x in ids[1:]:
            uf.union(ids[0], x)
    info = {r["id"]: r for r in rows}
    groups: dict[str, EntityGroup] = {}
    node_key: dict[str, str] = {}
    for members in uf.groups():
        ms = sorted(members)
        names = [f for i in ms for f in (info[i]["forms"] or [info[i]["name"]])]
        key = name_key(canonical_name(names, policy="frequent"))
        while key in groups:
            key += "+"
        groups[key] = EntityGroup(
            key, ms, names,
            [lab for i in ms for lab in (info[i]["mlabels"] or [info[i]["label"]])],
            sorted({d for i in ms for d in (info[i]["mdesc"] or [info[i]["description"]]) if d}),
            sorted({mid for i in ms for mid in info[i]["messages"]}),
        )
        for i in ms:
            node_key[i] = key
    return groups, node_key


# =============================================================================================
# The LLM adjudicator
# =============================================================================================


class SameEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["same", "different", "unsure"]
    reason: str = Field(description="One short sentence")


ADJUDICATOR_SYSTEM = """You decide whether two entity records from one user's conversations with an assistant refer to the same real-world thing.

Each record has the name(s) it was mentioned by, its type(s), short descriptions, and turns that mention it.
- same: the two records are one person, organization, place, product, project, event, document or topic. A short and a long form of one name ("Cyrus" / "Cyrus Ahmadi", "Ultraboost" / "Adidas Ultraboost") are the same when the turns use them for the same thing. Type labels may disagree: the same thing can be typed Product in one turn and Organization in another.
- different: related but distinct things: a brand and one of its products (Adidas / Adidas Ultraboost), two models of one brand, a person and their team or company, a place and a venue inside it, a project and its document or its kickoff meeting, a recurring meeting and one dated occurrence, a broad topic and a narrower one (sneakers / retro sneakers), an event and the thing it is about (an order / the product ordered), a system or service and a piece of work on it (its migration, cutover, fix, pull request, ticket or runbook).
- unsure: the records do not say enough to decide.
Answer from the records only."""


def render_group(g: EntityGroup, texts: Mapping[str, str], *, max_desc: int = 4, max_turns: int = 2, turn_chars: int = 280) -> str:
    """One record as the adjudicator sees it: names, types, descriptions, a few evidence turns."""
    names = Counter(g.names)
    lines = [f"names: {', '.join(n for n, _ in sorted(names.items(), key=lambda x: (-x[1], x[0]))[:4])}",
             f"types: {', '.join(sorted(set(g.labels)))}",
             "descriptions: " + "; ".join(g.descriptions[:max_desc])]
    keys = {name_key(n) for n in g.names}
    hits = [m for m in g.messages if any(k and k in name_key(texts.get(m, "")) for k in keys)]
    for m in (hits or g.messages)[:max_turns]:
        t = re.sub(r"\s+", " ", texts.get(m, ""))
        lines.append(f"turn: {t[:turn_chars]}{' …' if len(t) > turn_chars else ''}")
    return "\n".join(lines)


async def adjudicate(llm: Any, a: str, b: str) -> tuple[SameEntity, dict[str, int]]:
    """One strict-JSON verdict for two rendered records, and the call's token usage.

    A failed call is not a merge: it comes back ``unsure`` with the error as the reason (offline
    and not cached: ``not cached (offline)``).
    """
    from kgx import glm

    messages = [{"role": "system", "content": ADJUDICATOR_SYSTEM},
                {"role": "user", "content": f"RECORD A\n{a}\n\nRECORD B\n{b}"}]
    try:
        response = await llm.ainvoke(messages, response_format=SameEntity)
    except Exception as e:  # noqa: BLE001
        miss = isinstance(e, glm.CacheMiss) or isinstance(e.__cause__, glm.CacheMiss)
        return SameEntity(verdict="unsure", reason="not cached (offline)" if miss else type(e).__name__), {}
    usage = response.usage.model_dump() if response.usage else {}
    return SameEntity.model_validate_json(response.content), usage


# =============================================================================================
# Resolvers (graphrag EntityResolver subclasses)
# =============================================================================================


@dataclass
class PairDecision:
    a: str
    b: str
    cosine: float
    ratio: float
    token_set: float
    shared_tokens: int
    contained: bool
    route: str  # exact | auto_same | auto_different | llm
    verdict: str = ""
    reason: str = ""


class _ScopedResolver(EntityResolver):
    """Shared plumbing: one partition, one user, and merges through :func:`merge_clusters`."""

    method = "scoped"

    def __init__(self, driver: Any, source: str, *, user_id: str | None = None, policy: Policy = "sticky") -> None:
        super().__init__(driver, filter_query=f"WHERE entity.source = '{source}'")
        self.source = source
        self.user_id = user_id or self._user_id(driver, source)
        self.policy = policy
        self.last: dict[str, Any] = {}

    @staticmethod
    def _user_id(driver: Any, source: str) -> str:
        rows = store.query(driver, "MATCH (e:__Entity__ {source: $s}) RETURN DISTINCT e.user_id AS u", s=source)
        users = [r["u"] for r in rows if r["u"]]
        if len(users) > 1:
            raise ValueError(f"{source} holds {len(users)} users; pass user_id")
        return users[0] if users else ""

    def _finish(self, groups: dict[str, EntityGroup], uf: UnionFind, started: float, **extra: Any) -> ResolutionStats:
        clusters = [[i for k in comp for i in groups[k].ids] for comp in uf.groups()]
        before = sum(len(g.ids) for g in groups.values())
        merged = merge_clusters(self.driver, clusters, method=self.method, policy=self.policy)
        self.last = {"nodes_before": before, "nodes_after": len(clusters), "groups": len(groups),
                     "merges": merged["merges"], "nodes_merged": merged["nodes_merged"],
                     "seconds": time.perf_counter() - started, **extra}
        return ResolutionStats(number_of_nodes_to_resolve=before, number_of_created_nodes=len(clusters))


class VectorCandidateResolver(_ScopedResolver):
    """Exact-key groups, vector and token candidates, rules, and an LLM for the uncertain band.

    1. **Groups.** Nodes whose name (or any alias) shares a :func:`name_key` are one group, free.
    2. **Candidates** between groups: each node's ``k`` nearest neighbours in the
       ``entity_embedding`` index, searched with the Cypher 25 ``SEARCH`` clause and an in-index
       ``WHERE c.source = $source AND c.user_id = $user_id`` (so another user's entities are never
       candidates), plus every pair of groups sharing a name token. Labels are not a block:
       *Foot Locker* typed Organization and *East Janethaven Foot Locker* typed Place are compared.
    3. **Rules.** ``kind_wall``: a group whose majority label is Event or Topic is not compared
       with a group of another kind (:data:`KIND`); exact-key groups may still mix labels. ``auto_same`` when the keys are near-identical (ratio ≥ ``same_ratio``),
       the numbers in the names agree and the embeddings agree (cosine ≥ ``same_cosine``).
       ``auto_different`` when the names share no token and are not similar strings (ratio <
       ``llm_ratio``), or cosine < ``min_cosine``: a vector neighbour with an unrelated name is a
       relative, not a duplicate. ``kind_skip``: pairs of a kind not in ``llm_kinds`` (default:
       things only, so Events and Topics merge on exact keys alone) are not adjudicated.
    4. **LLM** (``llm``; e.g. ``glm.llm("small")``) for the rest: strict JSON same/different/unsure
       over the two groups' names, types, descriptions and evidence turns. ``llm=None`` treats the
       band as different (rules only). Token usage and list-price cost are kept on ``llm_usage``.
    5. **Clusters** by union-find over ``same`` edges, strongest first, refusing any union that
       would join two groups already judged ``different`` (``constrained``; see
       :func:`constrained_clusters`), then merged by :func:`merge_clusters`.
    """

    method = "vector+llm"

    def __init__(self, driver: Any, source: str, *, user_id: str | None = None, llm: Any = None, k: int = 8,
                 same_ratio: float = 0.92, same_cosine: float = 0.80, llm_ratio: float = 0.75,
                 min_cosine: float = 0.30, max_token_groups: int = 15, kind_wall: bool = True,
                 llm_kinds: Iterable[str] = ("thing",), constrained: bool = True, concurrency: int = 8, policy: Policy = "sticky", dry_run: bool = False) -> None:
        super().__init__(driver, source, user_id=user_id, policy=policy)
        self.llm, self.k = llm, k
        self.same_ratio, self.same_cosine, self.llm_ratio = same_ratio, same_cosine, llm_ratio
        self.min_cosine, self.max_token_groups, self.kind_wall = min_cosine, max_token_groups, kind_wall
        self.llm_kinds = set(llm_kinds)
        self.constrained = constrained
        self.concurrency = concurrency
        self.dry_run = dry_run
        self.decisions: list[PairDecision] = []
        self.llm_usage: dict[str, float] = {"calls": 0, "prompt": 0, "completion": 0, "usd": 0.0}
        if llm is not None:
            self.method = f"vector+llm:{getattr(llm, 'model_name', '?')}"
        else:
            self.method = "vector+rules"

    def _account(self, usage: Mapping[str, Any]) -> None:
        """Token usage and list-price cost of the adjudicator's calls, cached or live alike."""
        from kgx import glm

        prompt = int(usage.get("request_tokens") or usage.get("prompt_tokens") or 0)
        completion = int(usage.get("response_tokens") or usage.get("completion_tokens") or 0)
        self.llm_usage["calls"] += 1
        self.llm_usage["prompt"] += prompt
        self.llm_usage["completion"] += completion
        if usage:
            self.llm_usage["usd"] += glm.cost_usd(getattr(self.llm, "model_name", ""), prompt, 0, completion)

    def vector_pairs(self) -> list[dict[str, Any]]:
        """``(a, b, cosine)`` for each node's ``k`` nearest neighbours inside the partition and user."""
        rows = store.query(self.driver, """CYPHER 25
            MATCH (e:__Entity__ {source: $source}) WHERE e.embedding IS NOT NULL
            CALL (e) {
              MATCH (c:__Entity__)
              SEARCH c IN (VECTOR INDEX entity_embedding FOR e.embedding
                           WHERE c.source = $source AND c.user_id = $user_id LIMIT $k) SCORE AS score
              RETURN c, score
            }
            WITH e, c, score WHERE e <> c
            RETURN elementId(e) AS a, elementId(c) AS b, score""",
                           source=self.source, user_id=self.user_id, k=self.k + 1)
        # Neo4j's cosine score is (1 + cos) / 2; report the cosine itself.
        return [{"a": r["a"], "b": r["b"], "cosine": 2 * r["score"] - 1} for r in rows]

    def candidates(self, groups: dict[str, EntityGroup], node_key: dict[str, str]) -> dict[tuple[str, str], float]:
        pairs: dict[tuple[str, str], float] = {}
        for p in self.vector_pairs():
            ka, kb = node_key.get(p["a"]), node_key.get(p["b"])
            if ka and kb and ka != kb:
                key = (min(ka, kb), max(ka, kb))
                pairs[key] = max(pairs.get(key, -1.0), p["cosine"])
        by_token: dict[str, list[str]] = defaultdict(list)
        for k, g in groups.items():
            for t in {t for n in set(g.names) for t in tokens(n)}:
                by_token[t].append(k)
        for t, keys in by_token.items():
            keys = sorted(set(keys))
            if len(keys) > self.max_token_groups or len(t) < 3:  # a word, not a name
                continue
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    pairs.setdefault((a, b), float("nan"))
        return pairs

    def _cosines(self, groups: dict[str, EntityGroup], pairs: Iterable[tuple[str, str]]) -> dict[tuple[str, str], float]:
        """Exact cosine between group centroids, for pairs the index did not return."""
        import numpy as np

        need = {k for p in pairs for k in p}
        ids = [i for k in need for i in groups[k].ids]
        rows = store.query(self.driver, "MATCH (e) WHERE elementId(e) IN $ids AND e.embedding IS NOT NULL "
                                        "RETURN elementId(e) AS id, e.embedding AS v", ids=ids)
        vec = {r["id"]: np.asarray(r["v"], dtype=float) for r in rows}
        cent = {}
        for k in need:
            vs = [vec[i] for i in groups[k].ids if i in vec]
            if vs:
                c = np.mean(vs, axis=0)
                cent[k] = c / (np.linalg.norm(c) or 1.0)
        return {p: float(cent[p[0]] @ cent[p[1]]) if p[0] in cent and p[1] in cent else 0.0 for p in pairs}

    def route(self, a: EntityGroup, b: EntityGroup, cosine: float) -> PairDecision:
        best = max((name_similarity(x, y) for x in set(a.names) for y in set(b.names)), key=lambda s: (s["ratio"], s["token_set"]))
        d = PairDecision(a.key, b.key, cosine, best["ratio"], best["token_set"], int(best["shared_tokens"]), bool(best["contained"]), "")
        numbers_agree = any(_numbers(x) == _numbers(y) for x in set(a.names) for y in set(b.names))
        if self.kind_wall and not kinds_compatible(a.labels, b.labels):
            d.route, d.verdict = "kind_wall", "different"
        elif d.ratio >= self.same_ratio and cosine >= self.same_cosine and numbers_agree:
            d.route, d.verdict = "auto_same", "same"
        elif (d.shared_tokens == 0 and d.ratio < self.llm_ratio) or cosine < self.min_cosine:
            d.route, d.verdict = "auto_different", "different"
        elif KIND.get(majority_label(a.labels), "thing") not in self.llm_kinds:
            d.route, d.verdict = "kind_skip", "different"
        else:
            d.route = "llm"
        return d

    def _texts(self, groups: dict[str, EntityGroup], keys: Iterable[str]) -> dict[str, str]:
        mids = sorted({m for k in keys for m in groups[k].messages})
        rows = store.query(self.driver, "MATCH (m:Message) WHERE m.id IN $ids RETURN m.id AS id, m.text AS text", ids=mids)
        return {r["id"]: r["text"] or "" for r in rows}

    async def decide(self, groups: dict[str, EntityGroup], node_key: dict[str, str]) -> list[PairDecision]:
        cands = self.candidates(groups, node_key)
        missing = [p for p, c in cands.items() if c != c]  # NaN: token pair the index did not return
        exact = self._cosines(groups, missing)
        decisions = [self.route(groups[a], groups[b], exact.get((a, b), c) if c != c else c)
                     for (a, b), c in sorted(cands.items())]
        band = [d for d in decisions if d.route == "llm"]
        if band and self.llm is not None:
            texts = self._texts(groups, {k for d in band for k in (d.a, d.b)})
            sem = asyncio.Semaphore(self.concurrency)

            async def one(d: PairDecision) -> None:
                ra, rb = sorted([render_group(groups[d.a], texts), render_group(groups[d.b], texts)])
                async with sem:
                    v, usage = await adjudicate(self.llm, ra, rb)
                d.verdict, d.reason = v.verdict, v.reason
                if not usage:  # no response: an error or an offline cache miss, not a verdict
                    d.route = "llm_failed"
                self._account(usage)

            await asyncio.gather(*(one(d) for d in band))
        else:
            for d in band:
                d.verdict, d.reason = "different", "no adjudicator"
        return decisions

    async def run(self) -> ResolutionStats:  # type: ignore[override]
        started = time.perf_counter()
        groups, node_key = read_groups(self.driver, self.source)
        self.decisions = await self.decide(groups, node_key)
        order = {"auto_same": 0, "llm": 1}
        same = [(d.a, d.b) for d in sorted(self.decisions, key=lambda d: (order.get(d.route, 2), -d.cosine, d.a, d.b))
                if d.verdict == "same"]
        cannot = [(d.a, d.b) for d in self.decisions if d.verdict == "different"] if self.constrained else []
        uf, refused = constrained_clusters(sorted(groups), same, cannot)
        routes = Counter(d.route for d in self.decisions)
        extra = {"pairs": len(self.decisions), "kind_wall": routes["kind_wall"], "kind_skip": routes["kind_skip"], "auto_same": routes["auto_same"],
                 "auto_different": routes["auto_different"], "llm_pairs": routes["llm"] + routes["llm_failed"],
                 "llm_same": sum(d.route == "llm" and d.verdict == "same" for d in self.decisions),
                 "llm_unsure": sum(d.route == "llm" and d.verdict == "unsure" for d in self.decisions),
                 "refused_unions": refused, "llm_usd": round(self.llm_usage["usd"], 4),
                 "llm_failed": routes["llm_failed"]}
        if self.dry_run:
            self.last = {"seconds": time.perf_counter() - started, **extra}
            return ResolutionStats(number_of_nodes_to_resolve=len(node_key))
        return self._finish(groups, uf, started, **extra)


class GdsResolver(_ScopedResolver):
    """Resolution with the GDS Python client (2.x: ``gds.knn``, ``gds.node_similarity``, ``gds.wcc``).

    1. Exact-key groups as above; their members are joined by ``SAME_AS`` relationships.
    2. Two projections of the partition. ``<prefix>_<source>``: entities (with ``embedding``) and
       the messages they come from (``FROM_MESSAGE``). ``<prefix>_<source>_ctx``: each entity →
       the exact-key groups it is mentioned *with* (other entities citing the same turns), so
       two entities with similar company have similar out-neighbourhoods.
    3. ``gds.knn`` over the embeddings proposes pairs. GDS scores cosine as ``(1 + cos) / 2``;
       ``cosine_cutoff`` is a raw cosine and is converted (0.70 → knn ``similarityCutoff`` 0.85),
       and ``self.pairs`` stores raw cosines. knn's sampling makes the pair set depend slightly on
       node order (``random_seed`` and ``concurrency=1`` fix it for one graph, not across rebuilds).
    4. ``gds.node_similarity`` on each projection gives two Jaccard signals per pair: shared
       messages (``cooccur``: 1.0 when two entities came from the same extraction window) and
       shared company (``context``). Both are kept on ``self.pairs`` for measurement.
    5. A proposed pair becomes ``SAME_AS`` when the names agree (token-set ratio ≥ ``name_cutoff``,
       a shared token, no differing numbers) and, if set, ``context`` ≥ ``min_context`` and
       ``cooccur`` ≤ ``max_cooccur``. No LLM.
    6. Project the ``SAME_AS`` graph, ``gds.wcc`` → clusters, :func:`merge_clusters`; every
       projection is dropped and every ``SAME_AS`` relationship and temporary property removed.
    """

    method = "gds"

    def __init__(self, driver: Any, source: str, *, user_id: str | None = None, gds: Any = None,
                 top_k: int = 10, cosine_cutoff: float = 0.70, name_cutoff: float = 0.80,
                 min_context: float | None = None, max_cooccur: float | None = None, prefix: str = "er",
                 policy: Policy = "sticky") -> None:
        super().__init__(driver, source, user_id=user_id, policy=policy)
        if gds is None:
            from graphdatascience import GraphDataScience

            gds = GraphDataScience(driver, show_progress=False)
        self.gds = gds
        self.top_k, self.cosine_cutoff, self.name_cutoff = top_k, cosine_cutoff, name_cutoff
        self.min_context, self.max_cooccur = min_context, max_cooccur
        self.graph_name = f"{prefix}_{re.sub(r'[^A-Za-z0-9]', '_', source)}"
        self.pairs: list[dict[str, Any]] = []

    def graph_names(self) -> list[str]:
        return [self.graph_name, self.graph_name + "_ctx", self.graph_name + "_same"]

    def drop_graphs(self) -> None:
        for name in self.graph_names():
            if self.gds.graph.exists(name):
                self.gds.graph.get(name).drop()

    def _element_ids(self, ids: Iterable[int]) -> dict[int, str]:
        """GDS node ids → element ids, through ``gds.util.asNode`` (not the deprecated ``id()``)."""
        rows = store.query(self.driver, "UNWIND $ids AS n RETURN n, elementId(gds.util.asNode(n)) AS id",
                           ids=sorted({int(i) for i in ids}))
        return {r["n"]: r["id"] for r in rows}

    def accept(self, p: dict[str, Any]) -> bool:
        ok = p["token_set"] >= self.name_cutoff and p["shared_tokens"] > 0 and p["same_numbers"] and p["kinds_ok"]
        if self.min_context is not None:
            ok = ok and p["context"] >= self.min_context
        if self.max_cooccur is not None:
            ok = ok and p["cooccur"] <= self.max_cooccur
        return ok

    async def run(self) -> ResolutionStats:  # type: ignore[override]
        started = time.perf_counter()
        groups, node_key = read_groups(self.driver, self.source)
        self.drop_graphs()
        rows = [{"id": i, "key": k, "rep": groups[k].ids[0] == i} for i, k in node_key.items()]
        self.driver.execute_query("UNWIND $rows AS r MATCH (e) WHERE elementId(e) = r.id SET e._er_key = r.key, e._er_rep = r.rep",
                                  rows=rows)
        try:
            G, _ = self.gds.graph.project.cypher("""
                MATCH (e:__Entity__ {source: $source}) WHERE e.embedding IS NOT NULL
                OPTIONAL MATCH (e)-[:FROM_MESSAGE]->(m:Message)
                RETURN gds.graph.project($graph, e, m,
                    {sourceNodeLabels: ['Entity'], targetNodeLabels: ['Message'],
                     sourceNodeProperties: e {.embedding}, targetNodeProperties: {}})""",
                                                 source=self.source, graph=self.graph_names()[0])
            C, _ = self.gds.graph.project.cypher("""
                MATCH (e:__Entity__ {source: $source})
                OPTIONAL MATCH (e)-[:FROM_MESSAGE]->(:Message)<-[:FROM_MESSAGE]-(o:__Entity__ {source: $source})
                WHERE o._er_key <> e._er_key
                WITH e, collect(DISTINCT o._er_key) AS keys
                OPTIONAL MATCH (r:__Entity__ {source: $source, _er_rep: true}) WHERE r._er_key IN keys
                RETURN gds.graph.project($graph, e, r)""", source=self.source, graph=self.graph_names()[1])
            try:
                knn = self.gds.knn.stream(G, node_properties="embedding", top_k=self.top_k,
                                          similarity_cutoff=(1 + self.cosine_cutoff) / 2, node_labels=["Entity"],
                                          random_seed=42, concurrency=1)
                cooc = self.gds.node_similarity.stream(G, top_k=100, similarity_cutoff=0.0)
                ctx = self.gds.node_similarity.stream(C, top_k=100, similarity_cutoff=0.0)
            finally:
                G.drop()
                C.drop()
            eid = self._element_ids([*knn.node1, *knn.node2, *cooc.node1, *cooc.node2, *ctx.node1, *ctx.node2])
            jac = {name: {(eid[int(r.node1)], eid[int(r.node2)]): float(r.similarity) for r in df.itertuples()}
                   for name, df in (("cooccur", cooc), ("context", ctx))}
            same: set[tuple[str, str]] = {(g.ids[0], x) for g in groups.values() for x in g.ids[1:]}
            best_pair: dict[tuple[str, str], dict[str, Any]] = {}
            for r in knn.itertuples():
                a, b = eid[int(r.node1)], eid[int(r.node2)]
                ka, kb = node_key.get(a), node_key.get(b)
                if not ka or not kb or ka == kb:
                    continue
                key = (min(ka, kb), max(ka, kb))
                cosine = 2 * float(r.similarity) - 1  # GDS knn cosine is (1 + cos) / 2
                if key in best_pair and best_pair[key]["cosine"] >= cosine:
                    continue
                ga, gb = groups[key[0]], groups[key[1]]
                sims = [name_similarity(x, y) | {"same_numbers": _numbers(x) == _numbers(y)}
                        for x in set(ga.names) for y in set(gb.names)]
                s = max(sims, key=lambda d: (d["same_numbers"], d["token_set"]))
                best_pair[key] = {"a": key[0], "b": key[1], "na": a, "nb": b, "cosine": cosine,
                                  "token_set": s["token_set"], "shared_tokens": int(s["shared_tokens"]),
                                  "same_numbers": bool(s["same_numbers"]), "kinds_ok": kinds_compatible(ga.labels, gb.labels),
                                  "cooccur": max(jac["cooccur"].get((x, y), 0.0) for x in ga.ids for y in gb.ids),
                                  "context": jac["context"].get((a, b), jac["context"].get((b, a), 0.0))}
            self.pairs = sorted(best_pair.values(), key=lambda p: (p["a"], p["b"]))
            for p in self.pairs:
                p["same"] = self.accept(p)
                if p["same"]:
                    same.add((p["na"], p["nb"]))
            self.driver.execute_query(f"""
                UNWIND $pairs AS p MATCH (a) WHERE elementId(a) = p[0] MATCH (b) WHERE elementId(b) = p[1]
                MERGE (a)-[:{SAME_AS} {{source: $source}}]->(b)""", pairs=[list(p) for p in sorted(same)], source=self.source)
            S, _ = self.gds.graph.project.cypher(f"""
                MATCH (e:__Entity__ {{source: $source}})
                OPTIONAL MATCH (e)-[:{SAME_AS}]->(f:__Entity__ {{source: $source}})
                RETURN gds.graph.project($graph, e, f, {{}}, {{undirectedRelationshipTypes: ['*']}})""",
                                                 source=self.source, graph=self.graph_names()[2])
            try:
                wcc = self.gds.wcc.stream(S, concurrency=1)
            finally:
                S.drop()
            eid.update(self._element_ids(wcc.nodeId))
            comps: dict[int, list[str]] = defaultdict(list)
            for r in wcc.itertuples():
                comps[int(r.componentId)].append(eid[int(r.nodeId)])
        finally:
            self.driver.execute_query(f"MATCH (:__Entity__ {{source: $source}})-[r:{SAME_AS}]->() DELETE r", source=self.source)
            self.driver.execute_query("MATCH (e:__Entity__ {source: $source}) REMOVE e._er_key, e._er_rep", source=self.source)
            self.drop_graphs()
        before = len(node_key)
        merged = merge_clusters(self.driver, sorted(comps.values()), method=self.method, policy=self.policy)
        self.last = {"nodes_before": before, "nodes_after": len(comps), "groups": len(groups),
                     "knn_pairs": len(self.pairs), "knn_same": sum(p["same"] for p in self.pairs),
                     "merges": merged["merges"], "nodes_merged": merged["nodes_merged"],
                     "seconds": time.perf_counter() - started}
        return ResolutionStats(number_of_nodes_to_resolve=before, number_of_created_nodes=len(comps))


def _numbers(name: str) -> set[str]:
    """Digit runs in a name: ``Brooks Ghost 14`` and ``Brooks Ghost 15`` are two models."""
    return set(re.findall(r"\d+", name))


# =============================================================================================
# The user is not a Person
# =============================================================================================


def user_names(source: str) -> list[str]:
    """The names a partition's user goes by, from the benchmark's own profile."""
    from kgx import bench

    src = strip_ns(source)
    if src.startswith("beam:"):
        profile = (bench.beam_conversation(src.split(":", 1)[1]).user_profile or {}).get("user_info", "")
        m = re.search(r"Name:\s*([^\n•]+)", profile)
        full = m.group(1).strip() if m else ""
        return [full, full.split()[0]] if full else []
    if src.startswith("dolphin:"):
        persona = src.split(":", 1)[1]
        return {"alex": ["Alex Valdez", "Alex"]}.get(persona, [persona.capitalize()])
    return []


def link_user_identity(drv: Any, source: str, names: Sequence[str] | None = None, *, user_id: str | None = None) -> list[dict[str, Any]]:
    """Entities whose name is the user's → ``(:User)-[:SAME_AS]->(entity)``. Returns them.

    Person entities only, matched on :func:`name_key`. The entity is linked, not merged into the
    ``User`` node, so the evidence edges stay where they are and the link can be undone.
    """
    keys = sorted({name_key(n) for n in (names if names is not None else user_names(source)) if n})
    if not keys:
        return []
    rows = store.query(drv, "MATCH (e:__Entity__:Person {source: $s}) RETURN elementId(e) AS id, e.name AS name, "
                            "e.user_id AS user_id", s=source)
    hits = [r for r in rows if name_key(r["name"] or "") in keys]
    if hits:
        drv.execute_query(f"""
            UNWIND $hits AS h MATCH (e) WHERE elementId(e) = h.id
            MATCH (u:{store.USER} {{id: coalesce($user_id, h.user_id)}})
            MERGE (u)-[:{SAME_AS}]->(e)""", hits=hits, user_id=user_id)
    return hits


# =============================================================================================
# The canonical graph
# =============================================================================================

#: The partitions ``ensure_resolved`` resolves. ``state:travel`` is left alone: its Artifacts
#: are ids, already one node per id per trajectory by construction.
RESOLVED_PARTITIONS = ("beam:15", "beam:16", "beam:11", "beam:17", "dolphin:alex")


def recommended(drv: Any, source: str, **kw: Any) -> EntityResolver:
    """The method notebook 22 recommends, configured as it was measured."""
    from kgx import glm

    return VectorCandidateResolver(drv, source, llm=glm.llm("small"), **kw)


def resolution_runs(drv: Any) -> list[dict[str, Any]]:
    return store.query(drv, f"MATCH (r:{RESOLUTION_RUN}) RETURN r {{.*}} AS run ORDER BY r.source")


def ensure_resolved(drv: Any, sources: Iterable[str] | None = None, *, force: bool = False) -> list[dict[str, Any]]:
    """Resolve each canonical partition once; afterwards a no-op (one query per partition).

    A ``(:ResolutionRun {source, method, version})`` node records each run with its counts. A
    partition is skipped when it has a run of the current :data:`VERSION` *and* no entity with
    ``resolved_by IS NULL`` (so entities ingested after the run are resolved by the next call),
    unless ``force``. If any adjudication failed (an API error, or offline with the call not
    cached), no run is recorded and the row says ``recorded: False``; unadjudicated pairs are left
    unmerged, and the next call tries again. LLM calls go through the
    ``kgx.glm`` cache under the tag ``nb22.ensure.<source>``.
    """
    from kgx import glm
    from kgx.memory.build import _aclose, _run

    out = []
    for source in sources or RESOLVED_PARTITIONS:
        done = store.query(drv, f"""
            OPTIONAL MATCH (r:{RESOLUTION_RUN} {{source: $s, version: $v}})
            RETURN r {{.*}} AS r, COUNT {{ MATCH (e:__Entity__ {{source: $s}}) WHERE e.resolved_by IS NULL }} AS unresolved""",
                           s=source, v=VERSION)[0]
        if done["r"] and not done["unresolved"] and not force:
            out.append({**done["r"], "skipped": True})
            continue
        before = entity_count(drv, source)
        stamped = stamp_mentions(drv, source)
        resolver = recommended(drv, source)

        async def go() -> Any:
            try:
                return await resolver.run()
            finally:
                await _aclose(getattr(resolver, "llm", None))

        with glm.tag(f"nb22.ensure.{source}"):
            _run(go())
        failed = int(resolver.last.get("llm_failed", 0))
        if failed:
            # Unadjudicated pairs were left unmerged (safe), but this is not the recommended
            # method's result: record nothing, so the next call resolves the partition again.
            out.append({"source": source, "skipped": False, "llm_failed": failed, "recorded": False})
            continue
        identity = link_user_identity(drv, source)
        after = entity_count(drv, source)
        stats = {k: v for k, v in resolver.last.items() if isinstance(v, (int, float, str))}
        row = {"source": source, "method": resolver.method, "version": VERSION, "entities_before": before,
               "entities_after": after, "mentions": stamped, "user_identity_links": len(identity),
               "llm_failed": 0, **{k: v for k, v in stats.items() if k in ("llm_pairs", "llm_same", "merges", "seconds")}}
        drv.execute_query(f"MERGE (r:{RESOLUTION_RUN} {{source: $s}}) SET r = $row, r.at = datetime()",
                          s=source, row=row)
        out.append({**row, "skipped": False, "recorded": True})
    return out
