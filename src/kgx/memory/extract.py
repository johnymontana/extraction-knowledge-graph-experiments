"""Memory extraction as neo4j-graphrag components.

Everything here subclasses a graphrag base class, so it drops into the package's ``Pipeline``,
``SimpleKGPipeline``-style wiring and the v2 dataflow DSL unchanged:

* :class:`MemoryExtractor` — an ``EntityRelationExtractor``. One LLM call per window of target
  turns, under OpenAI strict structured output (:class:`~kgx.memory.schema.MemoryExtraction`),
  emitting entities, typed memory nodes and relations, each linked by ``FROM_MESSAGE`` to the
  exact turns that evidence it.
* :class:`ToolCallExtractor` — an ``EntityRelationExtractor`` with no LLM: tool calls in an agent
  trajectory are already structured, so their arguments and results become graph structure
  deterministically (STATE-Bench's ``ORD-6014 → ITEM-9090``).
* :class:`MemoryWriter` — a ``Neo4jWriter`` that adds the shared ``Memory`` label.
* :class:`BatchOpenAIEmbeddings` — graphrag's ``OpenAIEmbeddings`` plus ``embed_many``: 1.24
  embeds one text per request (issue #717 asks for batching).
* :class:`GraphEmbedder` — a ``Component`` that embeds memory statements and entity names
  inside a ``Neo4jGraph`` before it is written.
* :func:`ingest` — the components above, called in order for one episode.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from pydantic import validate_call

from neo4j_graphrag.components.base import Component, DataModel
from neo4j_graphrag.components.entity_relation_extractor import EntityRelationExtractor, OnError
from neo4j_graphrag.components.kg_writer import KGWriterModel, Neo4jWriter
from neo4j_graphrag.components.lexical_graph import LexicalGraphBuilder
from neo4j_graphrag.components.types import (
    DocumentInfo,
    LexicalGraphConfig,
    Neo4jGraph,
    Neo4jNode,
    Neo4jRelationship,
    TextChunk,
    TextChunks,
)
from neo4j_graphrag.embeddings import OpenAIEmbeddings

from kgx.memory import store
from kgx.memory.schema import ENTITY_TYPES, MEMORY_KINDS, MEMORY_LABELS, RELATION_TYPES, MemoryExtraction

log = logging.getLogger(__name__)

#: The lexical graph of a conversation, in graphrag's own configuration object.
CONVERSATION_LEXICAL_GRAPH = LexicalGraphConfig(
    document_node_label=store.SESSION,
    chunk_node_label=store.MESSAGE,
    chunk_to_document_relationship_type=store.IN_SESSION,
    next_chunk_relationship_type=store.NEXT_MESSAGE,
    node_to_chunk_relationship_type=store.FROM_MESSAGE,
)


def norm(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s&+.-]", "", name.lower())).strip()


# =============================================================================================
# The extraction prompt
# =============================================================================================

SYSTEM_PROMPT = """You extract long-term memory for a personal assistant from a conversation between a User and an Assistant.

Read the TARGET turns (marked >>>). Earlier turns are context only: do not extract from them.

Return three lists.

ENTITIES — named things the target turns mention that are worth remembering. Types:
{entity_types}
The user is never an entity; refer to them as subject "user".

MEMORIES — what the assistant should remember about the user. Kinds:
{memory_kinds}
Rules:
- Only what the USER states, or what the user confirms or accepts from the assistant. Assistant suggestions the user has not accepted are not memories.
- `statement`: one self-contained third-person sentence that makes sense with no context ("The user prefers sneakers in neutral colours like black or grey.").
- `aspect`: a short, stable key naming WHAT the memory is about, reused verbatim for later memories on the same thing, so that a later value can replace an earlier one ("sneaker colour", "Foot Locker visit time", "monthly food budget", "running shoe size").
- `value`: the shortest value for that aspect ("4 PM", "size 11.5", "$150").
- `polarity`: negative for dislikes/avoidances/rejections, positive for likes/choices, neutral otherwise.
- `certainty`: stated, tentative ("thinking about", "might"), hypothetical ("if"), negated ("not", "never", "no longer").
- `valid_from` / `valid_until`: ISO dates only when the text gives or implies them, using the turn dates; else "".
- A change of mind is a NEW memory with the same aspect and the new value; say what changed in the statement ("The user rescheduled the Foot Locker visit to 4 PM.").
- Skip small talk, generic questions, and anything only true for this one message.
- `evidence`: the ids of the target turns that state the memory.

RELATIONS — between entities only, using: {relation_types}.

Return empty lists when there is nothing worth remembering."""


def system_prompt() -> str:
    fmt = lambda d: "\n".join(f"- {k}: {v}" for k, v in d.items())  # noqa: E731
    return SYSTEM_PROMPT.format(
        entity_types=fmt(ENTITY_TYPES), memory_kinds=fmt(MEMORY_KINDS), relation_types=", ".join(RELATION_TYPES)
    )


def _short_id(chunk: TextChunk) -> str:
    return (chunk.metadata or {}).get("id", chunk.uid).rsplit(":", 1)[-1]


def _date(chunk: TextChunk) -> str:
    ts = (chunk.metadata or {}).get("ts") or ""
    return ts[:10]


def render_window(context: list[TextChunk], targets: list[TextChunk], *, context_chars: int, target_chars: int) -> str:
    lines = []
    for c in context:
        text = c.text if len(c.text) <= context_chars else c.text[:context_chars] + " […]"
        lines.append(f"    [{_short_id(c)}] {(c.metadata or {}).get('role', '?').capitalize()} ({_date(c)}): {text}")
    for t in targets:
        text = t.text if len(t.text) <= target_chars else t.text[:target_chars] + " […]"
        lines.append(f">>> [{_short_id(t)}] {(t.metadata or {}).get('role', '?').capitalize()} ({_date(t)}): {text}")
    return "\n".join(lines)


# =============================================================================================
# MemoryExtractor
# =============================================================================================


@dataclass
class CallRecord:
    """One extraction call, kept for analysis: what went in, what came out."""

    targets: list[str]
    prompt: str
    result: MemoryExtraction | None
    usage: dict[str, int] = field(default_factory=dict)
    error: str | None = None


class MemoryExtractor(EntityRelationExtractor):
    """Extract entities, memories and relations from conversation turns.

    Args:
        llm: a graphrag LLM with ``supports_structured_output`` (``kgx.glm.llm("extract")``).
        targets_per_call: consecutive target turns per LLM call. Larger windows amortise the
            instructions and reasoning over more turns; smaller ones keep evidence ids crisp.
        context_turns: turns before the window shown as context (not extracted from).
        target_roles: which roles' turns are extraction targets. BEAM: ``("user",)``; the
            assistant's turns are context. DolphinBench has only user turns.
        context_chars / target_chars: truncation, because BEAM's assistant turns run long.
    """

    def __init__(
        self,
        llm: Any,
        *,
        targets_per_call: int = 4,
        context_turns: int = 2,
        target_roles: tuple[str, ...] = ("user",),
        context_chars: int = 600,
        target_chars: int = 4000,
        max_concurrency: int = 8,
        on_error: OnError = OnError.IGNORE,
        create_lexical_graph: bool = True,
    ) -> None:
        # A config file (PipelineRunner) passes on_error as the string "RAISE", which never equals
        # OnError.RAISE; coerce it, or a RAISE from config silently behaves as IGNORE (notebook 24).
        on_error = OnError(on_error) if isinstance(on_error, str) else on_error
        super().__init__(on_error=on_error, create_lexical_graph=create_lexical_graph)
        if not getattr(llm, "supports_structured_output", False):
            raise ValueError(f"{type(llm).__name__} does not support structured output")
        self.llm = llm
        self.targets_per_call = targets_per_call
        self.context_turns = context_turns
        self.target_roles = target_roles
        self.context_chars = context_chars
        self.target_chars = target_chars
        self.max_concurrency = max_concurrency
        self.records: list[CallRecord] = []

    def windows(self, chunks: list[TextChunk]) -> list[tuple[list[TextChunk], list[TextChunk]]]:
        """(context, window) pairs.

        ``window`` runs from the first to the last of ``targets_per_call`` consecutive target
        turns, in conversation order, so the assistant replies between them stay visible;
        ``context`` is the ``context_turns`` turns before it. Only target turns are marked ``>>>``.
        """
        positions = [i for i, c in enumerate(chunks) if (c.metadata or {}).get("role") in self.target_roles]
        out = []
        for g in range(0, len(positions), self.targets_per_call):
            group = positions[g : g + self.targets_per_call]
            first, last = group[0], group[-1]
            out.append((chunks[max(0, first - self.context_turns) : first], chunks[first : last + 1]))
        return out

    async def extract_window(self, context: list[TextChunk], window: list[TextChunk]) -> CallRecord:
        targets = [c for c in window if (c.metadata or {}).get("role") in self.target_roles]
        target_ids = {c.uid for c in targets}
        lines = render_window(context, [], context_chars=self.context_chars, target_chars=self.target_chars)
        body = []
        for c in window:
            if c.uid in target_ids:
                body.append(render_window([], [c], context_chars=self.context_chars, target_chars=self.target_chars))
            else:
                body.append(render_window([c], [], context_chars=self.context_chars, target_chars=self.target_chars))
        prompt = "\n".join(x for x in [lines, *body] if x)
        messages = [{"role": "system", "content": system_prompt()}, {"role": "user", "content": prompt}]
        record = CallRecord([c.uid for c in targets], prompt, None)
        try:
            response = await self.llm.ainvoke(messages, response_format=MemoryExtraction)
            record.result = MemoryExtraction.model_validate_json(response.content)
            if response.usage:
                record.usage = response.usage.model_dump()
        except Exception as e:  # noqa: BLE001 — on_error decides
            if self.on_error == OnError.RAISE:
                raise
            record.error = f"{type(e).__name__}: {e}"
            log.warning("extraction failed for %s: %s", record.targets, record.error)
        return record

    def to_graph(self, record: CallRecord, call_id: str, by_short: dict[str, TextChunk], rel_type: str) -> Neo4jGraph:
        """One call's result as graphrag nodes and relationships, linked to its evidence turns."""
        graph = Neo4jGraph()
        if record.result is None:
            return graph
        targets = [by_short[s] for s in (t.rsplit(":", 1)[-1] for t in record.targets) if s in by_short]
        meta = (targets[0].metadata or {}) if targets else {}
        scope = {"user_id": meta.get("user_id"), "source": meta.get("source")}
        scope = {k: v for k, v in scope.items() if v is not None}

        target_shorts = {_short_id(c) for c in targets}

        def evidence_chunks(ids: Iterable[str]) -> list[TextChunk]:
            # Only this window's target turns can evidence a memory: a cited context turn, an
            # assistant reply or another window's turn is dropped (review of notebook 21).
            found = [by_short[i] for i in ids if i in by_short and i in target_shorts]
            return found or targets

        entity_ids: dict[str, str] = {}
        for e in record.result.entities:
            key = norm(e.name)
            if not key or key in entity_ids or key in ("user", "the user"):
                continue
            node_id = f"{call_id}:e:{key}"
            entity_ids[key] = node_id
            graph.nodes.append(Neo4jNode(id=node_id, label=e.type, properties={
                "name": e.name, "description": e.description, **scope,
                "first_seen": _date(targets[0]) if targets else "",
            }))
            for c in targets:
                graph.relationships.append(Neo4jRelationship(start_node_id=node_id, end_node_id=c.uid, type=rel_type))

        for i, m in enumerate(record.result.memories):
            node_id = f"{call_id}:m{i}"
            ev = evidence_chunks(m.evidence)
            observed = max((_date(c) for c in ev), default="")
            graph.nodes.append(Neo4jNode(id=node_id, label=MEMORY_LABELS[m.kind], properties={
                "kind": m.kind, "statement": m.statement, "subject": m.subject, "aspect": m.aspect,
                "value": m.value, "polarity": m.polarity, "certainty": m.certainty,
                "valid_from": m.valid_from or observed, "valid_until": m.valid_until,
                "observed_at": observed, "evidence": [c.uid for c in ev], "current": True, **scope,
            }))
            for c in ev:
                graph.relationships.append(Neo4jRelationship(start_node_id=node_id, end_node_id=c.uid, type=rel_type))
            for name in m.about:
                target = entity_ids.get(norm(name))
                if target:
                    graph.relationships.append(Neo4jRelationship(start_node_id=node_id, end_node_id=target, type=store.ABOUT))

        for r in record.result.relations:
            s, t = entity_ids.get(norm(r.source)), entity_ids.get(norm(r.target))
            if s and t and s != t:
                graph.relationships.append(Neo4jRelationship(start_node_id=s, end_node_id=t, type=r.type))
        return graph

    async def run(  # type: ignore[override]
        self,
        chunks: TextChunks,
        document_info: Optional[DocumentInfo] = None,
        lexical_graph_config: Optional[LexicalGraphConfig] = None,
        **kwargs: Any,
    ) -> Neo4jGraph:
        config = lexical_graph_config or CONVERSATION_LEXICAL_GRAPH
        graph = Neo4jGraph()
        if self.create_lexical_graph:
            graph = (await LexicalGraphBuilder(config=config).run(text_chunks=chunks, document_info=document_info)).graph
        by_short = {_short_id(c): c for c in chunks.chunks}
        sem = asyncio.Semaphore(self.max_concurrency)

        async def one(ctx: list[TextChunk], window: list[TextChunk]) -> CallRecord:
            async with sem:
                return await self.extract_window(ctx, window)

        windows = self.windows(chunks.chunks)
        records = await asyncio.gather(*(one(c, w) for c, w in windows))
        self.records.extend(records)
        prefix = document_info.uid if document_info else "doc"
        for i, rec in enumerate(records):
            sub = self.to_graph(rec, f"{prefix}:c{i}", by_short, config.node_to_chunk_relationship_type)
            graph.nodes.extend(sub.nodes)
            graph.relationships.extend(sub.relationships)
        return graph


# =============================================================================================
# ToolCallExtractor: structure that is already structured
# =============================================================================================

#: Id-shaped argument values become Artifact nodes: BK-1000, ORD-6014, ITEM-9090, cust_005, UA100.
ID_VALUE = re.compile(r"^(?:[A-Z]{2,5}-?\d{2,6}|[a-z]+_\d{2,5}|[A-Z]{2}\d{2,4})$")


class ToolCallExtractor(EntityRelationExtractor):
    """Agent tool calls as graph structure, with no LLM.

    Every tool call becomes a ``(:ToolCall {name, arguments})`` node linked to the assistant turn
    that made it; every id-shaped argument or result value (``BK-1000``, ``ORD-6014``) becomes an
    ``Artifact`` that the call ``USED`` or ``RETURNED``. A trajectory's tool calls are the one part
    of an agent's history that never needed an LLM to read.
    """

    def __init__(self, episode_tools: dict[str, list[Any]], *, create_lexical_graph: bool = True) -> None:
        super().__init__(on_error=OnError.RAISE, create_lexical_graph=create_lexical_graph)
        self.episode_tools = episode_tools  # chunk uid → [ToolUse]

    @staticmethod
    def _ids(value: Any) -> set[str]:
        found: set[str] = set()
        if isinstance(value, dict):
            for v in value.values():
                found |= ToolCallExtractor._ids(v)
        elif isinstance(value, list):
            for v in value:
                found |= ToolCallExtractor._ids(v)
        elif isinstance(value, str) and ID_VALUE.match(value):
            found.add(value)
        return found

    async def run(  # type: ignore[override]
        self,
        chunks: TextChunks,
        document_info: Optional[DocumentInfo] = None,
        lexical_graph_config: Optional[LexicalGraphConfig] = None,
        **kwargs: Any,
    ) -> Neo4jGraph:
        config = lexical_graph_config or CONVERSATION_LEXICAL_GRAPH
        graph = Neo4jGraph()
        if self.create_lexical_graph:
            graph = (await LexicalGraphBuilder(config=config).run(text_chunks=chunks, document_info=document_info)).graph
        artifacts: dict[str, str] = {}
        for chunk in chunks.chunks:
            meta = chunk.metadata or {}
            scope = {"user_id": meta.get("user_id"), "source": meta.get("source")}
            for j, use in enumerate(self.episode_tools.get(chunk.uid, [])):
                call_id = f"{chunk.uid}:call{j}"
                graph.nodes.append(Neo4jNode(id=call_id, label="ToolCall", properties={
                    "name": use.name, "arguments": json.dumps(use.arguments, sort_keys=True),
                    "result": json.dumps(use.result, sort_keys=True)[:4000], "order": j, **scope,
                }))
                graph.relationships.append(Neo4jRelationship(start_node_id=chunk.uid, end_node_id=call_id, type="CALLED"))
                for direction, value in (("USED", use.arguments), ("RETURNED", use.result)):
                    for ident in sorted(self._ids(value)):
                        if ident not in artifacts:
                            artifacts[ident] = f"{document_info.uid if document_info else 'doc'}:a:{ident}"
                            graph.nodes.append(Neo4jNode(id=artifacts[ident], label="Artifact",
                                                         properties={"name": ident, **scope}))
                        graph.relationships.append(Neo4jRelationship(start_node_id=call_id, end_node_id=artifacts[ident], type=direction))
        return graph


# =============================================================================================
# Writer, embeddings
# =============================================================================================


class MemoryWriter(Neo4jWriter):
    """``Neo4jWriter`` that also labels memory nodes ``Memory`` (one vector index covers all kinds).

    The stock writer gives every non-lexical node its own label plus ``__Entity__``; that is right
    for entities and wrong for memories, which want one shared label for indexing and no
    ``__Entity__`` (entity resolution must never merge two memories by name).
    """

    MEMORY_LABEL_SET = set(MEMORY_LABELS.values())

    @staticmethod
    def _nodes_to_rows(nodes: list[Neo4jNode], lexical_graph_config: LexicalGraphConfig) -> list[dict[str, Any]]:
        rows = []
        for node in nodes:
            if node.label in MemoryWriter.MEMORY_LABEL_SET:
                labels = [node.label, store.MEMORY]
            elif node.label in lexical_graph_config.lexical_graph_node_labels or node.label == "ToolCall":
                labels = [node.label]
            else:
                labels = [node.label, "__Entity__"]
            row = node.model_dump()
            row["labels"] = labels
            rows.append(row)
        return rows


class AtomicMemoryWriter(MemoryWriter):
    """``MemoryWriter`` that writes a graph in one transaction and clears only its own temporary ids.

    graphrag's ``Neo4jWriter`` creates nodes tagged ``__tmp_internal_id`` in one transaction, matches
    relationship endpoints on that tag in another, and then clears the tag on *every* node in the
    database. Two writers on one database can therefore drop each other's relationships without an
    error: writer B's cleanup lands between writer A's node and relationship transactions, A's
    relationships match nothing, and A still reports ``SUCCESS`` (found in notebook 29, §3.5).

    Here all three steps share one transaction. Other transactions never see the tagged nodes, and
    the cleanup touches this graph's ids only. ``on_nodes_written(tx)`` runs inside the transaction
    between the node and relationship writes; it exists so a test can put another writer there.
    """

    def __init__(self, driver: Any, *args: Any, on_nodes_written: Callable[[Any], None] | None = None, **kwargs: Any) -> None:
        super().__init__(driver, *args, **kwargs)
        self.on_nodes_written = on_nodes_written

    @validate_call
    async def run(self, graph: Neo4jGraph, lexical_graph_config: LexicalGraphConfig = LexicalGraphConfig()) -> KGWriterModel:  # type: ignore[override]
        import neo4j
        from neo4j_graphrag.components.kg_writer import _graph_stats, batched
        from neo4j_graphrag.neo4j_queries import upsert_node_query, upsert_relationship_query

        node_query = upsert_node_query(support_variable_scope_clause=self.is_version_5_23_or_above,
                                       support_dynamic_labels=self.is_version_5_24_or_above)
        rel_query = upsert_relationship_query(support_variable_scope_clause=self.is_version_5_23_or_above)
        node_rows = self._nodes_to_rows(graph.nodes, lexical_graph_config)
        rel_rows = self._relationships_to_rows(graph.relationships)
        ids = [n.id for n in graph.nodes]

        def work(tx: Any) -> None:
            for batch in batched(node_rows, self.batch_size):
                tx.run(node_query, rows=batch).consume()
            if self.on_nodes_written is not None:
                self.on_nodes_written(tx)
            for batch in batched(rel_rows, self.batch_size):
                tx.run(rel_query, rows=batch).consume()
            tx.run("UNWIND $ids AS id MATCH (n:__KGBuilder__ {__tmp_internal_id: id}) SET n.__tmp_internal_id = NULL",
                   ids=ids).consume()

        try:
            self._db_setup()
            with self.driver.session(database=self.neo4j_database) as session:
                session.execute_write(work)
            return KGWriterModel(status="SUCCESS", metadata={"statistics": _graph_stats(graph), "files": []})
        except neo4j.exceptions.ClientError as e:
            return KGWriterModel(status="FAILURE", metadata={"error": str(e)})


class BatchOpenAIEmbeddings(OpenAIEmbeddings):
    """graphrag's ``OpenAIEmbeddings`` with batched requests.

    ``embed_query`` is unchanged (one text, one request). ``embed_many`` sends ``batch`` texts per
    request in a fixed order, so a re-run hits the ``kgx.glm`` cache batch for batch.
    """

    def embed_many(self, texts: list[str], batch: int = 128) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            part = [t if t.strip() else " " for t in texts[i : i + batch]]
            response = self.client.embeddings.create(input=part, model=self.model)
            out.extend(d.embedding for d in sorted(response.data, key=lambda d: d.index))
        return out


def batch_embedder(model: str | None = None) -> BatchOpenAIEmbeddings:
    from kgx import glm

    return glm.wrap(BatchOpenAIEmbeddings(model=model or glm.MODELS["embed"], api_key=glm._api_key()))


class GraphEmbedder(Component):
    """Embed what retrieval will search, inside the graph, before it is written.

    Messages: their text. Memories: their statement. Entities: name + description. The
    embedding goes into ``embedding_properties`` — the writer stores it with
    ``db.create.setNodeVectorProperty``, the same path graphrag's chunk embeddings take.
    """

    def __init__(self, embedder: BatchOpenAIEmbeddings, *, lexical_graph_config: LexicalGraphConfig = CONVERSATION_LEXICAL_GRAPH) -> None:
        self.embedder = embedder
        self.config = lexical_graph_config

    def _text(self, node: Neo4jNode) -> str | None:
        p = node.properties
        if node.label == self.config.chunk_node_label:
            return str(p.get(self.config.chunk_text_property, ""))[:8000]
        if node.label in MemoryWriter.MEMORY_LABEL_SET:
            return str(p.get("statement", ""))
        if node.label in ENTITY_TYPES or node.label == "Artifact":
            return f"{p.get('name', '')}: {p.get('description', '')}".strip(": ")
        return None

    @validate_call
    async def run(self, graph: Neo4jGraph) -> Neo4jGraph:
        todo = [(n, t) for n in graph.nodes if not n.embedding_properties and (t := self._text(n))]
        vectors = await asyncio.to_thread(self.embedder.embed_many, [t for _, t in todo])
        for (node, _), vec in zip(todo, vectors):
            node.embedding_properties = {"embedding": vec}
            node.properties["embedding_model_name"] = self.embedder.model
        return graph


# =============================================================================================
# One episode in, one partition updated
# =============================================================================================


class IngestStats(DataModel):
    episode: str
    nodes: int
    relationships: int
    memories: int
    entities: int
    skipped: bool = False


async def ingest(
    drv: Any,
    episode: Any,
    extractor: EntityRelationExtractor,
    embedder: BatchOpenAIEmbeddings | None,
    *,
    force: bool = False,
    session_properties: dict[str, str] | None = None,
) -> IngestStats:
    """Split → extract → embed → write → link users, for one episode. Idempotent.

    An episode whose ``Session`` node already exists is skipped unless ``force``; ``force``
    deletes the session's messages and everything extracted from them first. That deletion
    follows edges from the session's messages, so it is only safe while every extracted node
    belongs to one session: once entities are merged across sessions (notebook 22), a forced
    re-ingest would delete merged entities other sessions still use.

    ``session_properties`` (strings) are written on the ``Session`` node together with
    ``build_status="writing"``, which becomes ``"complete"`` only after the write and the user
    link succeed, so a caller can tell a half-written session from a finished one.
    """
    from kgx.memory.conversation import episode_chunks

    exists = store.query(drv, f"MATCH (s:{store.SESSION} {{id: $id}}) RETURN count(s) AS n", id=episode.id)[0]["n"]
    if exists and not force:
        return IngestStats(episode=episode.id, nodes=0, relationships=0, memories=0, entities=0, skipped=True)
    if exists:
        drv.execute_query(
            f"MATCH (s:{store.SESSION} {{id: $id}}) OPTIONAL MATCH (m:{store.MESSAGE})-[:{store.IN_SESSION}]->(s) "
            f"OPTIONAL MATCH (x)-[:{store.FROM_MESSAGE}|CALLED]-(m) WHERE NOT x:{store.MESSAGE} "
            "OPTIONAL MATCH (x:ToolCall)-[:USED|RETURNED]->(a:Artifact) "
            "DETACH DELETE a, x, m, s",
            id=episode.id,
        )
    chunks = episode_chunks(episode)
    info = episode.document_info()
    if session_properties is not None:
        info.metadata = {**(info.metadata or {}), **session_properties, "build_status": "writing"}
    graph = await extractor.run(chunks, document_info=info, lexical_graph_config=CONVERSATION_LEXICAL_GRAPH)
    if embedder is not None:
        graph = await GraphEmbedder(embedder).run(graph)
    # graphrag's Neo4jWriter clears temporary ids database-wide, so concurrent writers can lose
    # each other's relationships while reporting SUCCESS (notebook 29); write atomically instead.
    result = await AtomicMemoryWriter(drv).run(graph, lexical_graph_config=CONVERSATION_LEXICAL_GRAPH)
    if result.status != "SUCCESS":
        raise RuntimeError(f"write failed for {episode.id}: {result.metadata}")
    store.link_users(drv, episode.source)
    if session_properties is not None:
        drv.execute_query(f"MATCH (s:{store.SESSION} {{id: $id}}) SET s.build_status = 'complete'", id=episode.id)
    return IngestStats(
        episode=episode.id,
        nodes=len(graph.nodes),
        relationships=len(graph.relationships),
        memories=sum(n.label in MemoryWriter.MEMORY_LABEL_SET for n in graph.nodes),
        entities=sum(n.label in ENTITY_TYPES for n in graph.nodes),
    )
