"""Agent memory on neo4j-graphrag: the library behind notebooks 18–30.

==================  =========================================================================
module              what it holds
==================  =========================================================================
``store``           the 2026.x Neo4j (bolt 7691): partitions by ``source``, indexes, users
``conversation``    BEAM / DolphinBench / STATE-Bench as episodes and graphrag ``TextChunks``
``schema``          the memory ontology: entity types, memory kinds, ``GraphSchema``, Pydantic
``extract``         graphrag components: ``MemoryExtractor``, ``ToolCallExtractor``,
                    ``MemoryWriter``, ``GraphEmbedder``, and ``ingest`` for one episode
==================  =========================================================================

Later modules (retrievers, context assembly, the agent, evaluation) are added by the notebooks
that introduce them.
"""

from kgx.memory import conversation, schema, store  # noqa: F401
