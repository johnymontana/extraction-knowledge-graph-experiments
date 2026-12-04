# The neo4j-graphrag agent-memory series (notebooks 18–30)

The plan the series was built to, with the decisions taken before implementation. The notebooks
themselves are the source of truth for what was measured.

## Goal

Learn every surface of `neo4j-graphrag` (1.24.0) and the GDS Python client (2.4), through one
use case: **agent memory** — entities, preferences, decisions, facts, goals, commitments and
instructions extracted from user and agent messages and tool calls; resolved across sessions;
kept current as they change; and assembled into context by built-in and custom retrievers. Plus
where the package is going in 2.0.

## Decisions

| | |
|---|---|
| LLM | graphrag's own `OpenAILLM` / `OpenAIEmbeddings`, with `kgx.glm` underneath: a content-addressed cache and a ledger with a hard cap (`KGX_OPENAI_BUDGET_USD`, $100) |
| Models | extraction `gpt-5.5-2026-04-23` (reasoning low) · judges `gpt-5.5-2026-04-23` · extraction-vs-gold matching `gpt-5.4-2026-03-05` (so the extractor does not grade itself) · cheap judgments `gpt-5.4-nano-2026-03-17` · agent `gpt-5.6-luna` · STATE-Bench simulator/judge `gpt-5.4-2026-03-05` (protocol-fixed) · embeddings `text-embedding-3-small` |
| Neo4j | `scripts/neo4j_memory_up.sh`: 2026.10.2 Community + APOC + GDS + GenAI on bolt 7691 / http 7477. Notebooks 01–17 keep the 5.26 container on 7690 |
| Benchmarks | BEAM (`Mohammadta/BEAM`, CC-BY-SA, loaded at runtime), DolphinBench (`mem0ai/dolphinbench`, Apache-2.0), Microsoft STATE-Bench (MIT, pinned commit). Nothing vendored |
| Style | teach each feature with a minimal example, then measure the memory use case on benchmark data and write up what the numbers showed |
| Process | per notebook: implement → execute headless → independent reviewer → fix → commit |

## The graph model

```
EPISODIC   (:Session)<-[:IN_SESSION]-(:Message {id, role, ts, text, embedding})-[:NEXT_MESSAGE]->(:Message)
           (:Message)-[:CALLED]->(:ToolCall {name, arguments, result})-[:USED|RETURNED]->(:Artifact)
ENTITY     (:__Entity__:Person|Organization|Place|Product|Project|Event|Artifact|Topic)-[:FROM_MESSAGE]->(:Message)
MEMORY     (:User)-[:HAS_MEMORY]->(:Memory:Preference|Decision|Fact|Goal|Commitment|Instruction
               {statement, aspect, value, polarity, certainty, valid_from, valid_until, observed_at,
                superseded_at, superseded_by, current})
           (:Memory)-[:ABOUT]->(entity)   (:Memory)-[:FROM_MESSAGE]->(:Message)
           (:Memory)-[:SUPERSEDES|CONTRADICTS|REINFORCES|REFINES {method, reason, at}]->(:Memory)   (notebook 23)
ANALYTIC   GDS (notebook 26, kgx.memory.analytics.ensure_analytics):
           (:Memory|__Entity__ {pagerank, importance, community, fastrp})   (:Memory {recency, retention})
           (:__Entity__)-[:IN_TOPIC]->(:TopicSummary {label, summary, community})
           (:Memory)-[:RELATED {score: (1+cos)/2}]->(:Memory)   vector index memory_fastrp (128-d)
           (:AnalyticsRun {source, version, memories, s_<step>}) per partition
```

Every node carries `source` (the partition: `beam:15`, `dolphin:alex`, `state:travel`) and
`user_id`.

## Notebooks

| # | topic |
|---|---|
| 18 | Atlas: every surface of neo4j-graphrag 1.24 |
| 19 | Conversations as a lexical graph |
| 20 | A schema for memory |
| 21 | Extracting memories: entities, preferences, decisions, facts |
| 22 | Resolving entities across sessions |
| 23 | Time: supersession, contradiction, bi-temporal memory |
| 24 | The write pipeline: the 1.x orchestrator in depth |
| 25 | Retrievers I: the built-ins on a memory graph |
| 26 | GDS for agent memory |
| 27 | Retrievers II: custom retrievers and context assembly |
| 28 | The memory agent, end to end, and evaluation |
| 29 | v2: what's coming and how to prepare |
| 30 | TypeSafe judgments for memory |

## Research notes the plan rests on

* graphrag 1.19 moved the KG-builder components out of `experimental`; 1.21 added the dataflow
  `neo4j_graphrag.pipeline` DSL; the component-graph `Pipeline` is "scheduled for removal in 2.0".
* Tracking issue neo4j/neo4j-graphrag-python#555 lists the 2.0 breaking changes; branch `v2`
  (commit `106a984`) has merged a single message-list `BaseLLM` (#658), a per-chunk lexical
  graph (#645) and Vertex batch APIs (#664).
* `AnthropicLLM` implements structured output but not `invoke_with_tools`; OpenAI implements both.
* GDS client 2.0 (Sept 2026) dropped the `gds.v2` prefix; endpoints are `gds.page_rank`,
  `gds.fast_rp`, `gds.prize_steiner_tree`, …
* On Neo4j Community the default (aligned) store format cannot store the native `VECTOR` type;
  embeddings stay float lists, which is what graphrag writes anyway. `SEARCH` with an in-index
  `WHERE` works on Community.

## Status

Notebooks 18–29 are built, independently reviewed, fixed and committed; each re-executes with
`KGX_OPENAI_OFFLINE=1` at zero cost. The first full build spent about $73 of the $100 cap
(`output/openai_ledger.jsonl`). Two departures from the plan, both measured rather than assumed:

* **Benchmark scope.** The OpenAI key lacks the `api.files.write` scope the Batch API needs, so the
  full DolphinBench persona (projected ~$65 synchronous) was not built; DolphinBench runs on Alex's
  first 300 messages (52 tests), and STATE-Bench on the travel domain at 2 runs instead of 5.
* **Notebook 30** (TypeSafe judgments) is built — `kgx.memory.judgments`, tests, the notebook with every
  section — but not executed: the TypeSafe account returned HTTP 402 (no API credits). It runs as soon
  as credits are added.
