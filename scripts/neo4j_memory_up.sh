#!/usr/bin/env bash
# Bring up the Neo4j that notebooks 18-30 (the neo4j-graphrag agent-memory series) expect.
#
#   bolt://localhost:7691   browser http://localhost:7477   neo4j / memory-kg
#
# Neo4j 2026.x is required: graphrag's vector retrievers switch to the Cypher 25 SEARCH clause
# (with in-index filtering) from 2026.01. The container carries three plugins:
#   apoc               graphrag's writer and resolvers call apoc.*
#   graph-data-science notebooks 22, 26, 27 (graphdatascience client >= 2.0)
#   genai              the in-database ai.text.* functions (notebooks 19, 29)
#
# Notebooks 01-17 keep using scripts/neo4j_up.sh (5.26 on 7690); the two never share a database.
set -euo pipefail

NAME=extraction-sandbox-memory
BOLT=7691
HTTP=7477
PASS=memory-kg
VERSION="${NEO4J_MEMORY_VERSION:-2026.10.2}"

reachable() { nc -z -G 2 localhost "$BOLT" >/dev/null 2>&1; }

if reachable; then
  echo "neo4j already reachable on bolt://localhost:$BOLT"
  exit 0
fi

if ! docker info >/dev/null 2>&1; then
  echo "docker is unavailable; start Docker Desktop and re-run" >&2
  exit 1
fi

if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
  docker start "$NAME" >/dev/null
else
  docker run -d --name "$NAME" -p "127.0.0.1:$BOLT:7687" -p "127.0.0.1:$HTTP:7474" \
    -e NEO4J_AUTH="neo4j/$PASS" \
    -e NEO4J_PLUGINS='["apoc", "graph-data-science", "genai"]' \
    -e NEO4J_dbms_security_procedures_unrestricted='apoc.*,gds.*,genai.*,ai.*' \
    -e NEO4J_dbms_security_procedures_allowlist='apoc.*,gds.*,genai.*,ai.*' \
    -e NEO4J_server_memory_heap_initial__size=2G \
    -e NEO4J_server_memory_heap_max__size=4G \
    -e NEO4J_server_memory_pagecache_size=2G \
    -v "$NAME-data:/data" \
    "neo4j:$VERSION-community" >/dev/null
fi

printf "waiting for bolt on %s" "$BOLT"
for _ in $(seq 90); do reachable && { echo " — up"; exit 0; }; printf .; sleep 2; done
echo; echo "timed out waiting for bolt://localhost:$BOLT (docker logs $NAME)" >&2; exit 1
