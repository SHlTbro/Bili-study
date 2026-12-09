# 0006. MySQL Authority for Prerequisite Edges with Pure-Cypher Neo4j Projection

We store `PrerequisiteEdge` records transactionally in MySQL (`kg_prereq_edge`) as the single source of truth, enforce acyclicity in Python (`NetworkX` deterministic minimum-cost cycle breaking respecting `teacher_verified` locks), and project the clean DAG into VM Neo4j 2026 using pure Cypher (`1..4` hop queries, zero APOC plugins). If Neo4j is temporarily unreachable, read queries degrade cleanly to building the DAG in memory from MySQL.

## Considered Options
- Depend on Neo4j APOC plugins for graph traversal and cycle detection: rejected because the VM Neo4j 2026.01.3 container ships without APOC and runs with a 512m heap cap.
- Store prerequisites exclusively in Neo4j: rejected because multi-table transactions with teacher calibration and course publication need ACID guarantees in MySQL.

## Consequences
- Re-extracting course concepts never overwrites `teacher_verified=true` edges.
- Teacher attempts to introduce a prerequisite cycle fail closed with HTTP `409` and the exact `cycle_path`.
