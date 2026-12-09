# Frozen Contracts (`Bili-Study v2`)

> Evergreen contract reference. Any PR changing HTTP envelopes, SSE event frames, DDL tables, or Cypher projections must update this file in the same commit.

## 1. HTTP & Pagination Envelopes

- Standard JSON envelope: `{"code": 0, "message": "ok", "data": <payload>}` (error codes are numeric strings such as `"40330"`, `"40440"`, `"50301"` with `data: null`).
- Paginated list payload: `{"total": int, "page": int, "page_size": int, "items": [...]}`.
- Static pages read URL parameters via `EAPI.pageId(name)` / `URLSearchParams` (no regex `.match()` ID extraction).
- Admin pages enforce a three-part guard (token presence, role check, redirect on failure) and load data only after `bootAdmin()` succeeds.

## 2. Chat SSE Stream (`POST /api/chat/stream`)

- Request body includes `query` and optional `study_context` (`series_id`, `session_id`, `video_id`, `hint_level`).
- Event sequence: `event: start | retrieval | token | done | error`.
- `token` frames accumulate `delta`; `retrieval` frames expose verified citations bound to `SourceWindow` timestamps (`video_id`, `start_ms`, `end_ms`); `done` carries latency, path (`L0`/`L1`/`L2`), and token usage.
- Chat history endpoints return an array in `data`.

## 3. Core Database & Graph Boundaries

- **VideoArtifact Publication Authority**: Only `READY` publications in MySQL participate in student retrieval and exercise generation.
- **Vector Space Lock**: Milvus ingestion and retrieval must share the same 1024-dim `BGE-M3` encoder; silent fallback to synthetic vectors is forbidden.
- **Prerequisite DAG (`kg_prereq_edge`, T11–T12)**: MySQL holds authoritative edges including `teacher_verified` locks; Neo4j stores a pure-Cypher projection (`(:KnowledgePoint)-[:PREREQ]->(:KnowledgePoint)`) queried with bounded `1..4` hops and zero APOC procedures.
- **Mastery & Spaced Repetition (T13)**: Isolated under `/api/review/mastery/*` so legacy `/api/courses/{id}/reviews` remains untouched.
- **Health Readiness (`GET /health/ready`)**: Verifies the 5 active VM stores (MySQL, Milvus, MinIO, Neo4j, Redis).

## 4. Branch & Write-Lock Contract

- All feature branches fork from latest `origin/dev` as `feat/t<NN>-<slug>` with branch stack depth `<= 2`.
- Every GitHub Issue declares `Allowed write paths`. Before PR merge, `scripts/check_branch_scope.py` verifies `git diff --name-only origin/dev...HEAD` stays strictly inside those declared paths.
