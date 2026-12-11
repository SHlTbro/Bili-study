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
- **Prerequisite DAG (`deploy/migrations/003_kg_prereq.sql`, T11–T12)**: Purely additive MySQL 8 (`utf8mb4_0900_ai_ci`) authoritative tables keeping legacy tables untouched; Neo4j stores a pure-Cypher projection (`(:KnowledgePoint)-[:PREREQ]->(:KnowledgePoint)`) queried with bounded `1..4` hops and zero APOC procedures:
  - `kg_knowledge_point` (`id`, `series_id` FK, `kp_code`, `name`, `aliases_json`, `primary_video_id` FK, `primary_start_ms`, `primary_end_ms`, `topo_level`, `created_at`, `updated_at`; unique `uk_kg_kp_series_code(series_id, kp_code)`)
  - `kg_prereq_edge` (`id`, `series_id` FK, `from_kp_code`, `to_kp_code`, `weight`, `llm_conf`, `temporal_bonus`, `teacher_verified`, `edge_status`, `created_at`, `updated_at`; unique `uk_kg_edge_series_pair(series_id, from_kp_code, to_kp_code)`)
- **Mastery & Spaced Repetition (T13)**: Isolated under `/api/review/mastery/*` so legacy `/api/courses/{id}/reviews` remains untouched.
- **Bloom Exercise Companion Tables (`deploy/migrations/001_bloom_meta.sql`, T08–T10)**: Purely additive MySQL 8 (`utf8mb4_0900_ai_ci`) tables keeping legacy `question` untouched:
  - `question_bloom_meta` (`question_id` PK/FK, `video_id` FK, `artifact_sha256`, `bloom_level`, `source_window_id`, `node_id`, `start_ms`, `end_ms`, `evidence_quote`, `distractor_misconceptions_json`, `critic_scores_json`, `blind_solver_passed`, `generator_model`)
  - `quiz_attempt_diagnosis` (`id`, `user_id` FK, `question_id` FK, `video_id` FK, `selected_option`, `is_correct`, `misconception_type`, `misconception_label`, `remediation_hint`, `jump_start_ms`, `jump_end_ms`)
  - `variant_question_pool` (`id`, `base_question_id` FK, `video_id` FK, `target_misconception_type`, `bloom_level`, `source_window_id`, `start_ms`, `end_ms`, `stem`, `options_json`, `answer_option`, `analysis_text`, `status`)
  - `exercise_generation_audit` (`id`, `video_id` FK, `artifact_sha256`, `run_id`, `bloom_level`, `source_window_id`, `decision`, `reject_stage`, `reject_reason`, `attempt_no`, `critic_scores_json`, `candidate_payload_json`, `generator_model`)
- **EduHarness Audit Table (`ai_engine_audit_log`, T06)**: Incremental MySQL table created idempotently by `app/ai_engine/audit_writer.py:ensure_audit_schema()`; stores async batched `AuditRecord` rows (`audit_id`, `user_id`, `role_bucket`, `series_id`, `session_id`, `video_id`, `artifact_sha256`, `tutor_mode`, `route_tier`, `cache_layer`, `retrieved_count`, `citation_count`, `llm_tokens`, `latency_ms`, `degraded_reason`, `error_code`, `created_at`) without modifying legacy 40 tables.
- **Health Readiness (`GET /health/ready`)**: Verifies the 5 active VM stores (MySQL, Milvus, MinIO, Neo4j, Redis).

## 4. Branch & Write-Lock Contract

- All feature branches fork from latest `origin/dev` as `feat/t<NN>-<slug>` with branch stack depth `<= 2`.
- Every GitHub Issue declares `Allowed write paths`. Before PR merge, `scripts/check_branch_scope.py` verifies `git diff --name-only origin/dev...HEAD` stays strictly inside those declared paths.
