# Frozen Contracts (`Bili-Study v2`)

> Evergreen contract reference. Any PR changing HTTP envelopes, SSE event frames, DDL tables, or Cypher projections must update this file in the same commit.

## 1. HTTP & Pagination Envelopes

- Standard JSON envelope: `{"code": 0, "message": "ok", "data": <payload>}` (error codes are numeric strings such as `"40330"`, `"40440"`, `"50301"` with `data: null`).
- Paginated list payload: `{"total": int, "page": int, "page_size": int, "items": [...]}`.
- Static pages read URL parameters via `EAPI.pageId(name)` / `URLSearchParams` (no regex `.match()` ID extraction).
- Admin pages enforce a three-part guard (token presence, role check, redirect on failure) and load data only after `bootAdmin()` succeeds.

## 2. Chat SSE Stream (`POST /api/chat/stream`)

- Request body includes `query`, optional `study_context_id` / `study_context` (`series_id`, `session_id`, `video_id`, `hint_level`, `tutor_mode`, `question_id`, `reveal_answer`), and optional top-level `tutor_mode` (`"standard"` | `"socratic"`), `question_id`, `reveal_answer`.
- Runtime switch `AI_ENGINE_V2_ENABLED` (default `"true"`) routes course-scoped SSE requests through `EduTutorEngine` (`app/ai_engine/graph.py`); setting `"false"` preserves the legacy chain as the T16 ablation baseline.
- Event sequence: `event: start | retrieval | token | done | error` (frozen 5-event envelope; `done` wraps `{code: 0, message: "ok", data}`).
- `token` frames accumulate `delta` through a 48-character lookahead guard (`EvidenceStreamFilter` + `SocraticStreamGuard`), keeping streamed text identical to final `done` text.
- `retrieval` & `done.data` expose verified `[E1..E6]` `citations` (`evidence_id`, `video_id`, `start_seconds`, `end_seconds`, `start_ms`, `end_ms`, `source_window_id`, `quote`), `route_tier` (`L0`/`L1`/`L2`), `cache_hit`, `hint_level` (`1`/`2`/`3` in Socratic mode, backed by Redis Hash `edu:socratic:{user_id}:{session_id}:{question_id}` with TTL `1800s`), `ungrounded_stripped`, and `metrics` (`latency_ms`, `llm_tokens`, `rerank_top1`, `socratic_redacted`, `retry_count`).
- Chat history endpoints return an array in `data`.

## 3. Core Database & Graph Boundaries

- **VideoArtifact Publication Authority**: Only `READY` publications in MySQL participate in student retrieval and exercise generation.
- **Vector Space Lock**: Milvus ingestion and retrieval must share the same 1024-dim `BGE-M3` encoder; silent fallback to synthetic vectors is forbidden.
- **Prerequisite DAG (`deploy/migrations/003_kg_prereq.sql`, T11–T12)**: Purely additive MySQL 8 (`utf8mb4_0900_ai_ci`) authoritative tables keeping legacy tables untouched; Neo4j stores a pure-Cypher projection (`(:KnowledgePoint {key: "{series_id}:{kp_code}", source: "kg_dag"})-[:PREREQUISITE {source: "kg_dag"}]->(:KnowledgePoint)`) queried with bounded `1..4` hops and zero APOC procedures:
  - `kg_knowledge_point` (`id`, `series_id` FK, `kp_code`, `name`, `aliases_json`, `primary_video_id` FK, `primary_start_ms`, `primary_end_ms`, `topo_level`, `created_at`, `updated_at`; unique `uk_kg_kp_series_code(series_id, kp_code)`)
  - `kg_prereq_edge` (`id`, `series_id` FK, `from_kp_code`, `to_kp_code`, `weight`, `llm_conf`, `temporal_bonus`, `teacher_verified`, `edge_status`, `created_at`, `updated_at`; unique `uk_kg_edge_series_pair(series_id, from_kp_code, to_kp_code)`)
  - **Teacher Calibration & Upstream Query APIs (T12)**:
    - `GET /api/admin/kg/series/{series_id}/graph` (`ADMIN`/`MANAGER`): returns `nodes`, `edges`, `stats`, `neo4j_status`, `neo4j_browser_url`.
    - `POST /api/admin/kg/series/{series_id}/project` (`ADMIN`/`MANAGER`): idempotent pure-Cypher `UNWIND + MERGE` projection preserving `teacher_verified=true` edges.
    - `POST /api/admin/kg/series/{series_id}/edges` / `PATCH /api/admin/kg/series/{series_id}/edges/{edge_id}` / `DELETE /api/admin/kg/series/{series_id}/edges/{edge_id}` (`ADMIN`/`MANAGER`): cycle-guarded teacher calibration; cycle conflicts fail closed with HTTP `409`, `"code": "40910"` (`KG_PREREQUISITE_CYCLE`), and `data: {"cycle_path": [...]}` even when `DEBUG=false`.
    - `GET /api/kg/series/{series_id}/concepts/{kp_code}/upstream?max_hops=4`: read-only `1..4` hop upstream prerequisite subgraph (`source: "neo4j" | "mysql_fallback"`).
- **Mastery & Spaced Repetition (`deploy/migrations/005_mastery_fsrs.sql`, T13)**: Isolated under `app/domains/review/mastery/` and `/api/review/mastery/*` so legacy `/api/courses/{id}/reviews` and legacy `user_kp_mastery` (`bigint unsigned`, `utf8mb4_unicode_ci`) remain untouched. Purely additive MySQL 8 (`utf8mb4_0900_ai_ci`, signed `bigint`) tables:
  - `user_kp_mastery_state` (`id`, `user_id` FK, `series_id` FK, `kp_code`, `p_mastery`, `p_init`, `p_transit`, `p_guess`, `p_slip`, `fsrs_card_json`, `last_review_at`, `due_at`, `watch_ratio`, `attempt_count`, `created_at`, `updated_at`; unique `uk_ukms_user_series_kp(user_id, series_id, kp_code)`).
  - `user_kp_mastery_event` (`id`, `user_id` FK, `series_id` FK, `kp_code`, `event_type`, `is_correct`, `hint_level`, `response_ms`, `bloom_level`, `watch_ratio`, `fsrs_rating`, `p_before`, `p_after`, `created_at`).
  - **Mastery & MP-MRP Remediation APIs (T13, `get_current_user`)**:
    - `GET /api/review/mastery/series/{series_id}`: returns `items` (heatmap with `p_mastery`, `p_effective`, `retrievability`, `status`, `due_at`, `is_due`), `due_reviews`, and `stats`. Unreviewed cold-start cards (`last_review is None`) use `R = 1.0`; post-review cards apply `P_eff = 0.20 + max(0, P(L) - 0.20) * R(dt, S)` (note: after `Rating.Again`/`Hard`/`Good`, 30-day decay drops `P_eff < 0.75` even at `P(L)=0.99`; high-stability `Easy` or multi-review cards mark `is_due=True` into `due_reviews` while preserving FSRS calibrated `R`).
    - `POST /api/review/mastery/events`: records `quiz_attempt` / `variant_attempt` / `remed_watch`, applies per-step `bloom_level` priors, discounts Socratic prompted correctness (`p_G' = min(0.80, P(G) + 0.22 * hint_level)`), treats `revealed=true` as incorrect for both BKT and FSRS, updates FSRS card (`Again`/`Hard`/`Good`/`Easy`), and logs events for offline EM (`bkt_tracker.fit_params`, `>= 50` binary samples, clamped `P(G) in [0.05, 0.35]`, `P(S) in [0.02, 0.25]`; `pyBKT` tried lazily with exact NumPy Baum-Welch fallback when incompatible with `scikit-learn 1.9`).
    - `POST /api/review/mastery/remediation`: accepts `series_id` + `kp_code` (or optional `(video_id, timestamp_ms)` bridge when `kp_code` is omitted; returns `404` when target KP cannot be found), queries `neo4j_repo.query_upstream_subgraph` (auto MySQL fallback), prunes mastered ancestors (`P_eff >= 0.75` recorded in `skipped_mastered_kps`), enforces `total_duration_sec <= 600.0` (millisecond-exact `round(ms/1000, 3)`) via weighted Dijkstra (`duration_sec / (0.3 + deficit)`) with connected-suffix fallback, and merges consecutive topologically-ordered same-video clips within `<= 15s`.
- **Bloom Exercise Companion Tables (`deploy/migrations/001_bloom_meta.sql`, `002_bloom_review_status.sql`, `004_diagnosis_variant.sql`, T08–T10)**: Purely additive MySQL 8 (`utf8mb4_0900_ai_ci`) tables keeping legacy `question` untouched:
  - `question_bloom_meta` (`question_id` PK/FK, `video_id` FK, `artifact_sha256`, `bloom_level`, `source_window_id`, `node_id`, `start_ms`, `end_ms`, `evidence_quote`, `distractor_misconceptions_json`, `critic_scores_json`, `blind_solver_passed`, `generator_model`, `review_status`, `reviewer_user_id`, `reviewed_at`)
  - `quiz_attempt_diagnosis` (`id`, `user_id` FK, `question_id` FK, `video_id` FK, `selected_option`, `is_correct`, `misconception_type`, `misconception_label`, `remediation_hint`, `jump_start_ms`, `jump_end_ms`)
  - `variant_question_pool` (`id`, `base_question_id` FK, `video_id` FK, `target_misconception_type`, `bloom_level`, `source_window_id`, `start_ms`, `end_ms`, `stem`, `options_json`, `answer_option`, `analysis_text`, `status`)
  - `variant_question_attempt` (`id`, `user_id` FK, `variant_id` FK, `diagnosis_id` FK nullable, `selected_option`, `is_correct`, `created_at`)
  - `exercise_generation_audit` (`id`, `video_id` FK, `artifact_sha256`, `run_id`, `pipeline_variant`, `bloom_level`, `source_window_id`, `decision`, `reject_stage`, `reject_reason`, `attempt_no`, `critic_scores_json`, `candidate_payload_json`, `generator_model`)
- **EduHarness Audit Table (`ai_engine_audit_log`, T06)**: Incremental MySQL table created idempotently by `app/ai_engine/audit_writer.py:ensure_audit_schema()`; stores async batched `AuditRecord` rows (`audit_id`, `user_id`, `role_bucket`, `series_id`, `session_id`, `video_id`, `artifact_sha256`, `tutor_mode`, `route_tier`, `cache_layer`, `retrieved_count`, `citation_count`, `llm_tokens`, `latency_ms`, `degraded_reason`, `error_code`, `created_at`) without modifying legacy 40 tables.
- **Health Readiness (`GET /health/ready`)**: Verifies the 5 active VM stores (MySQL, Milvus, MinIO, Neo4j, Redis).

## 4. V2 Dual-Verify Exercise API (T09)

- All endpoints sit under `/api/admin/video-knowledge` with `require_role([ADMIN, MANAGER])` (unauthenticated -> `401`, student -> `403`):
  - `POST /api/admin/video-knowledge/videos/{video_id}/exercises/v2/generate`: Synchronously validates `READY` publication and plans `BloomSlot` targets, returning `202` (`{run_id, video_id, artifact_sha256, seed, status: "running", planned_slots}`). Background execution converges to `completed` (single atomic MySQL transaction) or `failed` (full rollback, zero partial rows).
  - `GET /api/admin/video-knowledge/videos/{video_id}/exercises/v2/runs/{run_id}`: Returns run status (`running` / `completed` / `failed`), quality `funnel`, per-slot `attempts` trajectory, and persisted `questions` (`404` for unknown/malformed `run_id`).
  - `PATCH /api/admin/video-knowledge/exercises/{question_id}/review`: Transitions `question_bloom_meta.review_status` (`auto_verified -> teacher_approved | teacher_rejected`) and `quiz_question_publication.review_status` (`DRAFT -> PUBLISHED | REJECTED`). Same-target retry is idempotent (`200`), cross-terminal conflict returns `409`, and non-V2 questions return `404`.
- Bounded slot verification (`verify_question_slot()`): max `4` attempts per slot (`1` initial + `2` local repairs + `1` alternate `SourceWindow` retry); two-stage Blind Solver (`ModelTier.FAST`, permuted option inverse mapping with `confidence >= 0.75` + context-free shortcut leak check for `apply`/`analyze`) and three-dimensional Critic (`ModelTier.STRONG`) with server-computed `hard_passed()` (`faithfulness >= 4`, `uniqueness >= 4`, `bloom_alignment >= 4`, `predicted_bloom == target_bloom`).

## 5. Learner O(1) Diagnosis & Variant Pool API (T10)

- All learner endpoints live under `/api/interactive/quiz` with `get_current_user` authorization and course-enrollment scoping, strictly gating V2 questions by `quiz_question_publication.review_status = 'PUBLISHED'` AND `question_bloom_meta.review_status = 'teacher_approved'`:
  - `GET /api/interactive/quiz/bloom/questions`: Paginated Bloom-tiered (`remember` / `understand` / `apply` / `analyze`) V2 questions with video anchor metadata (`video_id`, `session_id`, `series_id`, `start_seconds`), omitting answers, analyses, and distractor misconceptions.
  - `POST /api/interactive/quiz/bloom/attempts`: Grades a V2 attempt in O(1) (`< 30ms`, 0 LLM) via `distractor_misconceptions_json[selected_option]`, persists `quiz_attempt_diagnosis`, updates `quiz_wrong_book` when incorrect, and returns `video_jump` + `remediation_path` (populated via exact Python-parameterized `quiz_question_kp.knowledge_code == kg_knowledge_point.kp_code` match on incorrect attempts in T13, or `null` on match miss/degradation/correct answer).
  - `POST /api/interactive/quiz/diagnosis/{diagnosis_id}/variant`: Checks `variant_question_pool` excluding variants already attempted by the current user (`variant_question_attempt`), returning pooled hits in `< 30ms` (`from_pool: true`). On miss, generates an isomorphic draft (`ModelTier.STRONG`), enforces `compute_stem_jaccard(base_stem, variant_stem) < 0.45` and 1-round permuted `BlindSolver` verification (`ModelTier.FAST`) before pooling (`from_pool: false`). On timeout, duplicate stem, or solver rejection, degrades gracefully with HTTP `200` (`fallback: true`, `fallback_reason`) and an unseen `PUBLISHED` backup question on the same `kp_code` or `video_id`.
  - `POST /api/interactive/quiz/variants/{variant_id}/attempts`: Grades a learner's variant attempt and records `variant_question_attempt` for per-student deduplication.
- Student `practice.html` jump-back links target `learning.html?series_id={series_id}&session_id={session_id}&t={start_seconds}` aligned with `video-learning.js`.

## 6. Branch & Write-Lock Contract

- All feature branches fork from latest `origin/dev` as `feat/t<NN>-<slug>` with branch stack depth `<= 2`.
- Every GitHub Issue declares `Allowed write paths`. Before PR merge, `scripts/check_branch_scope.py` verifies `git diff --name-only origin/dev...HEAD` stays strictly inside those declared paths.
