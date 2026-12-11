-- T08: Bloom 4-tier exercise metadata, O(1) misconception diagnosis, variant pool, and generation audit tables.
-- Purely additive companion tables, existing `question` table is intentionally untouched.
-- Compatible with MySQL 8 (`bili_study_v2`, utf8mb4_0900_ai_ci) and idempotent across re-runs.

CREATE TABLE IF NOT EXISTS `question_bloom_meta` (
  `question_id` bigint NOT NULL COMMENT 'FK -> question.id',
  `video_id` bigint NOT NULL COMMENT 'FK -> session_video.id',
  `artifact_sha256` char(64) NOT NULL COMMENT 'VideoArtifact SHA-256 fingerprint',
  `bloom_level` enum('remember','understand','apply','analyze') NOT NULL COMMENT 'Bloom cognitive taxonomy tier',
  `source_window_id` int NOT NULL COMMENT 'Server-indexed SourceWindow integer ID',
  `node_id` varchar(128) NOT NULL COMMENT 'Anchored MindMap chapter node ID',
  `start_ms` int NOT NULL COMMENT 'Server-populated window start timestamp (ms)',
  `end_ms` int NOT NULL COMMENT 'Server-populated window end timestamp (ms)',
  `evidence_quote` text NOT NULL COMMENT 'Server-populated verbatim transcript quote',
  `distractor_misconceptions_json` json NOT NULL COMMENT 'Option label -> misconception_type/label/remediation_hint map',
  `critic_scores_json` json DEFAULT NULL COMMENT 'Three-dimensional Critic evaluation scores (T09)',
  `blind_solver_passed` tinyint(1) NOT NULL DEFAULT '0' COMMENT 'Two-stage Blind Solver gate status (T09)',
  `generator_model` varchar(128) DEFAULT NULL COMMENT 'Model identifier used for draft generation',
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  `updated_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`question_id`),
  KEY `idx_qbm_video_bloom` (`video_id`, `bloom_level`),
  KEY `idx_qbm_artifact_window` (`artifact_sha256`, `source_window_id`),
  CONSTRAINT `fk_qbm_question` FOREIGN KEY (`question_id`) REFERENCES `question` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_qbm_video` FOREIGN KEY (`video_id`) REFERENCES `session_video` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='题目布鲁姆层级与证据锚定伴生表';

CREATE TABLE IF NOT EXISTS `quiz_attempt_diagnosis` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `user_id` bigint NOT NULL COMMENT 'FK -> sys_user.id',
  `question_id` bigint NOT NULL COMMENT 'FK -> question.id',
  `video_id` bigint NOT NULL COMMENT 'FK -> session_video.id',
  `selected_option` char(1) NOT NULL COMMENT 'A/B/C/D option selected by learner',
  `is_correct` tinyint(1) NOT NULL COMMENT '1=correct, 0=incorrect',
  `misconception_type` enum('concept_confusion','condition_omission','causal_reversal','overgeneralization','procedural_slip') DEFAULT NULL COMMENT 'O(1) attributed misconception type when incorrect',
  `misconception_label` varchar(128) DEFAULT NULL COMMENT 'Short diagnostic label for distractor',
  `remediation_hint` varchar(512) DEFAULT NULL COMMENT 'Targeted remediation hint for distractor',
  `jump_start_ms` int DEFAULT NULL COMMENT 'Evidence anchor jump start (ms)',
  `jump_end_ms` int DEFAULT NULL COMMENT 'Evidence anchor jump end (ms)',
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  KEY `idx_qad_user_created` (`user_id`, `created_at`),
  KEY `idx_qad_question_misc` (`question_id`, `misconception_type`),
  KEY `idx_qad_video_user` (`video_id`, `user_id`),
  CONSTRAINT `fk_qad_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_qad_question` FOREIGN KEY (`question_id`) REFERENCES `question` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_qad_video` FOREIGN KEY (`video_id`) REFERENCES `session_video` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='作答误解O(1)诊断记录表';

CREATE TABLE IF NOT EXISTS `variant_question_pool` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `base_question_id` bigint NOT NULL COMMENT 'FK -> question.id (original question)',
  `video_id` bigint NOT NULL COMMENT 'FK -> session_video.id',
  `target_misconception_type` enum('concept_confusion','condition_omission','causal_reversal','overgeneralization','procedural_slip') NOT NULL COMMENT 'Target misconception addressed by this variant',
  `bloom_level` enum('remember','understand','apply','analyze') NOT NULL COMMENT 'Bloom cognitive taxonomy tier',
  `source_window_id` int NOT NULL COMMENT 'Server-indexed SourceWindow integer ID',
  `start_ms` int NOT NULL COMMENT 'Server-populated window start timestamp (ms)',
  `end_ms` int NOT NULL COMMENT 'Server-populated window end timestamp (ms)',
  `stem` text NOT NULL,
  `options_json` json NOT NULL,
  `answer_option` char(1) NOT NULL,
  `analysis_text` text NOT NULL,
  `status` enum('active','retired') NOT NULL DEFAULT 'active',
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  `updated_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  KEY `idx_vqp_base_misc` (`base_question_id`, `target_misconception_type`, `status`),
  KEY `idx_vqp_video_bloom` (`video_id`, `bloom_level`),
  CONSTRAINT `fk_vqp_base_question` FOREIGN KEY (`base_question_id`) REFERENCES `question` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_vqp_video` FOREIGN KEY (`video_id`) REFERENCES `session_video` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='针对性变式题池表';

CREATE TABLE IF NOT EXISTS `exercise_generation_audit` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `video_id` bigint NOT NULL COMMENT 'FK -> session_video.id',
  `artifact_sha256` char(64) NOT NULL COMMENT 'VideoArtifact SHA-256 fingerprint',
  `run_id` varchar(64) NOT NULL COMMENT 'Generation pipeline run identifier',
  `bloom_level` enum('remember','understand','apply','analyze') NOT NULL,
  `source_window_id` int DEFAULT NULL,
  `decision` enum('accepted','rejected','repaired') NOT NULL COMMENT 'Verification gate outcome',
  `reject_stage` varchar(64) DEFAULT NULL COMMENT 'schema_guard / grounding / blind_solver / critic',
  `reject_reason` varchar(512) DEFAULT NULL,
  `attempt_no` tinyint NOT NULL DEFAULT '1',
  `critic_scores_json` json DEFAULT NULL,
  `candidate_payload_json` json NOT NULL COMMENT 'Raw or grounded candidate JSON for thesis ablation',
  `generator_model` varchar(128) DEFAULT NULL,
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  KEY `idx_ega_video_run` (`video_id`, `run_id`),
  KEY `idx_ega_decision_stage` (`decision`, `reject_stage`),
  KEY `idx_ega_artifact_bloom` (`artifact_sha256`, `bloom_level`),
  CONSTRAINT `fk_ega_video` FOREIGN KEY (`video_id`) REFERENCES `session_video` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='自动命题校验与消融实验审计表';
