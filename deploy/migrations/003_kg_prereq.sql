-- T11: KnowledgePoint & PrerequisiteEdge authoritative MySQL tables.
-- Purely additive companion tables (legacy tables remain untouched).
-- Compatible with MySQL 8 (`bili_study_v2`, utf8mb4_0900_ai_ci) and idempotent across re-runs.

CREATE TABLE IF NOT EXISTS `kg_knowledge_point` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `series_id` bigint NOT NULL COMMENT 'FK -> series.id',
  `kp_code` varchar(64) NOT NULL COMMENT 'Normalized course-scoped KnowledgePoint code (e.g. KP-001)',
  `name` varchar(128) NOT NULL COMMENT 'Canonical KnowledgePoint display name',
  `aliases_json` json NOT NULL COMMENT 'Deduplicated alias list merged across course parts',
  `primary_video_id` bigint NOT NULL COMMENT 'FK -> session_video.id for earliest full explanation clip',
  `primary_start_ms` int NOT NULL COMMENT 'Primary micro-lesson clip start timestamp (ms)',
  `primary_end_ms` int NOT NULL COMMENT 'Primary micro-lesson clip end timestamp (ms)',
  `topo_level` int NOT NULL DEFAULT '0' COMMENT 'Deterministic topological layer in the clean prerequisite DAG',
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  `updated_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_kg_kp_series_code` (`series_id`, `kp_code`),
  KEY `idx_kg_kp_series_topo` (`series_id`, `topo_level`),
  KEY `idx_kg_kp_primary_video` (`primary_video_id`),
  CONSTRAINT `fk_kg_kp_series` FOREIGN KEY (`series_id`) REFERENCES `series` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_kg_kp_primary_video` FOREIGN KEY (`primary_video_id`) REFERENCES `session_video` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='跨P归一化知识点事实表';

CREATE TABLE IF NOT EXISTS `kg_prereq_edge` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `series_id` bigint NOT NULL COMMENT 'FK -> series.id',
  `from_kp_code` varchar(64) NOT NULL COMMENT 'Prerequisite source kp_code',
  `to_kp_code` varchar(64) NOT NULL COMMENT 'Dependent target kp_code',
  `weight` decimal(6,4) NOT NULL COMMENT 'Combined temporal-prior + LLM prerequisite weight',
  `llm_conf` decimal(6,4) NOT NULL COMMENT 'Raw LLM confidence in [0, 1]',
  `temporal_bonus` decimal(6,4) NOT NULL DEFAULT '0.0000' COMMENT 'Teaching temporal-order bonus term',
  `teacher_verified` tinyint(1) NOT NULL DEFAULT '0' COMMENT '1=locked by teacher, never overwritten or auto-pruned',
  `edge_status` enum('active','pruned_cycle','redundant_transitive','teacher_rejected') NOT NULL DEFAULT 'active' COMMENT 'Edge lifecycle status after deterministic DAG cleaning',
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  `updated_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_kg_edge_series_pair` (`series_id`, `from_kp_code`, `to_kp_code`),
  KEY `idx_kg_edge_series_status` (`series_id`, `edge_status`),
  KEY `idx_kg_edge_from` (`series_id`, `from_kp_code`),
  KEY `idx_kg_edge_to` (`series_id`, `to_kp_code`),
  CONSTRAINT `fk_kg_edge_series` FOREIGN KEY (`series_id`) REFERENCES `series` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='先修依赖DAG权威事实表';
