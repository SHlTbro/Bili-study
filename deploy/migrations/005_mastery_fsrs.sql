-- T13: BKT mastery state & FSRS spaced-repetition companion tables.
-- Purely additive tables keeping legacy `user_kp_mastery` (bigint unsigned, utf8mb4_unicode_ci) untouched.
-- Compatible with MySQL 8 (`bili_study_v2`, utf8mb4_0900_ai_ci) and idempotent across re-runs.

CREATE TABLE IF NOT EXISTS `user_kp_mastery_state` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `user_id` bigint NOT NULL COMMENT 'FK -> sys_user.id',
  `series_id` bigint NOT NULL COMMENT 'FK -> series.id',
  `kp_code` varchar(64) NOT NULL COMMENT 'Normalized course-scoped KnowledgePoint code (e.g. KP-001)',
  `p_mastery` decimal(7,6) NOT NULL COMMENT 'Current BKT latent mastery probability P(L)',
  `p_init` decimal(7,6) NOT NULL COMMENT 'BKT prior P(L0)',
  `p_transit` decimal(7,6) NOT NULL COMMENT 'BKT transition probability P(T)',
  `p_guess` decimal(7,6) NOT NULL COMMENT 'BKT guess probability P(G)',
  `p_slip` decimal(7,6) NOT NULL COMMENT 'BKT slip probability P(S)',
  `fsrs_card_json` json NOT NULL COMMENT 'Serialized fsrs.Card JSON state',
  `last_review_at` datetime(6) DEFAULT NULL COMMENT 'UTC timestamp of latest FSRS review',
  `due_at` datetime(6) DEFAULT NULL COMMENT 'UTC timestamp when next FSRS review is due',
  `watch_ratio` decimal(5,4) NOT NULL DEFAULT '0.0000' COMMENT 'Max observed micro-lesson watch ratio in [0, 1]',
  `attempt_count` int NOT NULL DEFAULT '0' COMMENT 'Total mastery update events applied',
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  `updated_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_ukms_user_series_kp` (`user_id`, `series_id`, `kp_code`),
  KEY `idx_ukms_user_due` (`user_id`, `series_id`, `due_at`),
  CONSTRAINT `fk_ukms_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_ukms_series` FOREIGN KEY (`series_id`) REFERENCES `series` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='BKT与FSRS知识点认知掌握状态表';

CREATE TABLE IF NOT EXISTS `user_kp_mastery_event` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `user_id` bigint NOT NULL COMMENT 'FK -> sys_user.id',
  `series_id` bigint NOT NULL COMMENT 'FK -> series.id',
  `kp_code` varchar(64) NOT NULL COMMENT 'Normalized course-scoped KnowledgePoint code',
  `event_type` enum('quiz_attempt','variant_attempt','remed_watch') NOT NULL COMMENT 'Source of mastery evidence',
  `is_correct` tinyint(1) DEFAULT NULL COMMENT '1=correct, 0=incorrect, NULL=watch-only event',
  `hint_level` tinyint unsigned NOT NULL DEFAULT '0' COMMENT 'Socratic hint level used (0=independent)',
  `response_ms` int unsigned DEFAULT NULL COMMENT 'Response duration in milliseconds',
  `bloom_level` varchar(16) DEFAULT NULL COMMENT 'Bloom tier if triggered by an exercise',
  `watch_ratio` decimal(5,4) DEFAULT NULL COMMENT 'Micro-lesson watch ratio observed in [0, 1]',
  `fsrs_rating` tinyint unsigned DEFAULT NULL COMMENT 'fsrs.Rating integer value (1=Again..4=Easy)',
  `p_before` decimal(7,6) NOT NULL COMMENT 'P(L) before applying event',
  `p_after` decimal(7,6) NOT NULL COMMENT 'P(L) after applying event',
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  KEY `idx_ukme_series_kp_created` (`series_id`, `kp_code`, `created_at`),
  KEY `idx_ukme_user_series` (`user_id`, `series_id`, `created_at`),
  CONSTRAINT `fk_ukme_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_ukme_series` FOREIGN KEY (`series_id`) REFERENCES `series` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='BKT掌握度更新事件流水表';
