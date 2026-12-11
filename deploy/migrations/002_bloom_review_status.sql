-- T09: Add teacher review state columns on question_bloom_meta and pipeline_variant on exercise_generation_audit.
-- Compatible with MySQL 8 (utf8mb4_0900_ai_ci) and idempotent across re-runs.
-- Note: SET / PREPARE / EXECUTE statements must run on the same database connection.

SET @ddl := IF(
  (SELECT COUNT(*) FROM information_schema.COLUMNS
   WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'question_bloom_meta' AND COLUMN_NAME = 'review_status') = 0,
  'ALTER TABLE `question_bloom_meta` ADD COLUMN `review_status` enum(''auto_verified'',''teacher_approved'',''teacher_rejected'') NOT NULL DEFAULT ''auto_verified'' COMMENT ''Teacher review status (T09)'' AFTER `generator_model`',
  'DO 0'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := IF(
  (SELECT COUNT(*) FROM information_schema.COLUMNS
   WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'question_bloom_meta' AND COLUMN_NAME = 'reviewer_user_id') = 0,
  'ALTER TABLE `question_bloom_meta` ADD COLUMN `reviewer_user_id` bigint DEFAULT NULL COMMENT ''Teacher reviewer user_id'' AFTER `review_status`',
  'DO 0'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := IF(
  (SELECT COUNT(*) FROM information_schema.COLUMNS
   WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'question_bloom_meta' AND COLUMN_NAME = 'reviewed_at') = 0,
  'ALTER TABLE `question_bloom_meta` ADD COLUMN `reviewed_at` datetime(6) DEFAULT NULL COMMENT ''Teacher review timestamp'' AFTER `reviewer_user_id`',
  'DO 0'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := IF(
  (SELECT COUNT(*) FROM information_schema.STATISTICS
   WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'question_bloom_meta' AND INDEX_NAME = 'idx_qbm_review_status') = 0,
  'ALTER TABLE `question_bloom_meta` ADD KEY `idx_qbm_review_status` (`review_status`)',
  'DO 0'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := IF(
  (SELECT COUNT(*) FROM information_schema.COLUMNS
   WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'exercise_generation_audit' AND COLUMN_NAME = 'pipeline_variant') = 0,
  'ALTER TABLE `exercise_generation_audit` ADD COLUMN `pipeline_variant` varchar(32) NOT NULL DEFAULT ''v2_dual_verify'' COMMENT ''Pipeline variant identifier'' AFTER `run_id`',
  'DO 0'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;

SET @ddl := IF(
  (SELECT COUNT(*) FROM information_schema.STATISTICS
   WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = 'exercise_generation_audit' AND INDEX_NAME = 'idx_ega_variant_stage') = 0,
  'ALTER TABLE `exercise_generation_audit` ADD KEY `idx_ega_variant_stage` (`pipeline_variant`, `reject_stage`)',
  'DO 0'
);
PREPARE stmt FROM @ddl;
EXECUTE stmt;
DEALLOCATE PREPARE stmt;
