-- T10: Learner-side variant question attempt log for per-student deduplication and grading.
-- Purely additive companion table, keeping existing variant_question_pool and quiz_attempt_diagnosis untouched.
-- Compatible with MySQL 8 (bili_study_v2, utf8mb4_0900_ai_ci) and idempotent across re-runs.

CREATE TABLE IF NOT EXISTS `variant_question_attempt` (
  `id` bigint NOT NULL AUTO_INCREMENT,
  `user_id` bigint NOT NULL COMMENT 'FK -> sys_user.id',
  `variant_id` bigint NOT NULL COMMENT 'FK -> variant_question_pool.id',
  `diagnosis_id` bigint DEFAULT NULL COMMENT 'FK -> quiz_attempt_diagnosis.id',
  `selected_option` char(1) NOT NULL COMMENT 'A/B/C/D option selected by learner',
  `is_correct` tinyint(1) NOT NULL COMMENT '1=correct, 0=incorrect',
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  KEY `idx_vqa_user_variant` (`user_id`, `variant_id`),
  KEY `idx_vqa_user_created` (`user_id`, `created_at`),
  CONSTRAINT `fk_vqa_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_vqa_variant` FOREIGN KEY (`variant_id`) REFERENCES `variant_question_pool` (`id`) ON DELETE CASCADE,
  CONSTRAINT `fk_vqa_diagnosis` FOREIGN KEY (`diagnosis_id`) REFERENCES `quiz_attempt_diagnosis` (`id`) ON DELETE SET NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='学生变式巩固题作答去重与判分表';
