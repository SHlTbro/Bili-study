-- Bili-Study v2 clean core schema (<= 40 active tables, utf8mb4, InnoDB).
-- Zero legacy commerce/order/coupon/refund/community/MCP/ticket tables.

SET NAMES utf8mb4;
SET FOREIGN_KEY_CHECKS = 0;

CREATE TABLE IF NOT EXISTS `org_institution` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `institution_code` varchar(64) NOT NULL,
  `institution_name` varchar(128) NOT NULL,
  `institution_type` varchar(32) NOT NULL COMMENT '枚举：training_center,school,education_brand,enterprise_academy',
  `province` varchar(64) DEFAULT NULL,
  `city` varchar(64) DEFAULT NULL,
  `district` varchar(64) DEFAULT NULL,
  `address` varchar(255) DEFAULT NULL,
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_org_institution_code` (`institution_code`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='机构主表';

CREATE TABLE IF NOT EXISTS `sys_user` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `account` varchar(64) NOT NULL,
  `username` varchar(64) NOT NULL,
  `nickname` varchar(64) NOT NULL,
  `real_name` varchar(64) DEFAULT NULL,
  `mobile` varchar(32) DEFAULT NULL,
  `email` varchar(128) DEFAULT NULL,
  `gender` varchar(16) DEFAULT NULL,
  `avatar_url` varchar(255) DEFAULT NULL,
  `birthday` date DEFAULT NULL,
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `status` tinyint(4) NOT NULL DEFAULT '1',
  `last_login_at` datetime DEFAULT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_sys_user_account` (`account`),
  UNIQUE KEY `uk_sys_user_mobile` (`mobile`),
  UNIQUE KEY `uk_sys_user_email` (`email`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='平台账号主表';

CREATE TABLE IF NOT EXISTS `sys_user_auth` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `user_id` bigint(20) NOT NULL COMMENT '对应 sys_user.id',
  `password_hash` varchar(255) NOT NULL COMMENT 'bcrypt 哈希值（不要存明文）',
  `role_code` varchar(32) NOT NULL DEFAULT 'student' COMMENT '角色：student/teacher/manager/admin',
  `last_password_change_at` datetime DEFAULT NULL COMMENT '最近一次修改密码时间',
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_sys_user_auth_user` (`user_id`),
  KEY `idx_sys_user_auth_role` (`role_code`),
  CONSTRAINT `fk_sys_user_auth_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='用户认证&角色扩展表';

CREATE TABLE IF NOT EXISTS `user_profile` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `user_id` bigint(20) NOT NULL COMMENT '关联 sys_user.id（一对一）',
  `nickname` varchar(64) DEFAULT NULL COMMENT '用户自定义昵称（可覆盖 sys_user.username）',
  `avatar_url` varchar(255) DEFAULT NULL COMMENT '头像 URL',
  `gender` varchar(16) DEFAULT NULL COMMENT '枚举：male/female/other/secret',
  `birthday` date DEFAULT NULL COMMENT '生日（计算推荐年龄范围用）',
  `grade_code` varchar(32) DEFAULT NULL COMMENT '学业层级代码，参考 dim_grade：小学/初中/高中/本科/硕士/社会',
  `school_name` varchar(128) DEFAULT NULL COMMENT '学校或单位',
  `region_code` varchar(32) DEFAULT NULL COMMENT '地区/省份代码',
  `weekly_available_hours` int(11) NOT NULL DEFAULT '5' COMMENT '每周可学习小时数（推荐时用来控制进度）',
  `study_style` varchar(32) DEFAULT NULL COMMENT '视觉型(visual)/听觉型(auditory)/动手型(kinesthetic)/混合型(mixed)',
  `target_qualification` varchar(128) DEFAULT NULL COMMENT '目标证书/考试：CET-4/雅思7分/考研/Python二级',
  `learning_goals` json DEFAULT NULL COMMENT '学习目标列表：["英语CET-4 500分","Python 二级证书"]',
  `subject_preferences` json DEFAULT NULL COMMENT '学科偏好：[{"subject_code":"english","preference_score":5},{"subject_code":"programming","preference_score":4}]',
  `level_assessments` json DEFAULT NULL COMMENT '水平自评：[{"subject_code":"english","level_code":"L2","assessed_at":"2026-08-01 12:00:00"}]',
  `interest_tags` json DEFAULT NULL COMMENT '兴趣标签：["背单词","英语口语","机器学习"]',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_user_profile_user_id` (`user_id`),
  CONSTRAINT `fk_user_profile_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='用户画像（个性化学习路径 P4 推荐的核心输入）';

CREATE TABLE IF NOT EXISTS `student_profile` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `user_id` bigint(20) NOT NULL,
  `learner_identity_id` bigint(20) NOT NULL,
  `learning_goal_id` bigint(20) NOT NULL,
  `education_level_id` bigint(20) DEFAULT NULL,
  `grade_id` bigint(20) DEFAULT NULL,
  `school_name` varchar(128) DEFAULT NULL,
  `entrance_year` int(11) DEFAULT NULL,
  `industry_name` varchar(128) DEFAULT NULL,
  `job_role_name` varchar(128) DEFAULT NULL,
  `career_stage` varchar(64) DEFAULT NULL,
  `years_of_experience` int(11) DEFAULT NULL,
  `profile_note` text,
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_student_profile_user` (`user_id`),
  KEY `fk_student_profile_identity` (`learner_identity_id`),
  KEY `fk_student_profile_goal` (`learning_goal_id`),
  KEY `fk_student_profile_education` (`education_level_id`),
  KEY `fk_student_profile_grade` (`grade_id`),
  CONSTRAINT `fk_student_profile_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='学员档案表';

CREATE TABLE IF NOT EXISTS `student_cohort_rel` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `institution_id` bigint(20) NOT NULL,
  `user_id` bigint(20) NOT NULL,
  `student_id` bigint(20) NOT NULL,
  `cohort_id` bigint(20) NOT NULL,
  `order_item_id` bigint(20) NOT NULL,
  `enroll_status` varchar(32) NOT NULL COMMENT '枚举：active,completed,cancelled,refunded',
  `enroll_at` datetime NOT NULL,
  `completed_at` datetime DEFAULT NULL,
  `cancelled_at` datetime DEFAULT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_student_cohort_rel_order_item` (`order_item_id`),
  UNIQUE KEY `uk_student_cohort_rel_student_cohort` (`student_id`,`cohort_id`),
  KEY `fk_student_cohort_rel_institution` (`institution_id`),
  KEY `fk_student_cohort_rel_cohort` (`cohort_id`),
  KEY `idx_student_cohort_user_enroll` (`user_id`,`enroll_status`),
  CONSTRAINT `fk_student_cohort_rel_cohort` FOREIGN KEY (`cohort_id`) REFERENCES `series_cohort` (`id`),
  CONSTRAINT `fk_student_cohort_rel_institution` FOREIGN KEY (`institution_id`) REFERENCES `org_institution` (`id`),
  CONSTRAINT `fk_student_cohort_rel_student` FOREIGN KEY (`student_id`) REFERENCES `student_profile` (`id`),
  CONSTRAINT `fk_student_cohort_rel_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='学员班次关系表';

CREATE TABLE IF NOT EXISTS `dim_course_category` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `parent_id` bigint(20) DEFAULT NULL,
  `category_code` varchar(64) NOT NULL,
  `category_name` varchar(128) NOT NULL,
  `category_level` tinyint(4) NOT NULL,
  `sort_no` int(11) NOT NULL DEFAULT '0',
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_dim_course_category_code` (`category_code`),
  KEY `fk_dim_course_category_parent` (`parent_id`),
  CONSTRAINT `fk_dim_course_category_parent` FOREIGN KEY (`parent_id`) REFERENCES `dim_course_category` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='课程分类维表';

CREATE TABLE IF NOT EXISTS `series` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `institution_id` bigint(20) NOT NULL,
  `delivery_mode` varchar(32) NOT NULL COMMENT '枚举：online_live,online_recorded,offline_face_to_face',
  `series_code` varchar(64) NOT NULL,
  `series_name` varchar(128) NOT NULL,
  `description` text,
  `cover_url` varchar(255) DEFAULT NULL,
  `target_learner_identity_codes` json DEFAULT NULL,
  `target_learning_goal_codes` json DEFAULT NULL,
  `target_grade_codes` json DEFAULT NULL,
  `sale_status` varchar(32) NOT NULL COMMENT '枚举：draft,on_sale,off_sale',
  `created_by` bigint(20) NOT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_series_code` (`institution_id`,`series_code`),
  KEY `fk_series_created_by` (`created_by`),
  KEY `idx_series_inst_sale` (`institution_id`,`sale_status`),
  CONSTRAINT `fk_series_created_by` FOREIGN KEY (`created_by`) REFERENCES `sys_user` (`id`),
  CONSTRAINT `fk_series_institution` FOREIGN KEY (`institution_id`) REFERENCES `org_institution` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='课程系列主表';

CREATE TABLE IF NOT EXISTS `series_category_rel` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `series_id` bigint(20) NOT NULL,
  `category_id` bigint(20) NOT NULL,
  `sort_no` int(11) NOT NULL DEFAULT '0',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_series_category_rel` (`series_id`,`category_id`),
  KEY `fk_series_category_rel_category` (`category_id`),
  CONSTRAINT `fk_series_category_rel_category` FOREIGN KEY (`category_id`) REFERENCES `dim_course_category` (`id`),
  CONSTRAINT `fk_series_category_rel_series` FOREIGN KEY (`series_id`) REFERENCES `series` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='课程系列分类关系表';

CREATE TABLE IF NOT EXISTS `series_cohort` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `institution_id` bigint(20) NOT NULL,
  `series_id` bigint(20) NOT NULL,
  `campus_id` bigint(20) DEFAULT NULL,
  `head_teacher_id` bigint(20) NOT NULL,
  `cohort_code` varchar(64) NOT NULL,
  `cohort_name` varchar(128) NOT NULL,
  `sale_price` decimal(12,2) NOT NULL COMMENT '班次售价',
  `max_student_count` int(11) NOT NULL,
  `current_student_count` int(11) NOT NULL DEFAULT '0',
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `start_date` date NOT NULL,
  `end_date` date DEFAULT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_series_cohort_code` (`institution_id`,`cohort_code`),
  KEY `fk_series_cohort_campus` (`campus_id`),
  KEY `fk_series_cohort_teacher` (`head_teacher_id`),
  KEY `idx_series_cohort_series` (`series_id`),
  CONSTRAINT `fk_series_cohort_institution` FOREIGN KEY (`institution_id`) REFERENCES `org_institution` (`id`),
  CONSTRAINT `fk_series_cohort_series` FOREIGN KEY (`series_id`) REFERENCES `series` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='班次主表';

CREATE TABLE IF NOT EXISTS `series_cohort_course` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `cohort_id` bigint(20) NOT NULL,
  `module_code` varchar(64) NOT NULL,
  `module_name` varchar(128) NOT NULL,
  `description` text,
  `lesson_count` int(11) NOT NULL,
  `total_hours` decimal(8,2) NOT NULL,
  `stage_no` int(11) NOT NULL,
  `start_date` date NOT NULL,
  `end_date` date NOT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_series_cohort_course_stage` (`cohort_id`,`stage_no`),
  UNIQUE KEY `uk_series_cohort_course_module` (`cohort_id`,`module_code`),
  CONSTRAINT `fk_series_cohort_course_cohort` FOREIGN KEY (`cohort_id`) REFERENCES `series_cohort` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='班次课程模块表';

CREATE TABLE IF NOT EXISTS `series_cohort_session` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `series_cohort_course_id` bigint(20) NOT NULL,
  `room_id` bigint(20) DEFAULT NULL,
  `session_no` int(11) NOT NULL,
  `session_title` varchar(128) NOT NULL,
  `teaching_status` varchar(32) NOT NULL COMMENT '枚举：scheduled,in_progress,completed,cancelled',
  `checkin_required` tinyint(4) NOT NULL DEFAULT '0' COMMENT '枚举：0,1',
  `teaching_date` date NOT NULL,
  `start_time` time DEFAULT NULL,
  `end_time` time DEFAULT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_series_cohort_session_no` (`series_cohort_course_id`,`session_no`),
  KEY `fk_series_cohort_session_room` (`room_id`),
  CONSTRAINT `fk_series_cohort_session_course` FOREIGN KEY (`series_cohort_course_id`) REFERENCES `series_cohort_course` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='课次主表';

CREATE TABLE IF NOT EXISTS `session_asset` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `session_id` bigint(20) NOT NULL,
  `asset_code` varchar(64) NOT NULL,
  `asset_name` varchar(128) NOT NULL,
  `file_type` varchar(32) NOT NULL,
  `material_category` varchar(32) NOT NULL COMMENT '枚举：video,handout,exercise,reference,image',
  `sort_no` int(11) NOT NULL DEFAULT '0',
  `access_scope` varchar(32) NOT NULL COMMENT '枚举：public,trial,enrolled_only,internal_only',
  `file_url` varchar(255) NOT NULL,
  `file_size` bigint(20) DEFAULT NULL,
  `uploader_user_id` bigint(20) NOT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_session_asset_code` (`session_id`,`asset_code`),
  KEY `fk_session_asset_uploader` (`uploader_user_id`),
  CONSTRAINT `fk_session_asset_session` FOREIGN KEY (`session_id`) REFERENCES `series_cohort_session` (`id`),
  CONSTRAINT `fk_session_asset_uploader` FOREIGN KEY (`uploader_user_id`) REFERENCES `sys_user` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='课次资源表';

CREATE TABLE IF NOT EXISTS `session_video` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `asset_id` bigint(20) NOT NULL,
  `video_code` varchar(64) NOT NULL,
  `video_title` varchar(128) NOT NULL,
  `cover_url` varchar(255) DEFAULT NULL,
  `duration_seconds` int(11) NOT NULL,
  `resolution_label` varchar(32) DEFAULT NULL,
  `bitrate_kbps` int(11) NOT NULL,
  `transcode_status` varchar(32) NOT NULL COMMENT '枚举：pending,in_progress,completed,failed',
  `review_status` varchar(32) NOT NULL COMMENT '枚举：pending,approved,rejected',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_session_video_code` (`asset_id`,`video_code`),
  CONSTRAINT `fk_session_video_asset` FOREIGN KEY (`asset_id`) REFERENCES `session_asset` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='课次视频表';

CREATE TABLE IF NOT EXISTS `session_video_chapter` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `video_id` bigint(20) NOT NULL,
  `chapter_no` int(11) NOT NULL,
  `chapter_title` varchar(128) NOT NULL,
  `start_second` int(11) NOT NULL,
  `end_second` int(11) NOT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_session_video_chapter_no` (`video_id`,`chapter_no`),
  CONSTRAINT `fk_session_video_chapter_video` FOREIGN KEY (`video_id`) REFERENCES `session_video` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='课次视频章节表';

CREATE TABLE IF NOT EXISTS `session_video_play` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `institution_id` bigint(20) NOT NULL,
  `video_id` bigint(20) NOT NULL,
  `user_id` bigint(20) NOT NULL,
  `student_id` bigint(20) NOT NULL,
  `play_session_no` varchar(64) NOT NULL,
  `device_type` varchar(32) NOT NULL COMMENT '枚举：mobile,tablet,desktop',
  `client_type` varchar(32) NOT NULL COMMENT '枚举：app,h5,pc_web,mini_program',
  `device_os` varchar(32) NOT NULL COMMENT '枚举：ios,android,windows,macos,linux,harmonyos,unknown',
  `last_position_seconds` int(11) NOT NULL DEFAULT '0',
  `progress_percent` decimal(5,2) NOT NULL DEFAULT '0.00',
  `completed_flag` tinyint(4) NOT NULL DEFAULT '0' COMMENT '枚举：0,1',
  `exit_reason` varchar(32) DEFAULT NULL,
  `watched_seconds` int(11) NOT NULL DEFAULT '0',
  `started_at` datetime NOT NULL,
  `ended_at` datetime DEFAULT NULL,
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_session_video_play_no` (`institution_id`,`play_session_no`),
  KEY `fk_session_video_play_video` (`video_id`),
  KEY `fk_session_video_play_user` (`user_id`),
  KEY `fk_session_video_play_student` (`student_id`),
  CONSTRAINT `fk_session_video_play_institution` FOREIGN KEY (`institution_id`) REFERENCES `org_institution` (`id`),
  CONSTRAINT `fk_session_video_play_student` FOREIGN KEY (`student_id`) REFERENCES `student_profile` (`id`),
  CONSTRAINT `fk_session_video_play_user` FOREIGN KEY (`user_id`) REFERENCES `sys_user` (`id`),
  CONSTRAINT `fk_session_video_play_video` FOREIGN KEY (`video_id`) REFERENCES `session_video` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='视频播放会话表';

CREATE TABLE IF NOT EXISTS `session_video_play_event` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `play_session_id` bigint(20) NOT NULL,
  `event_type` varchar(32) NOT NULL COMMENT '枚举：play,pause,resume,seek,complete,exit',
  `position_seconds` int(11) NOT NULL,
  `playback_rate` decimal(4,2) NOT NULL,
  `network_type` varchar(32) NOT NULL COMMENT '枚举：wifi,mobile_5g,mobile_4g,mobile_3g,ethernet,offline,unknown',
  `event_payload` json DEFAULT NULL,
  `event_time` datetime NOT NULL,
  `created_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  KEY `fk_session_video_play_event_play_session_id` (`play_session_id`),
  CONSTRAINT `fk_session_video_play_event_play_session_id` FOREIGN KEY (`play_session_id`) REFERENCES `session_video_play` (`id`),
  CONSTRAINT `fk_session_video_play_event_session` FOREIGN KEY (`play_session_id`) REFERENCES `session_video_play` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='视频播放事件表';

CREATE TABLE IF NOT EXISTS `video_learning_publication` (
  `id` bigint(20) unsigned NOT NULL AUTO_INCREMENT,
  `video_id` bigint(20) NOT NULL,
  `artifact_id` char(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `artifact_sha256` char(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `object_sha256` char(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `bucket` varchar(128) COLLATE utf8mb4_unicode_ci NOT NULL,
  `object_key` varchar(512) COLLATE utf8mb4_unicode_ci NOT NULL,
  `size_bytes` bigint(20) NOT NULL,
  `published_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  `rag_status` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL DEFAULT 'ready',
  `previous_publication_id` bigint(20) unsigned DEFAULT NULL,
  `activated_at` datetime(6) DEFAULT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_video_artifact` (`video_id`,`artifact_sha256`),
  KEY `idx_video_publication` (`video_id`,`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `video_learning_exercise` (
  `id` bigint(20) unsigned NOT NULL AUTO_INCREMENT,
  `video_id` bigint(20) NOT NULL,
  `session_id` bigint(20) NOT NULL,
  `generation` char(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `artifact_sha256` char(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `bank_id` bigint(20) NOT NULL,
  `question_count` int(11) NOT NULL,
  `package_sha256` char(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `package_json` longtext COLLATE utf8mb4_unicode_ci NOT NULL,
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_video_exercise_version` (`video_id`,`artifact_sha256`),
  UNIQUE KEY `uq_video_exercise_bank` (`bank_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `video_knowledge_task` (
  `id` char(32) COLLATE utf8mb4_unicode_ci NOT NULL,
  `session_id` bigint(20) NOT NULL,
  `bvid` varchar(32) COLLATE utf8mb4_unicode_ci NOT NULL,
  `page` int(11) NOT NULL,
  `transcript_mode` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL,
  `created_by` bigint(20) NOT NULL,
  `status` varchar(32) COLLATE utf8mb4_unicode_ci NOT NULL DEFAULT 'queued',
  `stage` varchar(32) COLLATE utf8mb4_unicode_ci NOT NULL DEFAULT 'acquiring',
  `attempt` int(11) NOT NULL DEFAULT '0',
  `data_json` longtext COLLATE utf8mb4_unicode_ci NOT NULL,
  `error_code` varchar(80) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `error_message` varchar(512) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `reviewed_by` bigint(20) DEFAULT NULL,
  `reviewed_at` datetime(6) DEFAULT NULL,
  `lease_token` char(32) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `lease_expires_at` datetime(6) DEFAULT NULL,
  `created_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
  `updated_at` datetime(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
  PRIMARY KEY (`id`),
  KEY `idx_video_task_queue` (`status`,`created_at`),
  KEY `idx_video_task_session` (`session_id`,`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `dim_question_type` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `type_code` varchar(64) NOT NULL,
  `type_name` varchar(64) NOT NULL,
  `objective_flag` tinyint(4) NOT NULL DEFAULT '1' COMMENT '枚举：0,1',
  `auto_marking_flag` tinyint(4) NOT NULL DEFAULT '1' COMMENT '枚举：0,1',
  `sort_no` int(11) NOT NULL DEFAULT '0',
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_dim_question_type_code` (`type_code`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='题型维表';

CREATE TABLE IF NOT EXISTS `question_bank` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `institution_id` bigint(20) NOT NULL,
  `category_id` bigint(20) NOT NULL,
  `bank_code` varchar(64) NOT NULL,
  `bank_name` varchar(128) NOT NULL,
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_question_bank_code` (`institution_id`,`bank_code`),
  KEY `fk_question_bank_category` (`category_id`),
  CONSTRAINT `fk_question_bank_category` FOREIGN KEY (`category_id`) REFERENCES `dim_course_category` (`id`),
  CONSTRAINT `fk_question_bank_institution` FOREIGN KEY (`institution_id`) REFERENCES `org_institution` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='题库主表';

CREATE TABLE IF NOT EXISTS `question` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `bank_id` bigint(20) NOT NULL,
  `question_code` varchar(64) NOT NULL,
  `question_type_id` bigint(20) NOT NULL,
  `stem` text NOT NULL,
  `options_json` json DEFAULT NULL,
  `answer_text` text NOT NULL,
  `analysis_text` text,
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL,
  `updated_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_question_code` (`bank_id`,`question_code`),
  KEY `fk_question_type` (`question_type_id`),
  CONSTRAINT `fk_question_bank` FOREIGN KEY (`bank_id`) REFERENCES `question_bank` (`id`),
  CONSTRAINT `fk_question_type` FOREIGN KEY (`question_type_id`) REFERENCES `dim_question_type` (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='题目主表';

CREATE TABLE IF NOT EXISTS `quiz_question_publication` (
  `question_id` bigint(20) NOT NULL,
  `course_id` bigint(20) DEFAULT NULL,
  `question_version` varchar(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `subject_code` varchar(32) COLLATE utf8mb4_unicode_ci NOT NULL,
  `difficulty` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL,
  `source` varchar(128) COLLATE utf8mb4_unicode_ci NOT NULL,
  `review_status` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL DEFAULT 'DRAFT',
  `published_at` datetime DEFAULT NULL,
  `reviewer_user_id` bigint(20) DEFAULT NULL,
  `content_authorization_ref` varchar(255) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`question_id`),
  KEY `idx_quiz_publication_course` (`course_id`,`review_status`,`subject_code`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `quiz_question_kp` (
  `question_id` bigint(20) NOT NULL,
  `knowledge_code` varchar(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`question_id`,`knowledge_code`),
  KEY `idx_quiz_kp_code_question` (`knowledge_code`,`question_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `quiz_answer_session` (
  `id` bigint(20) unsigned NOT NULL AUTO_INCREMENT,
  `user_id` bigint(20) unsigned NOT NULL,
  `question_id` bigint(20) unsigned DEFAULT NULL COMMENT 'admin_question.id（若为内置题库题）',
  `custom_question_code` varchar(64) COLLATE utf8mb4_unicode_ci DEFAULT NULL COMMENT '非内置题：mock/外部接入的可追溯 code',
  `subject_code` varchar(32) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `question_type` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL COMMENT 'SINGLE / MULTI / JUDGE / FILL / DRAG_SORT / MATCH',
  `prompt_json` json DEFAULT NULL COMMENT '题目本身（题干、选项、正确答案、解析草稿）',
  `user_answer_json` json NOT NULL COMMENT '用户作答快照',
  `is_correct` tinyint(1) NOT NULL,
  `score` decimal(6,2) NOT NULL DEFAULT '0.00',
  `time_spent_sec` int(10) unsigned NOT NULL DEFAULT '0',
  `explain_text` varchar(1000) COLLATE utf8mb4_unicode_ci DEFAULT NULL COMMENT '即时反馈：解析文本（可由 RAG/LLM 生成，打靶可回退模板）',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `attempt_id` char(36) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `request_hash` char(64) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `response_json` json DEFAULT NULL,
  `course_id` bigint(20) DEFAULT NULL,
  `question_version` varchar(64) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `knowledge_codes_snapshot` json DEFAULT NULL,
  `hint_used` tinyint(1) NOT NULL DEFAULT '0',
  `redo_of_attempt_id` char(36) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `learning_loop_id` char(36) CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uq_quiz_answer_user_attempt` (`user_id`,`attempt_id`),
  KEY `idx_quiz_session_user_time` (`user_id`,`created_at`),
  KEY `idx_quiz_session_question` (`question_id`,`custom_question_code`),
  KEY `idx_quiz_answer_user_course_time` (`user_id`,`course_id`,`created_at`),
  KEY `idx_quiz_answer_loop` (`learning_loop_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='P5 quiz 每次答题独立记录';

CREATE TABLE IF NOT EXISTS `quiz_wrong_book` (
  `id` bigint(20) unsigned NOT NULL AUTO_INCREMENT,
  `user_id` bigint(20) unsigned NOT NULL,
  `question_id` bigint(20) unsigned DEFAULT NULL,
  `custom_question_code` varchar(64) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `subject_code` varchar(32) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `question_type` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL,
  `wrong_count` int(10) unsigned NOT NULL DEFAULT '1' COMMENT '累计错误次数',
  `correct_count` int(10) unsigned NOT NULL DEFAULT '0' COMMENT '错题复习时做对的次数（达到阈值可移除）',
  `last_wrong_answer_json` json DEFAULT NULL,
  `master_threshold` int(10) unsigned NOT NULL DEFAULT '3' COMMENT '连续做对几次移除',
  `status` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL DEFAULT 'ACTIVE' COMMENT 'ACTIVE 仍在 / MASTERED 已掌握 / ARCHIVED 手动归档',
  `next_review_at` datetime DEFAULT NULL COMMENT '下一次建议复习时间（可选地用 SM-2）',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_wrongbook_user_question` (`user_id`,`question_id`,`custom_question_code`),
  KEY `idx_wrongbook_user_status` (`user_id`,`status`,`next_review_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='P5 quiz 错题本';

CREATE TABLE IF NOT EXISTS `graph_node` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `label` varchar(32) NOT NULL COMMENT 'CourseSeries / CourseModule / KnowledgePoint / QuestionTag',
  `code` varchar(64) NOT NULL COMMENT '业务编码：series_code | module_code | KP-xxx | tag_code',
  `name` varchar(128) NOT NULL COMMENT '节点显示名',
  `subject_code` varchar(32) DEFAULT NULL COMMENT '学科 english / programming / math',
  `parent_id` bigint(20) DEFAULT NULL COMMENT '父节点（series → module 的树形归属，也可用 CONTAINS 关系表示，这里冗余方便前端树）',
  `sort_no` int(11) NOT NULL DEFAULT '0',
  `properties_json` json DEFAULT NULL COMMENT '扩展属性：difficulty、alias、description 等',
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_graph_node_label_code` (`label`,`code`),
  KEY `idx_graph_node_subject` (`subject_code`),
  KEY `idx_graph_node_parent` (`parent_id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='P4 学习图谱节点表（Neo4j 不可用时的 MySQL 替代实现）';

CREATE TABLE IF NOT EXISTS `graph_edge` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `from_node_id` bigint(20) NOT NULL,
  `to_node_id` bigint(20) NOT NULL,
  `rel_type` varchar(32) NOT NULL COMMENT 'CONTAINS(包含) / PREREQUISITE(先修) / RELATED_TO(相关) / TESTS(考核)',
  `weight` decimal(6,4) NOT NULL DEFAULT '1.0000' COMMENT '关系权重 0-1，用于推荐打分',
  `properties_json` json DEFAULT NULL COMMENT '扩展属性',
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_graph_edge_rel` (`from_node_id`,`to_node_id`,`rel_type`),
  KEY `idx_graph_edge_to` (`to_node_id`,`rel_type`),
  KEY `idx_graph_edge_type` (`rel_type`,`weight`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='P4 学习图谱关系表（PREREQUISITE/CONTAINS/… 有向边）';

CREATE TABLE IF NOT EXISTS `user_kp_mastery` (
  `user_id` bigint(20) unsigned NOT NULL,
  `course_id` bigint(20) NOT NULL,
  `knowledge_code` varchar(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `status` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL,
  `confidence` decimal(7,6) NOT NULL DEFAULT '0.000000',
  `weighted_accuracy` decimal(7,6) DEFAULT NULL,
  `scored_evidence_count` int(11) NOT NULL DEFAULT '0',
  `unique_question_count` int(11) NOT NULL DEFAULT '0',
  `reason_json` json NOT NULL,
  `evidence_ids_json` json NOT NULL,
  `next_review_at` datetime DEFAULT NULL,
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`user_id`,`course_id`,`knowledge_code`),
  KEY `idx_user_kp_mastery_due` (`user_id`,`next_review_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS `course_review` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `series_id` bigint(20) NOT NULL COMMENT '课程系列 ID',
  `user_id` bigint(20) NOT NULL COMMENT '评价用户 ID',
  `rating` tinyint(4) NOT NULL COMMENT '评分 1~5',
  `content` varchar(2000) DEFAULT NULL COMMENT '评价内容',
  `yn` tinyint(4) NOT NULL DEFAULT '1' COMMENT '有效标记：1=有效 0=软删',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `updated_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_course_review_series_user` (`series_id`,`user_id`),
  KEY `idx_course_review_series` (`series_id`,`yn`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='课程系列评价表';

CREATE TABLE IF NOT EXISTS `chat_session` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT COMMENT '自增主键（内部用）',
  `session_id` varchar(64) NOT NULL COMMENT '对外会话 ID（s_xxx 短 uuid）',
  `user_id` bigint(20) NOT NULL COMMENT '所属用户 ID，对应 sys_user.id',
  `title` varchar(128) NOT NULL COMMENT '会话标题：首条问题前 30 字回填',
  `visibility` varchar(16) NOT NULL DEFAULT 'private' COMMENT '预留协作场景：private/shared',
  `message_count` int(11) NOT NULL DEFAULT '0' COMMENT '消息条数（冗余计数，避免实时 COUNT）',
  `last_message_at` datetime(3) DEFAULT NULL COMMENT '最后对话时间，用于列表排序',
  `created_at` datetime(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  `updated_at` datetime(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  `yn` tinyint(4) NOT NULL DEFAULT '1' COMMENT '软删标记 1=有效 0=删除',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_chat_session_session_id` (`session_id`),
  KEY `idx_chat_session_user_lastmsg` (`user_id`,`last_message_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='P2 RAG 会话元数据（一对一用户，可多个会话）';

CREATE TABLE IF NOT EXISTS `chat_message` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT COMMENT '自增主键（内部用）',
  `message_id` varchar(64) NOT NULL COMMENT '对外消息 ID（m_xxx 短 uuid）',
  `session_id` varchar(64) NOT NULL COMMENT '关联 chat_session.session_id',
  `user_id` bigint(20) NOT NULL COMMENT '冗余所属用户，方便按 (user_id, created_at) 全局查聊天历史/合规',
  `role` varchar(16) NOT NULL COMMENT 'user / assistant / system',
  `content` mediumtext NOT NULL COMMENT '消息正文（assistant 为最终合并回答）',
  `rag_query_rewrite` varchar(1024) DEFAULT NULL COMMENT 'HyDE/改写后的查询',
  `rag_retrieved_count` int(11) DEFAULT NULL COMMENT '检索召回 doc 数量（断崖前）',
  `rag_final_count` int(11) DEFAULT NULL COMMENT '重排+断崖后喂给 LLM 的 doc 数量',
  `rag_docs_json` mediumtext COMMENT 'RetrievedDoc[] JSON（前端点击引用）',
  `rag_error` varchar(1024) DEFAULT NULL COMMENT '降级说明 / 链路异常摘要',
  `latency_ms` int(11) DEFAULT NULL COMMENT '整轮耗时毫秒（包含检索+生成+落库）',
  `created_at` datetime(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  `mcp_tool_calls_json` mediumtext COMMENT 'P8: MCP 工具调用记录 JSON 数组 [{call_id,tool_name,args_summary,status,latency_ms,result_summary}]',
  `mcp_called_count` int(11) DEFAULT NULL COMMENT 'P8: 本轮 MCP 工具被触发的次数（冗余统计）',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_chat_message_message_id` (`message_id`),
  KEY `idx_chat_message_session_created` (`session_id`,`created_at`),
  KEY `idx_chat_message_user_created` (`user_id`,`created_at`),
  KEY `idx_chat_message_role_created` (`role`,`created_at`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='P2 RAG 聊天消息（轮次级落库 + RAG 审计字段）';

CREATE TABLE IF NOT EXISTS `user_memory` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT COMMENT '自增主键（内部用）',
  `user_id` bigint(20) NOT NULL COMMENT '所属用户 ID，对应 sys_user.id（记忆按用户隔离）',
  `memory_type` varchar(32) NOT NULL DEFAULT 'preference' COMMENT '类型: preference/goal/profile/correction/fact',
  `topic` varchar(64) NOT NULL DEFAULT 'general' COMMENT 'topic 分组（learning-goals/debugging 等，用于 MEMORY.md 索引聚合）',
  `content` varchar(2000) NOT NULL COMMENT '记忆正文（用户偏好/目标/纠正/事实）',
  `importance` tinyint(3) unsigned NOT NULL DEFAULT '3' COMMENT '重要性 1-5（规则+LLM 双轨打分；≥4 才写长时记忆）',
  `score` double NOT NULL DEFAULT '0' COMMENT '综合分 = importance×exp(-0.01·Δt)+recency_bonus（遗忘排序用）',
  `access_count` int(11) NOT NULL DEFAULT '0' COMMENT '召回次数（近因/热度加权）',
  `deleted` tinyint(4) NOT NULL DEFAULT '0' COMMENT '软删标记 0=有效 1=被遗忘/淘汰（物理 DELETE 禁止）',
  `created_at` datetime(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT '写入时间（时间衰减基准）',
  `last_access_at` datetime(3) DEFAULT NULL COMMENT '最近一次被召回时间（recency_bonus 基准）',
  `updated_at` datetime(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  PRIMARY KEY (`id`),
  KEY `idx_um_user_created` (`user_id`,`created_at`),
  KEY `idx_um_user_score` (`user_id`,`score`),
  KEY `idx_um_user_type` (`user_id`,`memory_type`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='P4.5 AI 助手长时记忆（三层记忆 Long-term 事实源 + 遗忘曲线）';

CREATE TABLE IF NOT EXISTS `user_memory_event` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `event_type` varchar(32) NOT NULL,
  `entity_id` bigint(20) NOT NULL,
  `user_id` bigint(20) NOT NULL,
  `memory_type` varchar(32) DEFAULT NULL,
  `topic` varchar(64) DEFAULT NULL,
  `content` text NOT NULL,
  `embedding` json DEFAULT NULL,
  `importance` int(11) DEFAULT NULL,
  `score` float DEFAULT NULL,
  `access_count` int(11) NOT NULL DEFAULT '0',
  `last_access_at` datetime DEFAULT NULL,
  `valid_from` datetime NOT NULL,
  `valid_to` datetime DEFAULT NULL,
  `trace_id` varchar(64) DEFAULT NULL,
  `operator` varchar(64) DEFAULT NULL,
  `supports` json DEFAULT NULL,
  `created_at` datetime NOT NULL,
  PRIMARY KEY (`id`),
  KEY `idx_event_user` (`user_id`,`entity_id`,`valid_to`),
  KEY `idx_event_trace` (`trace_id`),
  KEY `idx_event_entity` (`entity_id`,`valid_to`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS `user_memory_entity_seq` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  PRIMARY KEY (`id`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci;

CREATE TABLE IF NOT EXISTS `gamification_badge` (
  `id` int(10) unsigned NOT NULL AUTO_INCREMENT,
  `badge_code` varchar(32) COLLATE utf8mb4_unicode_ci NOT NULL,
  `badge_name` varchar(64) COLLATE utf8mb4_unicode_ci NOT NULL,
  `badge_desc` varchar(200) COLLATE utf8mb4_unicode_ci NOT NULL,
  `category` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL COMMENT 'LEARNING/ACHIEVEMENT/SOCIAL',
  `icon_emoji` varchar(16) COLLATE utf8mb4_unicode_ci DEFAULT NULL COMMENT '?️/⚡/? 等',
  `rarity` varchar(16) COLLATE utf8mb4_unicode_ci NOT NULL DEFAULT 'COMMON' COMMENT 'COMMON/RARE/EPIC/LEGENDARY',
  `trigger_rule` varchar(64) COLLATE utf8mb4_unicode_ci NOT NULL COMMENT '业务触发规则代码',
  `rule_value` int(10) unsigned NOT NULL DEFAULT '1' COMMENT '触发阈值',
  `reward_points` int(10) unsigned NOT NULL DEFAULT '0' COMMENT '解锁时赠送积分',
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `badge_code` (`badge_code`),
  KEY `idx_category` (`category`,`yn`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='P6 徽章定义';

CREATE TABLE IF NOT EXISTS `user_badge` (
  `id` bigint(20) unsigned NOT NULL AUTO_INCREMENT,
  `user_id` bigint(20) unsigned NOT NULL,
  `badge_code` varchar(32) COLLATE utf8mb4_unicode_ci NOT NULL,
  `unlocked_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  `source_note` varchar(200) COLLATE utf8mb4_unicode_ci DEFAULT NULL COMMENT '触发描述',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_user_badge` (`user_id`,`badge_code`),
  KEY `idx_badge` (`badge_code`,`unlocked_at` DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='P6 用户徽章';

CREATE TABLE IF NOT EXISTS `user_point_log` (
  `id` bigint(20) unsigned NOT NULL AUTO_INCREMENT,
  `user_id` bigint(20) unsigned NOT NULL,
  `biz_key` varchar(64) COLLATE utf8mb4_unicode_ci NOT NULL COMMENT '业务幂等键，如 quiz-correct-Q1-u2-t20260809',
  `point_type` varchar(32) COLLATE utf8mb4_unicode_ci NOT NULL COMMENT 'LEARN_MIN/QUIZ_CORRECT/HW_SUBMIT/EXAM_PASS/LIKE_GAIN/BADGE_BONUS',
  `delta` int(11) NOT NULL,
  `balance_after` int(11) NOT NULL,
  `note` varchar(200) COLLATE utf8mb4_unicode_ci DEFAULT NULL,
  `created_at` datetime NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_user_biz` (`user_id`,`biz_key`),
  KEY `idx_user_created` (`user_id`,`created_at` DESC),
  KEY `idx_type_created` (`point_type`,`created_at` DESC)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci COMMENT='P6 积分流水（当前等级可由总积分推导）';

CREATE TABLE IF NOT EXISTS `rag_collection_meta` (
  `id` bigint(20) NOT NULL AUTO_INCREMENT,
  `collection_name` varchar(128) NOT NULL COMMENT 'Milvus collection 名（固定 knowledge_chunk_v1）',
  `partition_name` varchar(128) NOT NULL COMMENT 'Partition 名（_default / user_{id} 等）',
  `tenant_id` varchar(128) DEFAULT NULL COMMENT 'Partition 对应租户 ID（_default 为 NULL，私有分区为 user_id）',
  `display_name` varchar(256) NOT NULL COMMENT '展示名（如"公共知识库"、"uid 802 私有库"）',
  `row_count` bigint(20) NOT NULL DEFAULT '0' COMMENT '该 Partition 当前 chunk 行数',
  `source_count` int(11) NOT NULL DEFAULT '0' COMMENT '来源文档数（近似，不强制精确）',
  `last_rebuild_at` datetime(3) DEFAULT NULL COMMENT '最后一次重建索引时间',
  `last_snapshot_at` datetime(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) COMMENT '最后一次元数据快照时间',
  `status` varchar(32) NOT NULL DEFAULT 'ready' COMMENT 'ready / rebuilding / error',
  `status_message` varchar(512) DEFAULT NULL,
  `visibility` varchar(16) NOT NULL DEFAULT 'public' COMMENT 'public/private（对应导入时的 visibility）',
  `created_at` datetime(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
  `updated_at` datetime(3) NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
  `yn` tinyint(4) NOT NULL DEFAULT '1',
  PRIMARY KEY (`id`),
  UNIQUE KEY `uk_rag_collection_partition` (`collection_name`,`partition_name`),
  KEY `idx_rag_tenant` (`tenant_id`),
  KEY `idx_rag_status` (`status`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_ai_ci COMMENT='P7 管理端 RAG：知识库 Partition 元数据快照';

SET FOREIGN_KEY_CHECKS = 1;
