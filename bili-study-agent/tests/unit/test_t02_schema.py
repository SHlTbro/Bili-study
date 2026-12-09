"""T02 Seam 1: deploy/schema_v2.sql contract tests."""
from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_V2 = REPO_ROOT / "deploy" / "schema_v2.sql"

CREATE_TABLE_RE = re.compile(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?`([^`]+)`", re.IGNORECASE)
FK_REF_RE = re.compile(r"REFERENCES\s+`([^`]+)`", re.IGNORECASE)

REQUIRED_CORE_TABLES = {
    "org_institution",
    "sys_user",
    "sys_user_auth",
    "user_profile",
    "student_profile",
    "student_cohort_rel",
    "dim_course_category",
    "series",
    "series_category_rel",
    "series_cohort",
    "series_cohort_course",
    "series_cohort_session",
    "session_asset",
    "session_video",
    "session_video_chapter",
    "session_video_play",
    "session_video_play_event",
    "video_learning_publication",
    "video_learning_exercise",
    "video_knowledge_task",
    "dim_question_type",
    "question_bank",
    "question",
    "quiz_question_publication",
    "quiz_question_kp",
    "quiz_answer_session",
    "quiz_wrong_book",
    "graph_node",
    "graph_edge",
    "user_kp_mastery",
    "course_review",
    "chat_session",
    "chat_message",
    "user_memory",
    "user_memory_event",
    "user_memory_entity_seq",
    "gamification_badge",
    "user_badge",
    "user_point_log",
    "rag_collection_meta",
}

FORBIDDEN_LEGACY_TABLES = {
    "_rwtest",
    "order",
    "order_item",
    "payment_record",
    "refund_request",
    "coupon",
    "coupon_category_rel",
    "coupon_receive_record",
    "coupon_series_rel",
    "shopping_cart_item",
    "channel_commission_bill",
    "channel_commission_item",
    "teacher_compensation_bill",
    "teacher_compensation_item",
    "community_post",
    "community_comment",
    "community_react",
    "mcp_server",
    "mcp_tool",
    "mcp_tool_call_log",
    "mcp_tool_description_review_log",
    "service_ticket",
    "service_ticket_follow_record",
    "service_ticket_satisfaction_survey",
    "risk_alert_event",
    "risk_disposal_record",
    "series_exposure_log",
    "series_favorite",
    "series_search_log",
    "series_visit_log",
}


def test_schema_v2_table_count_and_required_core_tables() -> None:
    assert SCHEMA_V2.is_file(), f"Missing {SCHEMA_V2}"
    sql = SCHEMA_V2.read_text(encoding="utf-8")
    tables = CREATE_TABLE_RE.findall(sql)
    assert tables, "No CREATE TABLE statements found"
    assert len(tables) == len(set(tables)), "Duplicate table definitions found"
    table_set = set(tables)
    assert len(table_set) <= 40, f"Expected <= 40 tables, got {len(table_set)}: {sorted(table_set)}"
    missing = REQUIRED_CORE_TABLES - table_set
    assert not missing, f"Missing required active tables: {sorted(missing)}"


def test_schema_v2_has_zero_forbidden_legacy_tables_and_closed_foreign_keys() -> None:
    sql = SCHEMA_V2.read_text(encoding="utf-8")
    table_set = set(CREATE_TABLE_RE.findall(sql))
    forbidden_hits = table_set & FORBIDDEN_LEGACY_TABLES
    assert not forbidden_hits, f"Forbidden legacy tables present: {sorted(forbidden_hits)}"

    referenced_parents = set(FK_REF_RE.findall(sql))
    dangling_parents = referenced_parents - table_set
    assert not dangling_parents, f"Foreign keys reference missing tables: {sorted(dangling_parents)}"
