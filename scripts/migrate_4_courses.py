#!/usr/bin/env python3
"""Idempotent clean-database bootstrap and 4-course migration for Bili-Study v2.

Reads source data strictly read-only from legacy MySQL `edu` and legacy Milvus
`edu_knowledge`, then populates clean `bili_study_v2` (<= 40 active tables,
8 three-role accounts, 4 curated series 3189..3192) and Milvus `bili_study_v2_kb`.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import bcrypt
import pymysql
from dotenv import dotenv_values
from pymilvus import DataType, MilvusClient
from pymilvus.client.types import LoadState

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENV_PATH = REPO_ROOT / "bili-study-agent" / ".env"
SCHEMA_V2_PATH = REPO_ROOT / "deploy" / "schema_v2.sql"

TARGET_SERIES_IDS: tuple[int, ...] = (3189, 3190, 3191, 3192)
TARGET_COHORT_IDS: tuple[int, ...] = (8015, 8016, 8017, 8018)
TARGET_MILVUS_COLLECTION = "bili_study_v2_kb"
EXPECTED_ACCOUNT_PASSWORD = "Test@123456"

EXPECTED_ACCOUNTS: tuple[dict[str, Any], ...] = (
    {"id": 1001, "account": "adm02test", "username": "adm02test", "nickname": "系统管理员", "role": "admin", "email": "adm02test@bili-study.local"},
    {"id": 1002, "account": "mgr01test", "username": "mgr01test", "nickname": "教务主管一", "role": "manager", "email": "mgr01test@bili-study.local"},
    {"id": 1003, "account": "mgr02test", "username": "mgr02test", "nickname": "教务主管二", "role": "manager", "email": "mgr02test@bili-study.local"},
    {"id": 1, "account": "user000001", "username": "user000001", "nickname": "示范学员一", "role": "student", "email": "user000001@bili-study.local"},
    {"id": 1004, "account": "student02", "username": "student02", "nickname": "示范学员二", "role": "student", "email": "student02@bili-study.local"},
    {"id": 1005, "account": "student03", "username": "student03", "nickname": "示范学员三", "role": "student", "email": "student03@bili-study.local"},
    {"id": 1006, "account": "student04", "username": "student04", "nickname": "示范学员四", "role": "student", "email": "student04@bili-study.local"},
    {"id": 1007, "account": "student05", "username": "student05", "nickname": "示范学员五", "role": "student", "email": "student05@bili-study.local"},
)

FORBIDDEN_TABLES: frozenset[str] = frozenset({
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
})

ADMIN_USER_ID = 1001
BILIBILI_WEB_HOSTS = {"bilibili.com", "www.bilibili.com", "m.bilibili.com", "b23.tv"}


def sanitize_cover_url(url: str | None) -> str | None:
    """Strip mistaken Bilibili webpage URLs from series.cover_url while keeping real image paths."""
    if url is None:
        return None
    cleaned = url.strip()
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    host = (parsed.hostname or "").lower()
    if host in BILIBILI_WEB_HOSTS or any(host.endswith("." + h) for h in BILIBILI_WEB_HOSTS):
        return None
    return cleaned


def validate_migration_report(report: dict[str, Any]) -> list[str]:
    """Validate post-migration report against Issue #2 acceptance criteria."""
    errors: list[str] = []

    table_count = int(report.get("table_count", 0))
    if table_count <= 0 or table_count > 40:
        errors.append(f"table_count must be 1..40, got {table_count}")

    forbidden = report.get("forbidden_tables") or []
    if forbidden:
        errors.append(f"forbidden legacy tables present: {forbidden}")

    series_ids = sorted(int(x) for x in (report.get("series_ids") or []))
    if series_ids != list(TARGET_SERIES_IDS):
        errors.append(f"series_ids mismatch: expected {list(TARGET_SERIES_IDS)}, got {series_ids}")

    bad_covers = report.get("bad_cover_urls") or []
    if bad_covers:
        errors.append(f"bad bilibili webpage cover_url rows: {bad_covers}")

    accounts = report.get("accounts") or []
    expected_pairs = sorted((a["username"], a["role"]) for a in EXPECTED_ACCOUNTS)
    actual_pairs = sorted((a.get("username"), a.get("role")) for a in accounts)
    if actual_pairs != expected_pairs:
        errors.append(f"accounts mismatch: expected {expected_pairs}, got {actual_pairs}")

    enroll_cnt = int(report.get("student_enrollment_count", 0))
    if enroll_cnt < 20:
        errors.append(f"student_enrollment_count expected >= 20, got {enroll_cnt}")

    if report.get("milvus_collection") != TARGET_MILVUS_COLLECTION:
        errors.append(f"milvus_collection mismatch: {report.get('milvus_collection')}")
    if report.get("milvus_loaded") is not True:
        errors.append("milvus collection is not Loaded")
    if int(report.get("milvus_dim", 0)) != 1024:
        errors.append(f"milvus_dim expected 1024, got {report.get('milvus_dim')}")
    if int(report.get("milvus_row_count", 0)) <= 0:
        errors.append("milvus_row_count must be > 0")
    milvus_sids = sorted(int(x) for x in (report.get("milvus_series_ids") or []))
    if milvus_sids != list(TARGET_SERIES_IDS):
        errors.append(f"milvus_series_ids mismatch: expected {list(TARGET_SERIES_IDS)}, got {milvus_sids}")

    return errors


def _hash_password_bcrypt(raw_password: str) -> str:
    return bcrypt.hashpw(raw_password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")


def _insert_rows(cur: pymysql.cursors.DictCursor, table: str, rows: list[dict[str, Any]], *, replace: bool = False) -> int:
    if not rows:
        return 0
    cols = list(rows[0].keys())
    col_sql = ", ".join(f"`{c}`" for c in cols)
    placeholders = ", ".join(["%s"] * len(cols))
    verb = "REPLACE INTO" if replace else "INSERT INTO"
    sql = f"{verb} `{table}` ({col_sql}) VALUES ({placeholders})"
    values = [tuple(r[c] for c in cols) for r in rows]
    cur.executemany(sql, values)
    return len(rows)


def _apply_schema_v2(dst_conn: pymysql.connections.Connection, db_name: str) -> None:
    sql_text = SCHEMA_V2_PATH.read_text(encoding="utf-8")
    statements = [stmt.strip() for stmt in sql_text.split(";") if stmt.strip()]
    with dst_conn.cursor() as cur:
        cur.execute(f"CREATE DATABASE IF NOT EXISTS `{db_name}` DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_0900_ai_ci")
        cur.execute(f"USE `{db_name}`")
        for stmt in statements:
            cur.execute(stmt)
    dst_conn.commit()


def _migrate_mysql(
    src_conn: pymysql.connections.Connection,
    dst_conn: pymysql.connections.Connection,
    dst_db: str,
    milvus_row_count: int = 1238,
) -> dict[str, int]:
    _apply_schema_v2(dst_conn, dst_db)
    counts: dict[str, int] = {}

    with src_conn.cursor() as scur:
        scur.execute("SET SESSION TRANSACTION READ ONLY")

        scur.execute("SELECT * FROM org_institution WHERE id = 1")
        inst_rows = scur.fetchall()

        scur.execute("SELECT * FROM dim_course_category ORDER BY id")
        cat_rows = scur.fetchall()

        scur.execute("SELECT * FROM dim_question_type ORDER BY id")
        qtype_rows = scur.fetchall()

        scur.execute("SELECT * FROM gamification_badge ORDER BY id")
        badge_rows = scur.fetchall()

        sids_ph = ",".join(["%s"] * len(TARGET_SERIES_IDS))
        scur.execute(f"SELECT * FROM series WHERE id IN ({sids_ph}) ORDER BY id", TARGET_SERIES_IDS)
        series_rows = scur.fetchall()
        for row in series_rows:
            row["cover_url"] = sanitize_cover_url(row.get("cover_url"))
            row["created_by"] = ADMIN_USER_ID

        scur.execute(f"SELECT * FROM series_category_rel WHERE series_id IN ({sids_ph}) ORDER BY id", TARGET_SERIES_IDS)
        series_cat_rows = scur.fetchall()

        scur.execute(f"SELECT * FROM series_cohort WHERE series_id IN ({sids_ph}) ORDER BY id", TARGET_SERIES_IDS)
        cohort_rows = scur.fetchall()
        for row in cohort_rows:
            row["head_teacher_id"] = ADMIN_USER_ID

        cohort_ids = tuple(r["id"] for r in cohort_rows)
        cids_ph = ",".join(["%s"] * len(cohort_ids))
        scur.execute(f"SELECT * FROM series_cohort_course WHERE cohort_id IN ({cids_ph}) ORDER BY id", cohort_ids)
        cc_rows = scur.fetchall()

        cc_ids = tuple(r["id"] for r in cc_rows)
        cc_ph = ",".join(["%s"] * len(cc_ids))
        scur.execute(f"SELECT * FROM series_cohort_session WHERE series_cohort_course_id IN ({cc_ph}) ORDER BY id", cc_ids)
        session_rows = scur.fetchall()

        session_ids = tuple(r["id"] for r in session_rows)
        sess_ph = ",".join(["%s"] * len(session_ids))
        scur.execute(f"SELECT * FROM session_asset WHERE session_id IN ({sess_ph}) ORDER BY id", session_ids)
        asset_rows = scur.fetchall()
        for row in asset_rows:
            row["uploader_user_id"] = ADMIN_USER_ID

        asset_ids = tuple(r["id"] for r in asset_rows)
        asset_ph = ",".join(["%s"] * len(asset_ids))
        scur.execute(f"SELECT * FROM session_video WHERE asset_id IN ({asset_ph}) ORDER BY id", asset_ids)
        video_rows = scur.fetchall()

        video_ids = tuple(r["id"] for r in video_rows)
        vid_ph = ",".join(["%s"] * len(video_ids))
        scur.execute(f"SELECT * FROM session_video_chapter WHERE video_id IN ({vid_ph}) ORDER BY id", video_ids)
        chapter_rows = scur.fetchall()

        scur.execute(f"SELECT * FROM video_learning_publication WHERE video_id IN ({vid_ph}) ORDER BY id", video_ids)
        pub_rows = scur.fetchall()

        scur.execute(
            f"SELECT * FROM video_learning_exercise WHERE video_id IN ({vid_ph}) OR session_id IN ({sess_ph}) ORDER BY id",
            video_ids + session_ids,
        )
        exercise_rows = scur.fetchall()

        scur.execute(f"SELECT * FROM video_knowledge_task WHERE session_id IN ({sess_ph}) ORDER BY id", session_ids)
        vkt_rows = scur.fetchall()
        for row in vkt_rows:
            if row.get("created_by") is not None:
                row["created_by"] = ADMIN_USER_ID
            if row.get("reviewed_by") is not None:
                row["reviewed_by"] = ADMIN_USER_ID

        bank_ids = tuple(sorted({int(r["bank_id"]) for r in exercise_rows if r.get("bank_id")}))
        if bank_ids:
            bank_ph = ",".join(["%s"] * len(bank_ids))
            scur.execute(f"SELECT * FROM question_bank WHERE id IN ({bank_ph}) ORDER BY id", bank_ids)
            bank_rows = scur.fetchall()
            scur.execute(f"SELECT * FROM question WHERE bank_id IN ({bank_ph}) ORDER BY id", bank_ids)
            question_rows = scur.fetchall()
        else:
            bank_rows, question_rows = [], []

        q_ids = tuple(r["id"] for r in question_rows)
        if q_ids:
            q_ph = ",".join(["%s"] * len(q_ids))
            scur.execute(f"SELECT * FROM quiz_question_publication WHERE question_id IN ({q_ph}) ORDER BY question_id", q_ids)
            qq_pub_rows = scur.fetchall()
            for row in qq_pub_rows:
                if row.get("reviewer_user_id") is not None:
                    row["reviewer_user_id"] = ADMIN_USER_ID
            scur.execute(f"SELECT * FROM quiz_question_kp WHERE question_id IN ({q_ph}) ORDER BY question_id, knowledge_code", q_ids)
            qq_kp_rows = scur.fetchall()
        else:
            qq_pub_rows, qq_kp_rows = [], []

        scur.execute("SELECT * FROM graph_node WHERE subject_code IN ('video_topics', 'programming') ORDER BY id")
        gnode_rows = scur.fetchall()
        gnode_ids = {r["id"] for r in gnode_rows}
        scur.execute("SELECT * FROM graph_edge ORDER BY id")
        gedge_rows = [
            r for r in scur.fetchall()
            if r["from_node_id"] in gnode_ids and r["to_node_id"] in gnode_ids
        ]

    pwd_hash = _hash_password_bcrypt(EXPECTED_ACCOUNT_PASSWORD)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    user_rows = []
    auth_rows = []
    profile_rows = []
    student_profile_rows = []
    enroll_rows = []
    enroll_seq = 1
    for idx, acc in enumerate(EXPECTED_ACCOUNTS, start=1):
        uid = acc["id"]
        user_rows.append({
            "id": uid,
            "account": acc["account"],
            "username": acc["username"],
            "nickname": acc["nickname"],
            "real_name": acc["nickname"],
            "mobile": f"1390000{idx:04d}",
            "email": acc["email"],
            "gender": "male",
            "yn": 1,
            "status": 1,
            "created_at": now_str,
            "updated_at": now_str,
        })
        auth_rows.append({
            "id": uid,
            "user_id": uid,
            "password_hash": pwd_hash,
            "role_code": acc["role"],
            "yn": 1,
            "created_at": now_str,
            "updated_at": now_str,
        })
        profile_rows.append({
            "id": uid,
            "user_id": uid,
            "nickname": acc["nickname"],
        })
        if acc["role"] == "student":
            student_profile_rows.append({
                "id": uid,
                "user_id": uid,
                "learner_identity_id": 1,
                "learning_goal_id": 1,
                "yn": 1,
                "created_at": now_str,
                "updated_at": now_str,
            })
            for cohort in cohort_rows:
                enroll_rows.append({
                    "id": enroll_seq,
                    "institution_id": 1,
                    "user_id": uid,
                    "student_id": uid,
                    "cohort_id": cohort["id"],
                    "order_item_id": enroll_seq,
                    "enroll_status": "active",
                    "enroll_at": now_str,
                    "created_at": now_str,
                    "updated_at": now_str,
                })
                enroll_seq += 1

    rag_meta_rows = [{
        "id": 1,
        "collection_name": TARGET_MILVUS_COLLECTION,
        "partition_name": "",
        "tenant_id": "course_public",
        "display_name": "Bili-Study v2 课程知识库",
        "row_count": milvus_row_count,
        "source_count": len(series_rows),
        "status": "ready",
        "status_message": "4 curated courses migrated",
        "visibility": "public",
        "yn": 1,
    }]

    # Truncate target tables inside FK_CHECKS=0 in reverse-safe clean reset for 100% idempotency
    reset_tables = [
        "rag_collection_meta",
        "graph_edge",
        "graph_node",
        "quiz_question_kp",
        "quiz_question_publication",
        "question",
        "question_bank",
        "video_knowledge_task",
        "video_learning_exercise",
        "video_learning_publication",
        "session_video_chapter",
        "session_video",
        "session_asset",
        "series_cohort_session",
        "series_cohort_course",
        "series_cohort",
        "series_category_rel",
        "series",
        "student_cohort_rel",
        "student_profile",
        "user_profile",
        "sys_user_auth",
        "sys_user",
        "gamification_badge",
        "dim_question_type",
        "dim_course_category",
        "org_institution",
    ]
    with dst_conn.cursor() as dcur:
        dcur.execute(f"USE `{dst_db}`")
        dcur.execute("SET FOREIGN_KEY_CHECKS = 0")
        for tbl in reset_tables:
            dcur.execute(f"DELETE FROM `{tbl}`")

        counts["org_institution"] = _insert_rows(dcur, "org_institution", inst_rows)
        counts["dim_course_category"] = _insert_rows(dcur, "dim_course_category", cat_rows)
        counts["dim_question_type"] = _insert_rows(dcur, "dim_question_type", qtype_rows)
        counts["gamification_badge"] = _insert_rows(dcur, "gamification_badge", badge_rows)
        counts["sys_user"] = _insert_rows(dcur, "sys_user", user_rows)
        counts["sys_user_auth"] = _insert_rows(dcur, "sys_user_auth", auth_rows)
        counts["user_profile"] = _insert_rows(dcur, "user_profile", profile_rows)
        counts["student_profile"] = _insert_rows(dcur, "student_profile", student_profile_rows)
        counts["series"] = _insert_rows(dcur, "series", series_rows)
        counts["series_category_rel"] = _insert_rows(dcur, "series_category_rel", series_cat_rows)
        counts["series_cohort"] = _insert_rows(dcur, "series_cohort", cohort_rows)
        counts["series_cohort_course"] = _insert_rows(dcur, "series_cohort_course", cc_rows)
        counts["series_cohort_session"] = _insert_rows(dcur, "series_cohort_session", session_rows)
        counts["session_asset"] = _insert_rows(dcur, "session_asset", asset_rows)
        counts["session_video"] = _insert_rows(dcur, "session_video", video_rows)
        counts["session_video_chapter"] = _insert_rows(dcur, "session_video_chapter", chapter_rows)
        counts["video_learning_publication"] = _insert_rows(dcur, "video_learning_publication", pub_rows)
        counts["video_learning_exercise"] = _insert_rows(dcur, "video_learning_exercise", exercise_rows)
        counts["video_knowledge_task"] = _insert_rows(dcur, "video_knowledge_task", vkt_rows)
        counts["question_bank"] = _insert_rows(dcur, "question_bank", bank_rows)
        counts["question"] = _insert_rows(dcur, "question", question_rows)
        counts["quiz_question_publication"] = _insert_rows(dcur, "quiz_question_publication", qq_pub_rows)
        counts["quiz_question_kp"] = _insert_rows(dcur, "quiz_question_kp", qq_kp_rows)
        counts["graph_node"] = _insert_rows(dcur, "graph_node", gnode_rows)
        counts["graph_edge"] = _insert_rows(dcur, "graph_edge", gedge_rows)
        counts["student_cohort_rel"] = _insert_rows(dcur, "student_cohort_rel", enroll_rows)
        counts["rag_collection_meta"] = _insert_rows(dcur, "rag_collection_meta", rag_meta_rows)
        dcur.execute("SET FOREIGN_KEY_CHECKS = 1")
    dst_conn.commit()
    return counts


def _migrate_milvus(milvus_uri: str, src_collection: str = "edu_knowledge", dst_collection: str = TARGET_MILVUS_COLLECTION) -> int:
    client = MilvusClient(uri=milvus_uri, timeout=30)

    # Read strictly from src_collection without modifying it
    rows: list[dict[str, Any]] = []
    expr = f"series_id in {list(TARGET_SERIES_IDS)}"
    it = client.query_iterator(
        collection_name=src_collection,
        filter=expr,
        batch_size=500,
        output_fields=["*"],
    )
    try:
        while True:
            batch = it.next()
            if not batch:
                break
            rows.extend(batch)
    finally:
        it.close()

    if not rows:
        raise RuntimeError(f"No rows matched `{expr}` in source collection `{src_collection}`")

    if client.has_collection(dst_collection):
        client.drop_collection(dst_collection)

    schema = client.create_schema(auto_id=False, enable_dynamic_field=True)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("chunk_id", DataType.VARCHAR, max_length=128)
    schema.add_field("content", DataType.VARCHAR, max_length=8192)
    schema.add_field("content_type", DataType.VARCHAR, max_length=32)
    schema.add_field("source_file", DataType.VARCHAR, max_length=256)
    schema.add_field("dense_vec", DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field("sparse_vec", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("tenant_id", DataType.VARCHAR, max_length=100)
    schema.add_field("visibility", DataType.VARCHAR, max_length=20)

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="dense_vec",
        index_type="IVF_FLAT",
        metric_type="COSINE",
        params={"nlist": 128},
    )
    index_params.add_index(
        field_name="sparse_vec",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="IP",
    )

    client.create_collection(
        collection_name=dst_collection,
        schema=schema,
        index_params=index_params,
    )

    for start in range(0, len(rows), 200):
        client.insert(collection_name=dst_collection, data=rows[start : start + 200])

    client.flush(dst_collection)
    client.load_collection(dst_collection)
    return len(rows)


def collect_report(
    dst_conn: pymysql.connections.Connection,
    dst_db: str,
    milvus_uri: str,
    milvus_collection: str = TARGET_MILVUS_COLLECTION,
) -> dict[str, Any]:
    with dst_conn.cursor() as cur:
        cur.execute(f"USE `{dst_db}`")
        cur.execute("SHOW TABLES")
        tables = [list(r.values())[0] for r in cur.fetchall()]
        forbidden = sorted(set(tables) & FORBIDDEN_TABLES)

        cur.execute("SELECT id, cover_url FROM series ORDER BY id")
        series_rows = cur.fetchall()
        series_ids = [int(r["id"]) for r in series_rows]
        bad_covers = [
            r["cover_url"]
            for r in series_rows
            if r.get("cover_url") and sanitize_cover_url(r["cover_url"]) is None
        ]

        cur.execute(
            "SELECT u.username, a.role_code AS role FROM sys_user u "
            "JOIN sys_user_auth a ON u.id = a.user_id ORDER BY u.id"
        )
        accounts = cur.fetchall()

        cur.execute(
            "SELECT COUNT(*) AS cnt FROM student_cohort_rel r "
            "JOIN sys_user_auth a ON r.user_id = a.user_id "
            "WHERE a.role_code = 'student' AND r.enroll_status = 'active'"
        )
        enroll_cnt = int(cur.fetchone()["cnt"])

    mc = MilvusClient(uri=milvus_uri, timeout=15)
    has_col = mc.has_collection(milvus_collection)
    milvus_loaded = False
    milvus_row_count = 0
    milvus_dim = 0
    milvus_series_ids: list[int] = []
    if has_col:
        ls = mc.get_load_state(milvus_collection)
        milvus_loaded = ls.get("state") == LoadState.Loaded
        stats = mc.get_collection_stats(milvus_collection)
        milvus_row_count = int(stats.get("row_count") or 0)
        desc = mc.describe_collection(milvus_collection)
        for f in desc.get("fields", []):
            if f.get("name") == "dense_vec":
                milvus_dim = int((f.get("params") or {}).get("dim") or 0)
        it = mc.query_iterator(collection_name=milvus_collection, batch_size=500, output_fields=["series_id"])
        seen_sids: set[int] = set()
        try:
            while True:
                batch = it.next()
                if not batch:
                    break
                for r in batch:
                    if r.get("series_id") is not None:
                        seen_sids.add(int(r["series_id"]))
        finally:
            it.close()
        milvus_series_ids = sorted(seen_sids)

    return {
        "database": dst_db,
        "table_count": len(tables),
        "tables": sorted(tables),
        "forbidden_tables": forbidden,
        "series_ids": series_ids,
        "bad_cover_urls": bad_covers,
        "accounts": accounts,
        "student_enrollment_count": enroll_cnt,
        "milvus_collection": milvus_collection,
        "milvus_loaded": milvus_loaded,
        "milvus_row_count": milvus_row_count,
        "milvus_dim": milvus_dim,
        "milvus_series_ids": milvus_series_ids,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bootstrap bili_study_v2 and migrate 4 curated courses.")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH, help="Target v2 .env file.")
    parser.add_argument("--src-host", default="127.0.0.1", help="Legacy read-only MySQL host.")
    parser.add_argument("--src-port", type=int, default=3306, help="Legacy read-only MySQL port.")
    parser.add_argument("--src-db", default="edu", help="Legacy read-only MySQL database.")
    parser.add_argument("--src-user", default="", help="Legacy MySQL user (defaults to target MYSQL_USER).")
    parser.add_argument("--src-password", default="", help="Legacy MySQL password (defaults to target MYSQL_PASSWORD).")
    parser.add_argument("--verify-only", action="store_true", help="Only verify existing target MySQL & Milvus.")
    parser.add_argument("--skip-milvus", action="store_true", help="Skip Milvus copy step.")
    args = parser.parse_args(argv)

    env = dotenv_values(args.env_file) if args.env_file.is_file() else {}
    dst_host = str(env.get("MYSQL_HOST") or "192.168.85.101")
    dst_port = int(env.get("MYSQL_PORT") or 3306)
    dst_user = str(env.get("MYSQL_USER") or "root")
    dst_pwd = str(env.get("MYSQL_PASSWORD") or "")
    dst_db = str(env.get("MYSQL_DATABASE") or "bili_study_v2")
    milvus_uri = str(env.get("MILVUS_URI") or "http://192.168.85.101:19530")
    milvus_col = str(env.get("MILVUS_COLLECTION") or TARGET_MILVUS_COLLECTION)

    dst_conn = pymysql.connect(
        host=dst_host,
        port=dst_port,
        user=dst_user,
        password=dst_pwd,
        charset="utf8mb4",
        cursorclass=pymysql.cursors.DictCursor,
    )
    try:
        if not args.verify_only:
            milvus_rows = 1238
            if not args.skip_milvus:
                milvus_rows = _migrate_milvus(milvus_uri, "edu_knowledge", milvus_col)

            src_conn = pymysql.connect(
                host=args.src_host,
                port=args.src_port,
                user=args.src_user or dst_user,
                password=args.src_password or dst_pwd,
                database=args.src_db,
                charset="utf8mb4",
                cursorclass=pymysql.cursors.DictCursor,
            )
            try:
                _migrate_mysql(src_conn, dst_conn, dst_db, milvus_row_count=milvus_rows)
            finally:
                src_conn.close()

        report = collect_report(dst_conn, dst_db, milvus_uri, milvus_col)
    finally:
        dst_conn.close()

    violations = validate_migration_report(report)
    print(json.dumps({"ok": len(violations) == 0, "violations": violations, "report": report}, ensure_ascii=False, indent=2))
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
