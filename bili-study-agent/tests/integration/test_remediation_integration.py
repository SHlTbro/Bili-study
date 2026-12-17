"""Real-VM MySQL/Neo4j integration tests for T13 mastery API, legacy reviews, and diagnosis hook."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
import pytest

from app.auth.schemas import UserRole
from app.auth.service import create_access_token
from app.common.exceptions import AppException
from app.config import settings
from app.database import close_mysql, close_neo4j, fetch_one, init_mysql, init_neo4j, transaction
from app.domains.review.router import router as review_router
from app.domains.review.mastery.fsrs_scheduler import new_card_json, review
from fsrs import Rating


def _build_review_app() -> FastAPI:
    app = FastAPI()

    @app.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
        detail = exc.detail if settings.DEBUG else None
        return JSONResponse(
            status_code=exc.http_status,
            content={"code": exc.code, "message": exc.message, "data": detail},
        )

    app.include_router(review_router)
    return app


def _auth_headers(user_id: int) -> dict[str, str]:
    token, _ = create_access_token(user_id=user_id, role=UserRole.STUDENT)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def temp_student():
    await init_mysql()
    try:
        init_neo4j()
    except Exception:
        pass
    tag = uuid4().hex[:10]
    account = f"t13_test_{tag}"
    async with transaction() as (_, cur):
        await cur.execute(
            "INSERT INTO sys_user (account, username, nickname, yn, status, created_at, updated_at) "
            "VALUES (%s, %s, %s, 1, 1, NOW(), NOW())",
            (account, account, f"T13-{tag[:6]}"),
        )
        uid = int(cur.lastrowid)
        await cur.execute(
            "INSERT INTO sys_user_auth (user_id, password_hash, role_code, yn, created_at, updated_at) "
            "VALUES (%s, %s, 'student', 1, NOW(), NOW())",
            (uid, "$2b$12$placeholderplaceholderplaceholderplaceholderplaceholder"),
        )
    try:
        yield uid
    finally:
        async with transaction() as (_, cur):
            await cur.execute("DELETE FROM sys_user_auth WHERE user_id = %s", (uid,))
            await cur.execute("DELETE FROM sys_user WHERE id = %s", (uid,))
        close_neo4j()
        await close_mysql()


@pytest.mark.asyncio
async def test_legacy_course_reviews_and_mastery_endpoints_zero_collision(temp_student: int):
    app = _build_review_app()
    headers = _auth_headers(temp_student)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # 1. Existing course review route remains untouched
        legacy_resp = await client.get("/api/courses/3192/reviews", headers=headers)
        assert legacy_resp.status_code == 200
        legacy_body = legacy_resp.json()
        assert legacy_body["code"] == 0
        assert {"total", "page", "page_size", "items"} <= set(legacy_body["data"].keys())

        # 2. Auth gate on new mastery route
        unauth = await client.get("/api/review/mastery/series/3192")
        assert unauth.status_code == 401

        # 3. Record mastery events: independent vs hint_level=2
        ev_indep = await client.post(
            "/api/review/mastery/events",
            headers=headers,
            json={
                "series_id": 3192,
                "kp_code": "KP-001",
                "event_type": "quiz_attempt",
                "is_correct": True,
                "hint_level": 0,
                "response_ms": 18000,
                "bloom_level": "remember",
            },
        )
        assert ev_indep.status_code == 200
        d_indep = ev_indep.json()["data"]

        ev_hint = await client.post(
            "/api/review/mastery/events",
            headers=headers,
            json={
                "series_id": 3192,
                "kp_code": "KP-002",
                "event_type": "quiz_attempt",
                "is_correct": True,
                "hint_level": 2,
                "response_ms": 30000,
                "bloom_level": "remember",
            },
        )
        assert ev_hint.status_code == 200
        d_hint = ev_hint.json()["data"]
        assert (d_hint["p_after"] - d_hint["p_before"]) < (d_indep["p_after"] - d_indep["p_before"])

        # 4. Backdate KP-001 review by 30 days -> decays below 0.75 and enters due_reviews
        t_past = datetime.now(timezone.utc) - timedelta(days=30)
        past_res = review(new_card_json(now=t_past), Rating.Good, now=t_past)
        async with transaction() as (_, cur):
            await cur.execute(
                "UPDATE user_kp_mastery_state "
                "SET p_mastery = 0.900000, fsrs_card_json = %s, last_review_at = %s, due_at = %s "
                "WHERE user_id = %s AND series_id = 3192 AND kp_code = 'KP-001'",
                (
                    json.dumps(past_res.card_json),
                    past_res.last_review_at.replace(tzinfo=None),
                    past_res.due_at.replace(tzinfo=None),
                    temp_student,
                ),
            )

        series_resp = await client.get("/api/review/mastery/series/3192", headers=headers)
        assert series_resp.status_code == 200
        s_data = series_resp.json()["data"]
        by_kp = {item["kp_code"]: item for item in s_data["items"]}
        assert by_kp["KP-001"]["p_effective"] < 0.75
        assert by_kp["KP-001"]["is_due"] is True
        due_codes = {item["kp_code"] for item in s_data["due_reviews"]}
        assert "KP-001" in due_codes

        # 5. Remediation by kp_code (real course 3192 graph,Neo4j or MySQL fallback)
        rem_resp = await client.post(
            "/api/review/mastery/remediation",
            headers=headers,
            json={"series_id": 3192, "kp_code": "KP-012", "max_hops": 4},
        )
        assert rem_resp.status_code == 200
        rem = rem_resp.json()["data"]
        assert rem["source"] in ("neo4j", "mysql_fallback")
        assert rem["target_kp_code"] == "KP-012"
        assert rem["total_duration_sec"] <= 600.0
        assert rem["compute_ms"] < 30.0
        assert len(rem["clips"]) >= 1

        # 6. T14 bridge: remediation by (video_id, timestamp_ms) when kp_code omitted
        bridge_resp = await client.post(
            "/api/review/mastery/remediation",
            headers=headers,
            json={"series_id": 3192, "video_id": 205799, "timestamp_ms": 30000},
        )
        assert bridge_resp.status_code == 200
        bridge = bridge_resp.json()["data"]
        assert bridge["target_kp_code"] == "KP-009"
        assert bridge["total_duration_sec"] <= 600.0

        # 7. Interrogate #10: unknown kp_code returns 404 consistently with /events and video_id
        missing_kp = await client.post(
            "/api/review/mastery/remediation",
            headers=headers,
            json={"series_id": 3192, "kp_code": "NO_SUCH_KP"},
        )
        assert missing_kp.status_code == 404

        # 8. Interrogate #1/#3/#7: revealed=True penalizes BKT, cold watch does not enter due_reviews
        #    or double-boost, and bloom_level=analyze applies (0.20, 0.15) after remember
        ev_watch = await client.post(
            "/api/review/mastery/events",
            headers=headers,
            json={
                "series_id": 3192,
                "kp_code": "KP-003",
                "event_type": "remed_watch",
                "watch_ratio": 0.85,
            },
        )
        assert ev_watch.status_code == 200
        dw = ev_watch.json()["data"]
        assert dw["p_after"] == pytest.approx(0.38, abs=1e-6)
        assert dw["attempt_count"] == 0

        ser_after_watch = await client.get("/api/review/mastery/series/3192", headers=headers)
        due_after_watch = {x["kp_code"] for x in ser_after_watch.json()["data"]["due_reviews"]}
        assert "KP-003" not in due_after_watch

        ev_rev = await client.post(
            "/api/review/mastery/events",
            headers=headers,
            json={
                "series_id": 3192,
                "kp_code": "KP-004",
                "event_type": "quiz_attempt",
                "is_correct": True,
                "hint_level": 0,
                "revealed": True,
                "bloom_level": "remember",
            },
        )
        assert ev_rev.status_code == 200
        drev = ev_rev.json()["data"]
        assert drev["p_after"] < drev["p_before"]
        assert drev["fsrs_rating"] == 1

        ev_an = await client.post(
            "/api/review/mastery/events",
            headers=headers,
            json={
                "series_id": 3192,
                "kp_code": "KP-004",
                "event_type": "quiz_attempt",
                "is_correct": True,
                "hint_level": 0,
                "bloom_level": "analyze",
            },
        )
        assert ev_an.status_code == 200
        assert ev_an.json()["data"]["effective_guess"] == pytest.approx(0.20, abs=1e-6)


@pytest.mark.asyncio
async def test_diagnosis_hook_updates_mastery_and_fills_remediation_path(temp_student: int):
    from app.domains.review.mastery.router import build_remediation_for_user
    from app.domains.video_learning.diagnosis import (
        BloomAttemptRequest,
        VariantAttemptRequest,
        submit_bloom_attempt,
        submit_variant_attempt,
    )

    # Verify Neo4j-down automatic MySQL fallback returns same valid remediation path
    fb = await build_remediation_for_user(
        user_id=temp_student,
        series_id=3192,
        kp_code="KP-012",
        allow_default_driver=False,
    )
    assert fb.source == "mysql_fallback"
    assert fb.total_duration_sec <= 600.0
    assert "KP-012" in fb.selected_kps

    # Seed a temporary PUBLISHED + teacher_approved V2 question linked to exact KP-012 in series 3192.
    # Reuse enrolled user_id=1 only for this isolated temp question, cleaning up all created rows in finally.
    tag = uuid4().hex[:8]
    enroll_ctx = await fetch_one(
        """
        SELECT scr.user_id, ccc.id AS course_id, s.institution_id, sv.id AS video_id
        FROM student_cohort_rel scr
        JOIN series_cohort sc ON sc.id = scr.cohort_id
        JOIN series s ON s.id = sc.series_id
        JOIN series_cohort_course ccc ON ccc.cohort_id = sc.id
        JOIN series_cohort_session scs ON scs.series_cohort_course_id = ccc.id
        JOIN session_asset sa ON sa.session_id = scs.id
        JOIN session_video sv ON sv.asset_id = sa.id
        WHERE scr.user_id = 1 AND scr.enroll_status = 'active' AND s.id = 3192 AND sv.id = 205799
        LIMIT 1
        """
    )
    assert enroll_ctx is not None
    learner_uid = int(enroll_ctx["user_id"])
    cat = await fetch_one("SELECT id FROM dim_course_category WHERE yn=1 ORDER BY id LIMIT 1")
    qtype = await fetch_one("SELECT id FROM dim_question_type WHERE type_code='single_choice' LIMIT 1")
    assert cat is not None and qtype is not None
    pre_state = await fetch_one(
        "SELECT id FROM user_kp_mastery_state WHERE user_id=%s AND series_id=3192 AND kp_code='KP-012'",
        (learner_uid,),
    )
    assert pre_state is None, "Expected clean KP-012 state for user 1 before isolated test"

    bank_id = None
    qid = None
    variant_id = None
    try:
        async with transaction() as (_, cur):
            await cur.execute(
                "INSERT INTO question_bank (institution_id, category_id, bank_code, bank_name, yn, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, 1, NOW(), NOW())",
                (int(enroll_ctx["institution_id"]), int(cat["id"]), f"T13-{tag}", f"T13 Temp {tag}"),
            )
            bank_id = int(cur.lastrowid)
            opts = json.dumps(
                [
                    {"label": "A", "content": "Skills 封装流程降低调试与开发成本"},
                    {"label": "B", "content": "Skills 会无限增加协议通信成本"},
                    {"label": "C", "content": "Skills 仅适用于静态文档解析"},
                    {"label": "D", "content": "Skills 无法复用任何行业经验"},
                ],
                ensure_ascii=False,
            )
            await cur.execute(
                "INSERT INTO question (bank_id, question_type_id, question_code, stem, options_json, "
                "answer_text, analysis_text, yn, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, 'A', 'Skills 通过经验沉淀降低调试与开发成本。', 1, NOW(), NOW())",
                (bank_id, int(qtype["id"]), f"Q-T13-{tag}", f"关于 Skills 降本增效机制（{tag}）哪项正确？", opts),
            )
            qid = int(cur.lastrowid)
            await cur.execute(
                "INSERT INTO quiz_question_publication "
                "(question_id, course_id, question_version, subject_code, difficulty, source, review_status, published_at, content_authorization_ref, created_at, updated_at) "
                "VALUES (%s, %s, %s, 'video_topics', 'understand', 'video_generated_v2', 'PUBLISHED', NOW(), 'T13 test', NOW(), NOW())",
                (qid, int(enroll_ctx["course_id"]), f"ver_{tag}"),
            )
            misc = json.dumps(
                {
                    "B": {
                        "misconception_type": "concept_confusion",
                        "misconception_label": "混淆 MCP 与 Skills 成本",
                        "remediation_hint": "回看 KP-012 成本对比片段",
                    }
                },
                ensure_ascii=False,
            )
            await cur.execute(
                "INSERT INTO question_bloom_meta (question_id, video_id, artifact_sha256, bloom_level, "
                "source_window_id, node_id, start_ms, end_ms, evidence_quote, distractor_misconceptions_json, "
                "critic_scores_json, blind_solver_passed, generator_model, review_status) "
                "VALUES (%s, 205799, %s, 'understand', 1, 'ch-1', 310000, 340000, 'Skills 降低调试与开发成本', %s, '{}', 1, 'test', 'teacher_approved')",
                (qid, "b" * 64, misc),
            )
            await cur.execute(
                "INSERT INTO quiz_question_kp (question_id, knowledge_code) VALUES (%s, 'KP-012')",
                (qid,),
            )
            await cur.execute(
                "INSERT INTO variant_question_pool (base_question_id, video_id, target_misconception_type, "
                "bloom_level, source_window_id, start_ms, end_ms, stem, options_json, answer_option, analysis_text, status) "
                "VALUES (%s, 205799, 'concept_confusion', 'understand', 1, 310000, 340000, %s, %s, 'A', '变式解析。', 'active')",
                (qid, f"变式题：Skills 如何降低工程成本（{tag}）？", opts),
            )
            variant_id = int(cur.lastrowid)

        wrong = await submit_bloom_attempt(
            learner_uid,
            BloomAttemptRequest(question_id=qid, selected_option="B"),
        )
        assert wrong.is_correct is False
        assert wrong.remediation_path is not None and len(wrong.remediation_path) >= 1
        assert sum(c["duration_sec"] for c in wrong.remediation_path) <= 600.0
        assert any("KP-012" in c["kp_codes"] for c in wrong.remediation_path)

        st_after_wrong = await fetch_one(
            "SELECT p_mastery, attempt_count FROM user_kp_mastery_state WHERE user_id=%s AND series_id=3192 AND kp_code='KP-012'",
            (learner_uid,),
        )
        assert st_after_wrong is not None
        assert int(st_after_wrong["attempt_count"]) == 1

        var_ok = await submit_variant_attempt(
            learner_uid,
            variant_id,
            VariantAttemptRequest(selected_option="A", diagnosis_id=wrong.diagnosis_id),
        )
        assert var_ok.is_correct is True
        st_after_var = await fetch_one(
            "SELECT p_mastery, attempt_count FROM user_kp_mastery_state WHERE user_id=%s AND series_id=3192 AND kp_code='KP-012'",
            (learner_uid,),
        )
        assert st_after_var is not None
        assert int(st_after_var["attempt_count"]) == 2
        assert float(st_after_var["p_mastery"]) > float(st_after_wrong["p_mastery"])

        ok_res = await submit_bloom_attempt(
            learner_uid,
            BloomAttemptRequest(question_id=qid, selected_option="A"),
        )
        assert ok_res.is_correct is True
        assert ok_res.remediation_path is None
    finally:
        async with transaction() as (_, cur):
            await cur.execute(
                "DELETE FROM user_kp_mastery_event WHERE user_id = %s AND series_id = 3192 AND kp_code = 'KP-012'",
                (learner_uid,),
            )
            await cur.execute(
                "DELETE FROM user_kp_mastery_state WHERE user_id = %s AND series_id = 3192 AND kp_code = 'KP-012'",
                (learner_uid,),
            )
            if qid is not None:
                await cur.execute(
                    "DELETE FROM quiz_wrong_book WHERE user_id = %s AND question_id = %s",
                    (learner_uid, qid),
                )
            if variant_id is not None:
                await cur.execute("DELETE FROM variant_question_attempt WHERE variant_id = %s", (variant_id,))
                await cur.execute("DELETE FROM variant_question_pool WHERE id = %s", (variant_id,))
            if qid is not None:
                await cur.execute("DELETE FROM quiz_question_kp WHERE question_id = %s", (qid,))
                await cur.execute("DELETE FROM quiz_attempt_diagnosis WHERE question_id = %s", (qid,))
                await cur.execute("DELETE FROM question_bloom_meta WHERE question_id = %s", (qid,))
                await cur.execute("DELETE FROM quiz_question_publication WHERE question_id = %s", (qid,))
                await cur.execute("DELETE FROM question WHERE id = %s", (qid,))
            if bank_id is not None:
                await cur.execute("DELETE FROM question_bank WHERE id = %s", (bank_id,))
