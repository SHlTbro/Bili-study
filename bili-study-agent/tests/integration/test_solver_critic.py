"""Real-VM integration tests for T09 V2 generation, audit persistence, and teacher review API."""
from __future__ import annotations

import asyncio
from pathlib import Path
import time

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
import pytest

from app.auth.schemas import UserRole
from app.auth.service import create_access_token
from app.common.exceptions import AppException
from app.config import settings
from app.database import (
    close_minio,
    close_mysql,
    fetch_all,
    fetch_one,
    init_minio,
    init_mysql,
    transaction,
)
from app.domains.video_learning.bloom_schemas import (
    BloomLevel,
    CriticVerdict,
    DraftBloomQuestion,
    GroundedBloomQuestion,
    MisconceptionType,
    SolverAnswer,
    SolverRequest,
    SourceWindow,
)
from app.domains.video_learning.exercise_pipeline import (
    GenerationRequest,
    V2Agents,
    extract_source_windows,
)
from app.domains.video_learning.publication import _read_verified_artifact, get_video_publication
from app.domains.video_learning.router import get_v2_agents, router
from app.services.source_asset_store import SourceAssetStore

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATION_002 = REPO_ROOT / "deploy" / "migrations" / "002_bloom_review_status.sql"


async def _apply_migration_002() -> None:
    sql_text = MIGRATION_002.read_text(encoding="utf-8")
    lines = [ln for ln in sql_text.splitlines() if not ln.lstrip().startswith("--")]
    statements = [stmt.strip() for stmt in "\n".join(lines).split(";") if stmt.strip()]
    async with transaction() as (_, cur):
        for stmt in statements:
            await cur.execute(stmt)


def _build_test_app() -> FastAPI:
    app = FastAPI()

    @app.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
        detail = exc.detail if settings.DEBUG else None
        return JSONResponse(
            status_code=exc.http_status,
            content={"code": exc.code, "message": exc.message, "data": detail},
        )

    app.include_router(router)
    return app


def _make_stub_agents() -> V2Agents:
    correct_text = "利用核心机制结合当前条件给出准确解释"
    distractor_texts = (
        "忽略前置条件直接套用固定结论",
        "将因果关系完全颠倒后再进行推理",
        "仅在无约束场景下推广局部经验",
    )
    misconceptions = (
        (
            MisconceptionType.CONDITION_OMISSION,
            "忽略必要约束条件",
            "回看视频中强调的触发前提与适用边界。",
        ),
        (
            MisconceptionType.CAUSAL_REVERSAL,
            "因果方向颠倒",
            "梳理讲解中的前置原因与后续结果顺序。",
        ),
        (
            MisconceptionType.OVERGENERALIZATION,
            "过度泛化局部结论",
            "确认该结论仅适用于当前章节所讨论的特定条件。",
        ),
    )

    class _StubGenerator:
        async def generate(self, req: GenerationRequest) -> DraftBloomQuestion:
            options = [{"label": "A", "content": correct_text}]
            for idx, lbl in enumerate(("B", "C", "D")):
                mt, ml, rh = misconceptions[idx]
                options.append(
                    {
                        "label": lbl,
                        "content": distractor_texts[idx],
                        "misconception_type": mt,
                        "misconception_label": ml,
                        "remediation_hint": rh,
                    }
                )
            return DraftBloomQuestion.model_validate(
                {
                    "bloom_level": req.bloom_level,
                    "stem": f"[{req.bloom_level.value}] 结合窗口{req.window.id}内容，下列哪项分析最符合课程原意？",
                    "options": options,
                    "answer": "A",
                    "analysis": "依据课程对应章节字幕片段，A 项表述与讲解完全一致。",
                    "source_window_id": req.window.id,
                }
            )

    class _StubSolver:
        async def solve(self, req: SolverRequest) -> SolverAnswer:
            if req.material is not None:
                for opt in req.options:
                    if opt.content == correct_text:
                        return SolverAnswer(
                            predicted_label=opt.label,
                            confidence=0.9,
                            cue="依据视频字幕窗口直接作答",
                        )
                return SolverAnswer(predicted_label="A", confidence=0.2, cue="未命中")
            return SolverAnswer(predicted_label="B", confidence=0.3, cue="无材料低置信度猜测")

    class _StubCritic:
        def __init__(self) -> None:
            self._seen_stems: dict[str, int] = {}

        async def critique(
            self,
            question: GroundedBloomQuestion,
            window: SourceWindow,
        ) -> CriticVerdict:
            if question.bloom_level == BloomLevel.ANALYZE:
                return CriticVerdict(
                    faithfulness=3,
                    uniqueness=5,
                    bloom_alignment=5,
                    predicted_bloom=BloomLevel.ANALYZE,
                    fix_instructions=["需进一步强化高阶分析依据"],
                    model_claimed_pass=True,
                )
            seen = self._seen_stems.get(question.stem, 0) + 1
            self._seen_stems[question.stem] = seen
            if seen == 1:
                return CriticVerdict(
                    faithfulness=3,
                    uniqueness=5,
                    bloom_alignment=5,
                    predicted_bloom=question.bloom_level,
                    fix_instructions=["初稿需收窄干扰项边界"],
                    model_claimed_pass=False,
                )
            return CriticVerdict(
                faithfulness=5,
                uniqueness=5,
                bloom_alignment=5,
                predicted_bloom=question.bloom_level,
                fix_instructions=[],
                model_claimed_pass=True,
            )

    return V2Agents(
        generator=_StubGenerator(),
        solver=_StubSolver(),
        critic=_StubCritic(),
        generator_model="stub-strong-v2",
    )


async def _cleanup_v2_run(video_id: int, run_id: str) -> None:
    bank_code = f"vk2_{video_id}_{run_id}"
    async with transaction() as (_, cur):
        await cur.execute(
            "DELETE FROM exercise_generation_audit WHERE video_id=%s AND run_id=%s",
            (video_id, run_id),
        )
        await cur.execute("SELECT id FROM question_bank WHERE bank_code=%s", (bank_code,))
        bank_row = await cur.fetchone()
        if bank_row:
            bank_id = int(bank_row[0])
            await cur.execute("SELECT id FROM question WHERE bank_id=%s", (bank_id,))
            q_rows = await cur.fetchall()
            q_ids = [int(r[0]) for r in q_rows]
            if q_ids:
                placeholders = ",".join(["%s"] * len(q_ids))
                await cur.execute(
                    f"DELETE FROM quiz_question_kp WHERE question_id IN ({placeholders})",
                    tuple(q_ids),
                )
                await cur.execute(
                    f"DELETE FROM quiz_question_publication WHERE question_id IN ({placeholders})",
                    tuple(q_ids),
                )
                await cur.execute(
                    f"DELETE FROM question_bloom_meta WHERE question_id IN ({placeholders})",
                    tuple(q_ids),
                )
                await cur.execute(
                    f"DELETE FROM question WHERE id IN ({placeholders})",
                    tuple(q_ids),
                )
            await cur.execute("DELETE FROM question_bank WHERE id=%s", (bank_id,))


@pytest.mark.asyncio
async def test_vm_v2_generation_audit_funnel_and_teacher_review_lifecycle() -> None:
    """Slices 5 & 6: real VM MySQL/MinIO, DEBUG=false, V2 generate/poll/audit/review + 401/403/404/409."""
    await init_mysql()
    init_minio()
    created_run_id: str | None = None
    target_video_id: int | None = None

    try:
        assert settings.DEBUG is False, "Integration tests must run with DEBUG=false"
        await _apply_migration_002()
        # Verify idempotent re-run of 002 migration does not fail
        await _apply_migration_002()

        admin_row = await fetch_one(
            "SELECT u.id FROM sys_user u JOIN sys_user_auth a ON a.user_id=u.id "
            "WHERE u.yn=1 AND a.role_code='admin' ORDER BY u.id LIMIT 1"
        )
        student_row = await fetch_one(
            "SELECT u.id FROM sys_user u JOIN sys_user_auth a ON a.user_id=u.id "
            "WHERE u.yn=1 AND a.role_code='student' ORDER BY u.id LIMIT 1"
        )
        assert admin_row is not None and student_row is not None

        admin_token, _ = create_access_token(int(admin_row["id"]), UserRole.ADMIN)
        student_token, _ = create_access_token(int(student_row["id"]), UserRole.STUDENT)
        admin_headers = {"Authorization": f"Bearer {admin_token}"}
        student_headers = {"Authorization": f"Bearer {student_token}"}

        pub_row = await fetch_one(
            "SELECT video_id FROM video_learning_publication WHERE rag_status='ready' ORDER BY id DESC LIMIT 1"
        )
        assert pub_row is not None
        target_video_id = int(pub_row["video_id"])

        pub_full = await get_video_publication(target_video_id)
        assert pub_full is not None
        artifact = _read_verified_artifact(SourceAssetStore(), pub_full)
        windows = extract_source_windows(artifact)
        assert len(windows) >= 2
        expected_times_by_win = {
            w.id: (
                round(artifact.transcript.segments[w.evidence_segment_ids[0]].start * 1000),
                round(artifact.transcript.segments[w.evidence_segment_ids[-1]].end * 1000),
            )
            for w in windows
        }

        v1_q_row = await fetch_one(
            "SELECT q.id FROM video_learning_exercise e JOIN question q ON q.bank_id=e.bank_id LIMIT 1"
        )
        assert v1_q_row is not None
        v1_question_id = int(v1_q_row["id"])

        app = _build_test_app()
        app.dependency_overrides[get_v2_agents] = _make_stub_agents

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # Slice 5 auth guards: unauthenticated -> 401, student -> 403
            resp_401 = await client.post(
                f"/api/admin/video-knowledge/videos/{target_video_id}/exercises/v2/generate",
                json={"count": 4, "seed": 7},
            )
            assert resp_401.status_code == 401

            resp_403 = await client.post(
                f"/api/admin/video-knowledge/videos/{target_video_id}/exercises/v2/generate",
                json={"count": 4, "seed": 7},
                headers=student_headers,
            )
            assert resp_403.status_code == 403

            # Trigger V2 generation as admin -> 202
            resp_gen = await client.post(
                f"/api/admin/video-knowledge/videos/{target_video_id}/exercises/v2/generate",
                json={"count": 4, "seed": 7},
                headers=admin_headers,
            )
            assert resp_gen.status_code == 202
            gen_body = resp_gen.json()
            assert gen_body["code"] == 0
            gen_data = gen_body["data"]
            created_run_id = gen_data["run_id"]
            assert [s["bloom_level"] for s in gen_data["planned_slots"]] == [
                "remember",
                "understand",
                "apply",
                "analyze",
            ]

            # Poll GET until completed (timeout 60s)
            deadline = time.monotonic() + 60.0
            run_data: dict | None = None
            while time.monotonic() < deadline:
                resp_poll = await client.get(
                    f"/api/admin/video-knowledge/videos/{target_video_id}/exercises/v2/runs/{created_run_id}",
                    headers=admin_headers,
                )
                assert resp_poll.status_code == 200
                run_data = resp_poll.json()["data"]
                if run_data["status"] != "running":
                    break
                await asyncio.sleep(0.5)

            assert run_data is not None and run_data["status"] == "completed"
            assert run_data["funnel"] == {
                "planned_slots": 4,
                "accepted_slots": 3,
                "eliminated_slots": 1,
                "attempts_total": 10,
                "first_pass_accepted": 0,
                "repairs": 5,
                "window_switches": 1,
                "rejections_by_stage": {"critic": 7},
            }

            # Verify 3 persisted auto_verified questions and deterministic SourceWindow timestamps
            questions = run_data["questions"]
            assert len(questions) == 3
            for q in questions:
                assert q["review_status"] == "auto_verified"
                win_start_ms, win_end_ms = expected_times_by_win[q["source_window_id"]]
                assert q["start_ms"] == win_start_ms
                assert q["end_ms"] == win_end_ms
                assert q["evidence_quote"]
                distractors = [o for o in q["options"] if o["label"] != q["answer"]]
                assert len(distractors) == 3
                assert all(
                    d.get("misconception_type") and d.get("misconception_label") and d.get("remediation_hint")
                    for d in distractors
                )

            # Verify analyze slot trajectory in audit trail
            analyze_slot = next(s for s in run_data["slots"] if s["bloom_level"] == "analyze")
            assert analyze_slot["status"] == "eliminated"
            assert len(analyze_slot["attempts"]) == 4
            last_attempt = analyze_slot["attempts"][-1]
            assert last_attempt["decision"] == "rejected"
            assert last_attempt["reject_stage"] == "critic"
            assert last_attempt["critic_scores"]["faithfulness"] == 3

            audit_rows = await fetch_all(
                "SELECT pipeline_variant, reject_stage, attempt_no FROM exercise_generation_audit "
                "WHERE video_id=%s AND run_id=%s",
                (target_video_id, created_run_id),
            )
            assert len(audit_rows) == 10
            assert all(r["pipeline_variant"] == "v2_dual_verify" for r in audit_rows)

            # Slice 6: Teacher review state machine (200 / idempotent 200 / 409 / 403 / 404)
            q1_id = int(questions[0]["question_id"])
            q2_id = int(questions[1]["question_id"])

            r_approve = await client.patch(
                f"/api/admin/video-knowledge/exercises/{q1_id}/review",
                json={"review_status": "teacher_approved"},
                headers=admin_headers,
            )
            assert r_approve.status_code == 200
            assert r_approve.json()["data"]["review_status"] == "teacher_approved"

            r_idem = await client.patch(
                f"/api/admin/video-knowledge/exercises/{q1_id}/review",
                json={"review_status": "teacher_approved"},
                headers=admin_headers,
            )
            assert r_idem.status_code == 200
            assert r_idem.json()["data"]["review_status"] == "teacher_approved"

            r_conflict = await client.patch(
                f"/api/admin/video-knowledge/exercises/{q1_id}/review",
                json={"review_status": "teacher_rejected"},
                headers=admin_headers,
            )
            assert r_conflict.status_code == 409

            r_student_patch = await client.patch(
                f"/api/admin/video-knowledge/exercises/{q2_id}/review",
                json={"review_status": "teacher_approved"},
                headers=student_headers,
            )
            assert r_student_patch.status_code == 403

            r_after = await client.get(
                f"/api/admin/video-knowledge/videos/{target_video_id}/exercises/v2/runs/{created_run_id}",
                headers=admin_headers,
            )
            assert r_after.status_code == 200
            by_qid = {int(item["question_id"]): item for item in r_after.json()["data"]["questions"]}
            assert by_qid[q1_id]["review_status"] == "teacher_approved"
            assert by_qid[q2_id]["review_status"] == "auto_verified"

            pub_q1 = await fetch_one(
                "SELECT review_status, published_at FROM quiz_question_publication WHERE question_id=%s",
                (q1_id,),
            )
            assert pub_q1 is not None and pub_q1["review_status"] == "PUBLISHED"
            assert pub_q1["published_at"] is not None

            # Non-V2 (v1) question returns 404
            r_v1_404 = await client.patch(
                f"/api/admin/video-knowledge/exercises/{v1_question_id}/review",
                json={"review_status": "teacher_approved"},
                headers=admin_headers,
            )
            assert r_v1_404.status_code == 404
    finally:
        if created_run_id and target_video_id:
            await _cleanup_v2_run(target_video_id, created_run_id)
        close_minio()
        await close_mysql()


@pytest.mark.asyncio
async def test_vm_v2_background_run_failure_converges_to_failed_with_zero_partial_rows() -> None:
    """D2 failure safety: boundary agent failure yields status='failed' and DB duplicate rolls back audit."""
    from uuid import uuid4
    from app.domains.video_learning.bloom_schemas import AttemptAction, AttemptDecision, SlotAttempt, SlotOutcome
    from app.domains.video_learning.exercise_pipeline import ground_draft_question
    from app.domains.video_learning.exercises import persist_v2_run

    await init_mysql()
    init_minio()
    failed_run_id: str | None = None
    tx_run_id: str | None = None
    target_video_id: int | None = None

    try:
        await _apply_migration_002()
        admin_row = await fetch_one(
            "SELECT u.id FROM sys_user u JOIN sys_user_auth a ON a.user_id=u.id "
            "WHERE u.yn=1 AND a.role_code='admin' ORDER BY u.id LIMIT 1"
        )
        pub_row = await fetch_one(
            "SELECT video_id FROM video_learning_publication WHERE rag_status='ready' ORDER BY id DESC LIMIT 1"
        )
        assert admin_row is not None and pub_row is not None
        target_video_id = int(pub_row["video_id"])
        admin_id = int(admin_row["id"])
        admin_token, _ = create_access_token(admin_id, UserRole.ADMIN)
        admin_headers = {"Authorization": f"Bearer {admin_token}"}

        # 1) Dependency boundary failure converges background run to status='failed' with 0 audit rows
        app = _build_test_app()
        app.dependency_overrides[get_v2_agents] = lambda: None

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            resp_gen = await client.post(
                f"/api/admin/video-knowledge/videos/{target_video_id}/exercises/v2/generate",
                json={"count": 4, "seed": 11},
                headers=admin_headers,
            )
            assert resp_gen.status_code == 202
            failed_run_id = resp_gen.json()["data"]["run_id"]

            deadline = time.monotonic() + 30.0
            run_data: dict | None = None
            while time.monotonic() < deadline:
                resp_poll = await client.get(
                    f"/api/admin/video-knowledge/videos/{target_video_id}/exercises/v2/runs/{failed_run_id}",
                    headers=admin_headers,
                )
                assert resp_poll.status_code == 200
                run_data = resp_poll.json()["data"]
                if run_data["status"] != "running":
                    break
                await asyncio.sleep(0.2)

            assert run_data is not None
            assert run_data["status"] == "failed"
            assert run_data["error"]
            assert run_data["questions"] == []
            assert run_data["slots"] == []

        leftover_audits = await fetch_all(
            "SELECT id FROM exercise_generation_audit WHERE video_id=%s AND run_id=%s",
            (target_video_id, failed_run_id),
        )
        assert leftover_audits == []

        # 2) Real MySQL IntegrityError mid-persist_v2_run rolls back earlier audit inserts atomically
        pub_full = await get_video_publication(target_video_id)
        assert pub_full is not None
        artifact = _read_verified_artifact(SourceAssetStore(), pub_full)
        windows = extract_source_windows(artifact)
        stub_agents = _make_stub_agents()
        draft = await stub_agents.generator.generate(
            GenerationRequest(bloom_level=BloomLevel.REMEMBER, window=windows[0])
        )
        grounded = ground_draft_question(draft, windows, artifact)
        critic_v = CriticVerdict(
            faithfulness=5,
            uniqueness=5,
            bloom_alignment=5,
            predicted_bloom=BloomLevel.REMEMBER,
            fix_instructions=[],
        )
        outcome = SlotOutcome(
            slot_index=0,
            bloom_level=BloomLevel.REMEMBER,
            status="accepted",
            question=grounded,
            attempts=[
                SlotAttempt(
                    attempt_no=1,
                    action=AttemptAction.INITIAL,
                    source_window_id=windows[0].id,
                    decision=AttemptDecision.ACCEPTED,
                    critic=critic_v,
                    candidate=grounded.model_dump(mode="json"),
                )
            ],
        )
        tx_run_id = uuid4().hex
        await persist_v2_run(
            run_id=tx_run_id,
            video_id=target_video_id,
            artifact=artifact,
            outcomes=[outcome],
            seed=1,
            generator_model="stub-tx-test",
            created_by=admin_id,
        )
        with pytest.raises(Exception):
            await persist_v2_run(
                run_id=tx_run_id,
                video_id=target_video_id,
                artifact=artifact,
                outcomes=[outcome],
                seed=1,
                generator_model="stub-tx-test",
                created_by=admin_id,
            )
        audit_after_rollback = await fetch_all(
            "SELECT id FROM exercise_generation_audit WHERE video_id=%s AND run_id=%s",
            (target_video_id, tx_run_id),
        )
        assert len(audit_after_rollback) == 1
    finally:
        if failed_run_id and target_video_id:
            await _cleanup_v2_run(target_video_id, failed_run_id)
        if tx_run_id and target_video_id:
            await _cleanup_v2_run(target_video_id, tx_run_id)
        close_minio()
        await close_mysql()
