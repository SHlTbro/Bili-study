"""Real-VM integration tests for T10 O(1) diagnosis, variant pool reuse, and graceful fallback."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient
import pytest

from app.auth.schemas import UserRole
from app.auth.service import create_access_token
from app.common.exceptions import AppException
from app.config import settings
from app.database import close_mysql, fetch_all, fetch_one, init_mysql, transaction
from app.domains.video_learning.bloom_schemas import (
    DisplayedOption,
    MisconceptionType,
    SolverAnswer,
    SolverRequest,
)
from app.domains.video_learning.diagnosis import (
    VariantAgents,
    VariantDraft,
    VariantGenerationRequest,
    get_variant_agents,
)
from app.interactive.quiz.router import router as quiz_router


def _build_test_app() -> FastAPI:
    app = FastAPI()

    @app.exception_handler(AppException)
    async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
        detail = exc.detail if settings.DEBUG else None
        return JSONResponse(
            status_code=exc.http_status,
            content={"code": exc.code, "message": exc.message, "data": detail},
        )

    app.include_router(quiz_router, prefix="/api/interactive/quiz")
    return app


def _student_headers(user_id: int = 1) -> dict[str, str]:
    token, _ = create_access_token(user_id=user_id, role=UserRole.STUDENT)
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
async def seeded_v2_bank():
    """Seed one enrolled course V2 bank with PUBLISHED, DRAFT, REJECTED, and backup questions."""
    await init_mysql()
    tag = uuid4().hex[:10]
    created: dict[str, Any] = {
        "bank_id": None,
        "question_ids": [],
        "user_ids": [1, 1004],
        "temp_user_id": None,
        "kp_code": f"vk_t10_kp_{tag}",
        "other_kp_code": f"vk_t10_other_{tag}",
    }
    try:
        enroll = await fetch_one(
            """
            SELECT scr.user_id, ccc.id AS course_id, s.institution_id, sc.series_id,
                   scs.id AS session_id, sv.id AS video_id
            FROM student_cohort_rel scr
            JOIN series_cohort sc ON sc.id = scr.cohort_id
            JOIN series s ON s.id = sc.series_id
            JOIN series_cohort_course ccc ON ccc.cohort_id = sc.id
            JOIN series_cohort_session scs ON scs.series_cohort_course_id = ccc.id
            JOIN session_asset sa ON sa.session_id = scs.id
            JOIN session_video sv ON sv.asset_id = sa.id
            WHERE scr.user_id = 1 AND scr.enroll_status = 'active'
            ORDER BY sv.id ASC
            LIMIT 1
            """
        )
        assert enroll is not None, "Expected active enrollment with session_video for user000001"
        course_id = int(enroll["course_id"])
        video_id = int(enroll["video_id"])
        session_id = int(enroll["session_id"])
        series_id = int(enroll["series_id"])

        cat = await fetch_one("SELECT id FROM dim_course_category WHERE yn=1 ORDER BY id LIMIT 1")
        qtype = await fetch_one("SELECT id FROM dim_question_type WHERE type_code='single_choice' LIMIT 1")
        assert cat is not None and qtype is not None

        pub = await fetch_one(
            "SELECT artifact_sha256 FROM video_learning_publication WHERE video_id=%s AND rag_status='ready' ORDER BY id DESC LIMIT 1",
            (video_id,),
        )
        artifact_sha = (pub["artifact_sha256"] if pub else None) or ("a" * 64)

        distractors = {
            "B": {
                "misconception_type": MisconceptionType.CONDITION_OMISSION.value,
                "misconception_label": "忽略前置约束条件",
                "remediation_hint": "请回看视频中反复强调的边界条件判断。",
            },
            "C": {
                "misconception_type": MisconceptionType.CAUSAL_REVERSAL.value,
                "misconception_label": "因果先后顺序颠倒",
                "remediation_hint": "先验证条件成立再执行状态转移，不可倒置。",
            },
            "D": {
                "misconception_type": MisconceptionType.OVERGENERALIZATION.value,
                "misconception_label": "局部特例过度推广",
                "remediation_hint": "该性质仅在离散整数幂成立，不可随意泛化。",
            },
        }
        options = [
            {"label": "A", "content": "利用位运算或核心约束条件进行准确判定"},
            {"label": "B", "content": "忽略输入非正整数约束直接做位与"},
            {"label": "C", "content": "先返回结果再补做输入范围校验"},
            {"label": "D", "content": "对任意实数直接套用同一判别公式"},
        ]

        async with transaction() as (_, cur):
            await cur.execute(
                "INSERT INTO question_bank (institution_id, category_id, bank_code, bank_name, yn, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, 1, NOW(), NOW())",
                (int(enroll["institution_id"]), int(cat["id"]), f"t10_bank_{tag}", f"T10测试题库_{tag}"),
            )
            bank_id = int(cur.lastrowid)
            created["bank_id"] = bank_id

            async def _insert_q(
                code_suffix: str,
                stem: str,
                bloom: str,
                pub_status: str,
                meta_status: str,
                kp_code: str,
                start_ms: int = 15000,
                end_ms: int = 42000,
            ) -> int:
                q_code = f"t10_{tag}_{code_suffix}"
                await cur.execute(
                    "INSERT INTO question (bank_id, question_code, question_type_id, stem, options_json, answer_text, analysis_text, yn, created_at, updated_at) "
                    "VALUES (%s, %s, %s, %s, %s, 'A', %s, 1, NOW(), NOW())",
                    (
                        bank_id,
                        q_code,
                        int(qtype["id"]),
                        stem,
                        json.dumps(options, ensure_ascii=False),
                        "标准解析：A 正确保留了核心前提条件。",
                    ),
                )
                qid = int(cur.lastrowid)
                created["question_ids"].append(qid)
                await cur.execute(
                    "INSERT INTO quiz_question_publication "
                    "(question_id, course_id, question_version, subject_code, difficulty, source, review_status, published_at, content_authorization_ref, created_at, updated_at) "
                    "VALUES (%s, %s, %s, 'video_topics', %s, 'video_generated_v2', %s, NOW(), 'T10 test', NOW(), NOW())",
                    (qid, course_id, f"ver_{tag}", bloom, pub_status),
                )
                await cur.execute(
                    "INSERT INTO quiz_question_kp (question_id, knowledge_code) VALUES (%s, %s)",
                    (qid, kp_code),
                )
                await cur.execute(
                    "INSERT INTO question_bloom_meta "
                    "(question_id, video_id, artifact_sha256, bloom_level, source_window_id, node_id, start_ms, end_ms, "
                    "evidence_quote, distractor_misconceptions_json, critic_scores_json, blind_solver_passed, generator_model, review_status) "
                    "VALUES (%s, %s, %s, %s, 0, 'node_t10', %s, %s, %s, %s, %s, 1, 'test-model', %s)",
                    (
                        qid,
                        video_id,
                        artifact_sha,
                        bloom,
                        start_ms,
                        end_ms,
                        "课程原片逐字证据：判断 2 的幂必须先确保 n 大于零再校验位与为零。",
                        json.dumps(distractors, ensure_ascii=False),
                        json.dumps({"faithfulness": 5, "uniqueness": 5, "bloom_alignment": 5}),
                        meta_status,
                    ),
                )
                return qid

            published_qid = await _insert_q(
                "pub",
                f"[{tag}] 判断一个整数是否为 2 的幂时，为何必须先排除非正数？",
                "understand",
                "PUBLISHED",
                "teacher_approved",
                created["kp_code"],
            )
            draft_qid = await _insert_q(
                "draft",
                f"[{tag}] 草稿题不应被学生端查询或判分",
                "apply",
                "DRAFT",
                "auto_verified",
                created["kp_code"],
            )
            rejected_qid = await _insert_q(
                "rej",
                f"[{tag}] 已驳回题不应被学生端查询或判分",
                "analyze",
                "REJECTED",
                "teacher_rejected",
                created["kp_code"],
            )
            backup_kp_qid = await _insert_q(
                "backup_kp",
                f"[{tag}] 同知识点备用题：当输入为负数时按位与会出现什么现象？",
                "apply",
                "PUBLISHED",
                "teacher_approved",
                created["kp_code"],
                start_ms=45000,
                end_ms=70000,
            )

            await cur.execute(
                "INSERT INTO sys_user (account, username, nickname, yn, status, created_at, updated_at) "
                "VALUES (%s, %s, 'T10未报名学生', 1, 1, NOW(), NOW())",
                (f"t10_un_{tag}", f"t10_un_{tag}"),
            )
            created["temp_user_id"] = int(cur.lastrowid)
            await cur.execute(
                "INSERT INTO sys_user_auth (user_id, password_hash, role_code, created_at, updated_at) "
                "VALUES (%s, 'disabled-test-hash', %s, NOW(), NOW())",
                (created["temp_user_id"], UserRole.STUDENT.value),
            )

        created.update(
            {
                "published_qid": published_qid,
                "draft_qid": draft_qid,
                "rejected_qid": rejected_qid,
                "backup_kp_qid": backup_kp_qid,
                "course_id": course_id,
                "video_id": video_id,
                "session_id": session_id,
                "series_id": series_id,
                "distractors": distractors,
            }
        )
        yield created
    finally:
        if created["question_ids"]:
            placeholders = ",".join(["%s"] * len(created["question_ids"]))
            qids = tuple(created["question_ids"])
            async with transaction() as (_, cur):
                await cur.execute(
                    f"DELETE FROM variant_question_attempt WHERE variant_id IN (SELECT id FROM variant_question_pool WHERE base_question_id IN ({placeholders}))",
                    qids,
                )
                await cur.execute(f"DELETE FROM variant_question_pool WHERE base_question_id IN ({placeholders})", qids)
                await cur.execute(f"DELETE FROM quiz_attempt_diagnosis WHERE question_id IN ({placeholders})", qids)
                await cur.execute(f"DELETE FROM quiz_wrong_book WHERE question_id IN ({placeholders})", qids)
                await cur.execute(f"DELETE FROM question_bloom_meta WHERE question_id IN ({placeholders})", qids)
                await cur.execute(f"DELETE FROM quiz_question_kp WHERE question_id IN ({placeholders})", qids)
                await cur.execute(f"DELETE FROM quiz_question_publication WHERE question_id IN ({placeholders})", qids)
                await cur.execute(f"DELETE FROM question WHERE id IN ({placeholders})", qids)
        if created["bank_id"] is not None:
            async with transaction() as (_, cur):
                await cur.execute("DELETE FROM question_bank WHERE id=%s", (created["bank_id"],))
        if created["temp_user_id"] is not None:
            async with transaction() as (_, cur):
                await cur.execute("DELETE FROM sys_user_auth WHERE user_id=%s", (created["temp_user_id"],))
                await cur.execute("DELETE FROM sys_user WHERE id=%s", (created["temp_user_id"],))
        await close_mysql()


@pytest.mark.asyncio
async def test_bloom_questions_blocks_draft_and_rejected_leakage(seeded_v2_bank):
    app = _build_test_app()
    headers = _student_headers(1)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get(
            f"/api/interactive/quiz/bloom/questions?video_id={seeded_v2_bank['video_id']}&page_size=50",
            headers=headers,
        )
        assert resp.status_code == 200
        body = resp.json()
        qids = {item["question_id"] for item in body["items"]}
        assert seeded_v2_bank["published_qid"] in qids
        assert seeded_v2_bank["draft_qid"] not in qids
        assert seeded_v2_bank["rejected_qid"] not in qids

        # Must not leak answers, analysis, or distractor misconceptions in listing
        raw_text = json.dumps(body, ensure_ascii=False)
        assert "忽略前置约束条件" not in raw_text
        assert "标准解析" not in raw_text
        for item in body["items"]:
            assert "answer" not in item
            assert "correct_option" not in item

        for forbidden_qid in (seeded_v2_bank["draft_qid"], seeded_v2_bank["rejected_qid"]):
            attempt_resp = await client.post(
                "/api/interactive/quiz/bloom/attempts",
                headers=headers,
                json={"question_id": forbidden_qid, "selected_option": "B"},
            )
            assert attempt_resp.status_code in (403, 404)


@pytest.mark.asyncio
async def test_o1_misconception_diagnosis_under_30ms_zero_llm_and_wrong_book(seeded_v2_bank):
    app = _build_test_app()
    headers = _student_headers(1)
    qid = seeded_v2_bank["published_qid"]

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Warm up route/connection once before timing O(1) options B/C/D
        warm = await client.get(
            f"/api/interactive/quiz/bloom/questions?video_id={seeded_v2_bank['video_id']}",
            headers=headers,
        )
        assert warm.status_code == 200

        expected = {
            "B": (MisconceptionType.CONDITION_OMISSION.value, "忽略前置约束条件"),
            "C": (MisconceptionType.CAUSAL_REVERSAL.value, "因果先后顺序颠倒"),
            "D": (MisconceptionType.OVERGENERALIZATION.value, "局部特例过度推广"),
        }
        for opt, (exp_type, exp_label) in expected.items():
            t0 = time.perf_counter()
            resp = await client.post(
                "/api/interactive/quiz/bloom/attempts",
                headers=headers,
                json={"question_id": qid, "selected_option": opt},
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200
            data = resp.json()
            assert data["is_correct"] is False
            assert data["selected_option"] == opt
            assert data["correct_option"] == "A"
            assert data["misconception_type"] == exp_type
            assert data["misconception_label"] == exp_label
            assert data["remediation_hint"]
            assert data["remediation_path"] is None
            assert data["added_to_wrong_book"] is True
            assert data["latency_ms"] < 30.0
            assert data["video_jump"]["video_id"] == seeded_v2_bank["video_id"]
            assert data["video_jump"]["session_id"] == seeded_v2_bank["session_id"]
            assert data["video_jump"]["series_id"] == seeded_v2_bank["series_id"]
            assert data["video_jump"]["start_ms"] == 15000
            assert data["video_jump"]["end_ms"] == 42000
            assert data["video_jump"]["start_seconds"] == pytest.approx(15.0)
            assert "课程原片逐字证据" in data["video_jump"]["evidence_quote"]
            print(f"[O(1) Diagnosis opt={opt}] server_latency_ms={data['latency_ms']:.2f}, http_rtt_ms={elapsed_ms:.2f}")

        # Verify persistence in quiz_attempt_diagnosis and quiz_wrong_book
        diag_rows = await fetch_all(
            "SELECT selected_option, is_correct, misconception_type FROM quiz_attempt_diagnosis WHERE user_id=1 AND question_id=%s ORDER BY id ASC",
            (qid,),
        )
        assert len(diag_rows) == 3
        wb = await fetch_one(
            "SELECT wrong_count, status FROM quiz_wrong_book WHERE user_id=1 AND question_id=%s",
            (qid,),
        )
        assert wb is not None
        assert int(wb["wrong_count"]) >= 3
        assert wb["status"] == "ACTIVE"

        # Correct answer path
        ok_resp = await client.post(
            "/api/interactive/quiz/bloom/attempts",
            headers=headers,
            json={"question_id": qid, "selected_option": "A"},
        )
        assert ok_resp.status_code == 200
        ok_data = ok_resp.json()
        assert ok_data["is_correct"] is True
        assert ok_data["misconception_type"] is None
        assert ok_data["remediation_path"] is None


class _StubVariantGenerator:
    def __init__(self, drafts: list[VariantDraft], *, delay: float = 0.0, exc: Exception | None = None):
        self._drafts = list(drafts)
        self._delay = delay
        self._exc = exc
        self.calls = 0

    async def generate(self, req: VariantGenerationRequest) -> VariantDraft:
        idx = min(self.calls, len(self._drafts) - 1) if self._drafts else 0
        self.calls += 1
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._exc is not None:
            raise self._exc
        return self._drafts[idx]


class _StubSolver:
    def __init__(self, correct_contents: set[str], *, wrong: bool = False):
        self._correct = correct_contents
        self._wrong = wrong
        self.calls = 0

    async def solve(self, req: SolverRequest) -> SolverAnswer:
        self.calls += 1
        chosen = next(opt.label for opt in req.options if (opt.content not in self._correct) == self._wrong)
        return SolverAnswer(predicted_label=chosen, confidence=0.95, cue="stub solver")


@pytest.mark.asyncio
async def test_variant_generation_and_pool_reuse_under_30ms(seeded_v2_bank):
    fresh_draft = VariantDraft(
        stem="工程代码对某传感器采样计数做位与校验之前，为何要显式拦截零值与负数输入？",
        options=[
            DisplayedOption(label="A", content="保证采样值严格落在正整数域内以维持幂次等价性"),
            DisplayedOption(label="B", content="可以跳过边界校验直接让硬件自行修正负数"),
            DisplayedOption(label="C", content="先把输出上报再根据结果反推输入正负性"),
            DisplayedOption(label="D", content="所有浮点与负整数都天然满足相同位模式"),
        ],
        answer="A",
        analysis="仅正整数才满足 x & (x - 1) == 0 与 2 的整数次幂的等价关系。",
    )
    gen = _StubVariantGenerator([fresh_draft])
    solver = _StubSolver({fresh_draft.options[0].content})
    app = _build_test_app()
    app.dependency_overrides[get_variant_agents] = lambda: VariantAgents(
        generator=gen,
        solver=solver,
        timeout_sec=5.0,
    )

    h1 = _student_headers(1)
    h2 = _student_headers(1004)
    qid = seeded_v2_bank["published_qid"]

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        d1 = (
            await client.post(
                "/api/interactive/quiz/bloom/attempts",
                headers=h1,
                json={"question_id": qid, "selected_option": "B"},
            )
        ).json()
        diag_id_1 = d1["diagnosis_id"]

        # First generation -> Blind Solver pass -> Jaccard < 0.45 -> persisted to pool
        v1_resp = await client.post(
            f"/api/interactive/quiz/diagnosis/{diag_id_1}/variant",
            headers=h1,
        )
        assert v1_resp.status_code == 200
        v1 = v1_resp.json()
        assert v1["from_pool"] is False
        assert v1["fallback"] is False
        assert v1["jaccard_similarity"] is not None
        assert v1["jaccard_similarity"] < 0.45
        assert v1["variant"]["base_question_id"] == qid
        assert v1["variant"]["target_misconception_type"] == MisconceptionType.CONDITION_OMISSION.value
        assert "answer" not in v1["variant"]
        assert "analysis" not in v1["variant"]
        assert gen.calls == 1
        assert solver.calls == 1
        variant_id = v1["variant"]["variant_id"]

        pool_row = await fetch_one("SELECT * FROM variant_question_pool WHERE id=%s", (variant_id,))
        assert pool_row is not None
        assert pool_row["status"] == "active"
        assert int(pool_row["start_ms"]) == 15000

        # Cross-user authorization check: student 2 cannot use student 1's diagnosis_id
        forbid = await client.post(
            f"/api/interactive/quiz/diagnosis/{diag_id_1}/variant",
            headers=h2,
        )
        assert forbid.status_code == 404

        # Student 2 triggers same misconception on same question -> hits pool < 30ms with 0 LLM calls
        d2 = (
            await client.post(
                "/api/interactive/quiz/bloom/attempts",
                headers=h2,
                json={"question_id": qid, "selected_option": "B"},
            )
        ).json()
        t0 = time.perf_counter()
        v2_resp = await client.post(
            f"/api/interactive/quiz/diagnosis/{d2['diagnosis_id']}/variant",
            headers=h2,
        )
        http_ms = (time.perf_counter() - t0) * 1000.0
        assert v2_resp.status_code == 200
        v2 = v2_resp.json()
        assert v2["from_pool"] is True
        assert v2["fallback"] is False
        assert v2["variant"]["variant_id"] == variant_id
        assert v2["latency_ms"] < 30.0
        assert gen.calls == 1
        assert solver.calls == 1
        print(f"[Pool Hit] server_latency_ms={v2['latency_ms']:.2f}, http_rtt_ms={http_ms:.2f}")

        # Correct attempt cannot request a misconception variant
        ok_diag = (
            await client.post(
                "/api/interactive/quiz/bloom/attempts",
                headers=h1,
                json={"question_id": qid, "selected_option": "A"},
            )
        ).json()
        bad_req = await client.post(
            f"/api/interactive/quiz/diagnosis/{ok_diag['diagnosis_id']}/variant",
            headers=h1,
        )
        assert bad_req.status_code in (400, 409)


@pytest.mark.asyncio
async def test_variant_attempt_dedup_and_graceful_fallback(seeded_v2_bank):
    draft_1 = VariantDraft(
        stem="某同学在检测数组长度是否为二的整数次幂时直接用位与判断，为何传入零会得到错误结论？",
        options=[
            DisplayedOption(label="A", content="零减一产生全一掩码且与零相与仍为零从而误判"),
            DisplayedOption(label="B", content="系统会在位运算前自动将零转换为正整数一"),
            DisplayedOption(label="C", content="必须先输出布尔结果然后再做数值正负判定"),
            DisplayedOption(label="D", content="所有非正数都会在运算过程中直接抛出溢出"),
        ],
        answer="A",
        analysis="0 & (-1) 恒为 0，必须先过滤 n > 0。",
    )
    draft_2 = VariantDraft(
        stem="在嵌入式内存对齐检查场景中，要求块大小必须满足正整数的二次幂，前置条件校验缺失会导致什么问题？",
        options=[
            DisplayedOption(label="A", content="零字节块通过按位与测试进而引发后续分配越界"),
            DisplayedOption(label="B", content="只要硬件支持双字节对齐就能自动屏蔽零值"),
            DisplayedOption(label="C", content="先完成内存映射再去判断块大小是否为正整数"),
            DisplayedOption(label="D", content="负数块大小会被内核统一当成最大容量处理"),
        ],
        answer="A",
        analysis="缺少正数前置约束时，0 也会通过 n & (n - 1) == 0 校验。",
    )

    gen = _StubVariantGenerator([draft_1, draft_2])
    solver = _StubSolver({draft_1.options[0].content, draft_2.options[0].content})
    app = _build_test_app()
    app.dependency_overrides[get_variant_agents] = lambda: VariantAgents(
        generator=gen,
        solver=solver,
        timeout_sec=5.0,
    )

    h1 = _student_headers(1)
    qid = seeded_v2_bank["published_qid"]

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        d1 = (
            await client.post(
                "/api/interactive/quiz/bloom/attempts",
                headers=h1,
                json={"question_id": qid, "selected_option": "B"},
            )
        ).json()
        diag_id = d1["diagnosis_id"]

        v1 = (
            await client.post(
                f"/api/interactive/quiz/diagnosis/{diag_id}/variant",
                headers=h1,
            )
        ).json()
        vid_1 = v1["variant"]["variant_id"]

        # Submit variant attempt (wrong first, then same student should not receive vid_1 again)
        att_resp = await client.post(
            f"/api/interactive/quiz/variants/{vid_1}/attempts",
            headers=h1,
            json={"selected_option": "B", "diagnosis_id": diag_id},
        )
        assert att_resp.status_code == 200
        att = att_resp.json()
        assert att["variant_id"] == vid_1
        assert att["is_correct"] is False
        assert att["correct_option"] == "A"
        assert "0 & (-1)" in att["analysis_text"]

        # Same student requests variant again -> vid_1 excluded -> generates draft_2
        v2 = (
            await client.post(
                f"/api/interactive/quiz/diagnosis/{diag_id}/variant",
                headers=h1,
            )
        ).json()
        assert v2["from_pool"] is False
        assert v2["fallback"] is False
        vid_2 = v2["variant"]["variant_id"]
        assert vid_2 != vid_1

        # Submit vid_2 so student 1 has exhausted active pool for (qid, condition_omission)
        att2 = (
            await client.post(
                f"/api/interactive/quiz/variants/{vid_2}/attempts",
                headers=h1,
                json={"selected_option": "A", "diagnosis_id": diag_id},
            )
        ).json()
        assert att2["is_correct"] is True

        # 1) Timeout graceful fallback -> HTTP 200, fallback=True, backup_question from same kp_code
        app.dependency_overrides[get_variant_agents] = lambda: VariantAgents(
            generator=_StubVariantGenerator([draft_2], delay=0.5),
            solver=solver,
            timeout_sec=0.05,
        )
        fb_timeout = await client.post(
            f"/api/interactive/quiz/diagnosis/{diag_id}/variant",
            headers=h1,
        )
        assert fb_timeout.status_code == 200
        fb_t = fb_timeout.json()
        assert fb_t["fallback"] is True
        assert fb_t["fallback_reason"] == "timeout"
        assert fb_t["variant"] is None
        assert fb_t["backup_question"] is not None
        assert fb_t["backup_question"]["question_id"] == seeded_v2_bank["backup_kp_qid"]
        assert fb_t["backup_question"]["is_v2"] is True
        assert fb_t["backup_question"]["custom_code"] is not None

        # 2) Jaccard paraphrase attack graceful fallback -> does NOT pollute variant_question_pool
        before_count = (
            await fetch_one(
                "SELECT COUNT(*) AS c FROM variant_question_pool WHERE base_question_id=%s",
                (qid,),
            )
        )["c"]
        paraphrase_draft = VariantDraft(
            stem=f"[{seeded_v2_bank['kp_code'].split('_')[-1]}] 判断一个整数是否为 2 的幂时，为何必须先排除非正数呢？",
            options=draft_2.options,
            answer="A",
            analysis="复读测试解析文本必须满足长度不少于八个字的要求。",
        )
        app.dependency_overrides[get_variant_agents] = lambda: VariantAgents(
            generator=_StubVariantGenerator([paraphrase_draft]),
            solver=solver,
            timeout_sec=5.0,
        )
        fb_jaccard = await client.post(
            f"/api/interactive/quiz/diagnosis/{diag_id}/variant",
            headers=h1,
        )
        assert fb_jaccard.status_code == 200
        fb_j = fb_jaccard.json()
        assert fb_j["fallback"] is True
        assert fb_j["fallback_reason"] == "jaccard_too_high"
        assert fb_j["jaccard_similarity"] >= 0.45
        after_count = (
            await fetch_one(
                "SELECT COUNT(*) AS c FROM variant_question_pool WHERE base_question_id=%s",
                (qid,),
            )
        )["c"]
        assert after_count == before_count

        # 3) Blind solver rejection graceful fallback
        app.dependency_overrides[get_variant_agents] = lambda: VariantAgents(
            generator=_StubVariantGenerator([draft_2]),
            solver=_StubSolver({draft_2.options[0].content}, wrong=True),
            timeout_sec=5.0,
        )
        fb_solver = await client.post(
            f"/api/interactive/quiz/diagnosis/{diag_id}/variant",
            headers=h1,
        )
        assert fb_solver.status_code == 200
        assert fb_solver.json()["fallback"] is True
        assert fb_solver.json()["fallback_reason"] == "blind_solver_failed"

        # 4) Unenrolled student cannot access course-scoped questions or submit variants
        unenrolled_headers = _student_headers(seeded_v2_bank["temp_user_id"])
        list_unauth = await client.get(
            f"/api/interactive/quiz/bloom/questions?video_id={seeded_v2_bank['video_id']}",
            headers=unenrolled_headers,
        )
        assert list_unauth.status_code == 200
        assert all(item["question_id"] != qid for item in list_unauth.json()["items"])
        var_unauth = await client.post(
            f"/api/interactive/quiz/variants/{vid_1}/attempts",
            headers=unenrolled_headers,
            json={"selected_option": "A"},
        )
        assert var_unauth.status_code == 404
