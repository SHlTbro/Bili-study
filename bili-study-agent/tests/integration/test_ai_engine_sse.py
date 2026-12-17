"""Real-VM integration tests for T07 (192.168.85.101 Redis + MySQL + Neo4j, mock only at LLM HTTP boundary)."""
from __future__ import annotations

import json
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import redis.asyncio as aioredis
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from httpx import ASGITransport, AsyncClient

from app.ai_engine.graph import EduTutorEngine
from app.ai_engine.harness import EduHarness, ScopeGuard
from app.ai_engine.retrievers import MultiSourceRetriever
from app.ai_engine.socratic_skill import SocraticSkill
from app.auth.schemas import UserRole
from app.auth.service import create_access_token
from app.chat.router import get_ai_engine_v2, router as chat_router
from app.common.exceptions import AppException
from app.config import settings
from app.core.providers import (
    EmbeddingResult,
    LLMCompletionResult,
    LLMStreamChunk,
    LLMUsage,
    ModelTier,
    RerankResult,
)
from app.database import close_mysql, close_redis, fetch_one, init_mysql, init_redis
from app.domains.learning.study_context import create_study_context


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    cur_event = ""
    for line in raw_text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("event:"):
            cur_event = s[6:].strip()
        elif s.startswith("data:"):
            frames.append((cur_event, json.loads(s[5:].strip())))
    return frames


@pytest.mark.asyncio
async def test_vm_redis_socratic_hash_state_transitions_and_ttl() -> None:
    """Real VM Redis Hash edu:socratic:{uid}:{sid}:{qid} advances 1->2->3 with TTL=1800s."""
    prefix = f"edu:socratic:t07test:{uuid.uuid4().hex[:8]}"
    client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    keys_to_clean: list[str] = []
    try:
        assert await client.ping() is True
        skill = SocraticSkill(redis_client=client, key_prefix=prefix)

        st1 = await skill.load_or_advance(user_id=77, session_id=501, question_id="q1")
        keys_to_clean.append(st1.redis_key)
        assert st1.hint_level == 1
        assert st1.attempts == 1
        assert st1.revealed is False
        ttl = await client.ttl(st1.redis_key)
        assert 1700 <= ttl <= 1800

        st2 = await skill.load_or_advance(user_id=77, session_id=501, question_id="q1")
        assert st2.hint_level == 2
        assert st2.attempts == 2
        assert st2.revealed is False

        st3 = await skill.load_or_advance(user_id=77, session_id=501, question_id="q1")
        assert st3.hint_level == 3
        assert st3.attempts == 3
        assert st3.revealed is True

        st_rev = await skill.load_or_advance(user_id=77, session_id=501, question_id="q2", reveal_answer=True)
        keys_to_clean.append(st_rev.redis_key)
        assert st_rev.hint_level == 3
        assert st_rev.revealed is True
    finally:
        if keys_to_clean:
            await client.delete(*keys_to_clean)
        await client.aclose()


@pytest.mark.asyncio
async def test_vm_sse_end_to_end_socratic_l2_escalation_evidence_guard_and_403(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real VM MySQL + Redis StudyContext + POST /api/chat/stream full lifecycle (LLM HTTP stubbed only)."""
    monkeypatch.setenv("AI_ENGINE_V2_ENABLED", "true")
    await init_mysql()
    await init_redis()
    prefix = f"edu:socratic:t07e2e:{uuid.uuid4().hex[:8]}"
    redis_client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    created_socratic_keys: list[str] = []

    try:
        # Locate an enrolled student and session from real VM MySQL
        row = await fetch_one(
            """
            SELECT scr.user_id AS user_id, scs.id AS session_id, c.series_id AS series_id
            FROM student_cohort_rel scr
            JOIN series_cohort c ON c.id = scr.cohort_id
            JOIN series_cohort_course ccc ON ccc.cohort_id = c.id
            JOIN series_cohort_session scs ON scs.series_cohort_course_id = ccc.id
            WHERE scr.enroll_status = 'active' AND scs.teaching_status <> 'cancelled'
            ORDER BY c.series_id ASC, scs.id ASC
            LIMIT 1
            """
        )
        assert row is not None, "Expected at least one active enrollment + session in VM MySQL"
        uid = int(row["user_id"])
        sid = int(row["session_id"])
        series_id = int(row["series_id"])
        other_series_id = series_id + 1

        ctx_res = await create_study_context(sid, uid)
        study_context_id = ctx_res["study_context_id"]

        token, _ = create_access_token(uid, UserRole.STUDENT)
        headers = {"Authorization": f"Bearer {token}"}

        class _StubEmbedder:
            async def embed(self, texts: list[str]) -> EmbeddingResult:
                return EmbeddingResult(vectors=[[0.05] * 1024 for _ in texts], dim=1024, backend="stub", model="bge-m3")

        rerank_round = 0

        class _EscalatingReranker:
            async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
                nonlocal rerank_round
                rerank_round += 1
                # First L1 call < 0.35 -> forces dynamic escalation to L2 4-node graph
                base = 0.22 if rerank_round == 1 else 0.86
                return RerankResult(
                    scores=[max(0.1, base - 0.05 * i) for i in range(len(documents))],
                    evaluated_count=len(documents),
                    truncated_docs=0,
                    backend="stub",
                )

        class _BoundaryStubLLM:
            async def complete(self, messages: list[dict[str, Any]], *, tier: ModelTier | str = ModelTier.FAST, **kwargs: Any) -> LLMCompletionResult:
                return LLMCompletionResult(
                    content="核心概念\n关键步骤",
                    tier=ModelTier.FAST,
                    model="stub-fast",
                    provider_fingerprint="stub#fast",
                    usage=LLMUsage(prompt_tokens=15, completion_tokens=10, total_tokens=25),
                )

            async def stream(self, messages: list[dict[str, Any]], *, tier: ModelTier | str = ModelTier.FAST, **kwargs: Any) -> AsyncIterator[LLMStreamChunk]:
                t = tier if isinstance(tier, ModelTier) else ModelTier(str(tier))
                text = "结合本节内容[E1]，答案是B，切勿参考伪引用[E9]或99:00。"
                for ch in text:
                    yield LLMStreamChunk(delta=ch, tier=t, model="stub-strong", provider_fingerprint="stub#strong")
                yield LLMStreamChunk(
                    delta="",
                    tier=t,
                    model="stub-strong",
                    provider_fingerprint="stub#strong",
                    done=True,
                    usage=LLMUsage(prompt_tokens=30, completion_tokens=25, total_tokens=55),
                )

        socratic_skill = SocraticSkill(redis_client=redis_client, key_prefix=prefix)
        engine = EduTutorEngine(
            harness=EduHarness(
                scope_guard=ScopeGuard(),
                retriever=MultiSourceRetriever(embedder=_StubEmbedder(), reranker=_EscalatingReranker()),
            ),
            llm=_BoundaryStubLLM(),
            socratic_skill=socratic_skill,
        )

        test_app = FastAPI()

        @test_app.exception_handler(AppException)
        async def _handle_app_exc(request: Any, exc: AppException) -> Any:
            return JSONResponse(status_code=exc.http_status, content={"code": exc.code, "message": exc.message, "data": None})

        test_app.include_router(chat_router)
        test_app.dependency_overrides[get_ai_engine_v2] = lambda: engine

        qid = f"q-{uuid.uuid4().hex[:6]}"
        created_socratic_keys.append(socratic_skill.key_for(uid, sid, qid))

        async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
            # Turn 1: Socratic hint_level=1 -> spoiler intercepted, [E9] & 99:00 stripped, escalated to L2
            r1 = await client.post(
                "/api/chat/stream",
                headers=headers,
                json={
                    "query": "这节课的核心概念是什么？",
                    "study_context_id": study_context_id,
                    "tutor_mode": "socratic",
                    "question_id": qid,
                    "stream": True,
                },
            )
            assert r1.status_code == 200
            f1 = _parse_sse(r1.text)
            assert f1[0][0] == "start"
            assert f1[-1][0] == "done"
            text1 = "".join(p["delta"] for ev, p in f1 if ev == "token")
            assert "答案是B" not in text1
            assert "[E9]" not in text1
            assert "99:00" not in text1
            d1 = f1[-1][1]["data"]
            assert d1["hint_level"] == 1
            assert d1["route_tier"] == "L2"
            assert d1["ungrounded_stripped"] >= 2

            # Turn 2 with explicit reveal_answer=True -> hint_level=3, passes '答案是B' through
            r2 = await client.post(
                "/api/chat/stream",
                headers=headers,
                json={
                    "query": "请直接给我完整解析",
                    "study_context_id": study_context_id,
                    "tutor_mode": "socratic",
                    "question_id": qid,
                    "reveal_answer": True,
                    "stream": True,
                },
            )
            assert r2.status_code == 200
            f2 = _parse_sse(r2.text)
            text2 = "".join(p["delta"] for ev, p in f2 if ev == "token")
            assert "答案是B" in text2
            assert f2[-1][1]["data"]["hint_level"] == 3

            # Cross-course study_context reuse -> HTTP 403
            r3 = await client.post(
                "/api/chat/stream",
                headers=headers,
                json={
                    "query": "跨课探测",
                    "study_context_id": study_context_id,
                    "study_context": {"series_id": other_series_id},
                    "stream": True,
                },
            )
            assert r3.status_code == 403
    finally:
        if created_socratic_keys:
            await redis_client.delete(*created_socratic_keys)
        await redis_client.aclose()
        await close_redis()
        await close_mysql()
