"""Pure unit tests for T07: SocraticSkill, EvidenceGuard, 4-node LangGraph, and SSE router."""
from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Slice 1: SocraticStreamGuard (48-char sliding window) & SocraticSkill state
# ---------------------------------------------------------------------------


def test_socratic_48char_window_intercepts_char_by_char_spoiler_at_hint_1_and_2() -> None:
    """Single-char streaming of '答案是B' / markdown bold spoiler must be intercepted in hint_level 1 & 2."""
    from app.ai_engine.socratic_skill import SocraticStreamGuard

    payloads = [
        "我们可以先回顾定义，其实这道题的答案是B，你可以再想想。",
        "根据推导过程，最终答案：**C**，注意边界条件。",
        "综上所述应该选A项，而不是其他选项。",
        "其实B是正确答案，你可以自己验算。",
        "选项C是正确的，记住哦。",
    ]
    for hint_level in (1, 2):
        for raw in payloads:
            guard = SocraticStreamGuard(hint_level=hint_level, window_size=48)
            emitted_parts: list[str] = []
            # Feed character-by-character to simulate adversarial token splitting
            for ch in raw:
                out = guard.feed(ch)
                if out:
                    emitted_parts.append(out)
            tail = guard.flush()
            if tail:
                emitted_parts.append(tail)

            final_text = "".join(emitted_parts)
            assert guard.redacted_count >= 1, f"expected redaction for hint={hint_level}, raw={raw}"
            assert "答案是B" not in final_text
            assert "答案：**C**" not in final_text
            assert "选A" not in final_text
            assert "暂不直接公布" in final_text or "提示" in final_text


def test_socratic_hint_level_3_passes_full_explanation_without_redaction() -> None:
    """hint_level=3 must pass full explanation including '答案是B' untouched."""
    from app.ai_engine.socratic_skill import SocraticStreamGuard

    raw = "完整解析如下：由时间复杂度公式可得，本题正确答案是B。"
    guard = SocraticStreamGuard(hint_level=3, window_size=48)
    out = "".join(guard.feed(ch) for ch in raw) + guard.flush()
    assert out == raw
    assert guard.redacted_count == 0


@pytest.mark.asyncio
async def test_socratic_skill_state_machine_1_to_2_to_3_and_explicit_reveal() -> None:
    """SocraticSkill advances hint_level 1->2->3 in Redis Hash with TTL=1800s and supports explicit reveal."""
    from app.ai_engine.socratic_skill import SocraticSkill

    class _FakeRedisHash:
        def __init__(self) -> None:
            self.hashes: dict[str, dict[str, str]] = {}
            self.ttls: dict[str, int] = {}

        async def hgetall(self, key: str) -> dict[str, str]:
            return dict(self.hashes.get(key, {}))

        async def hset(self, key: str, mapping: dict[str, str]) -> int:
            self.hashes.setdefault(key, {}).update({k: str(v) for k, v in mapping.items()})
            return len(mapping)

        async def expire(self, key: str, ttl: int) -> bool:
            self.ttls[key] = int(ttl)
            return True

    fake_redis = _FakeRedisHash()
    skill = SocraticSkill(redis_client=fake_redis)

    s1 = await skill.load_or_advance(user_id=42, session_id=101, question_id="q9")
    assert s1.redis_key == "edu:socratic:42:101:q9"
    assert s1.hint_level == 1
    assert s1.attempts == 1
    assert s1.revealed is False
    assert fake_redis.ttls["edu:socratic:42:101:q9"] == 1800

    s2 = await skill.load_or_advance(user_id=42, session_id=101, question_id="q9")
    assert s2.hint_level == 2
    assert s2.attempts == 2
    assert s2.revealed is False

    s3 = await skill.load_or_advance(user_id=42, session_id=101, question_id="q9")
    assert s3.hint_level == 3
    assert s3.attempts == 3
    assert s3.revealed is True

    # Explicit reveal immediately unlocks hint_level=3 on first turn
    s_rev = await skill.load_or_advance(
        user_id=42, session_id=101, question_id="q10", reveal_answer=True
    )
    assert s_rev.hint_level == 3
    assert s_rev.revealed is True
    assert fake_redis.ttls["edu:socratic:42:101:q10"] == 1800


# ---------------------------------------------------------------------------
# Slice 2: EvidenceGuard [E1..E6] whitelist + streaming lookahead stripping
# ---------------------------------------------------------------------------


def test_evidence_guard_whitelist_expands_e1_strips_e9_and_out_of_range_timestamps() -> None:
    """EvidenceGuard keeps [E1], expands authoritative timestamps, strips [E9] and 99:00 even char-by-char."""
    from app.ai_engine.graph import EvidenceGuard
    from app.ai_engine.schemas import EvidenceChunk

    chunks = [
        EvidenceChunk(
            chunk_id="c1",
            content="快速排序在平均情况下的时间复杂度是 O(n log n)，通过分治实现。",
            source="milvus_hybrid",
            score=0.91,
            video_id=901,
            series_id=3189,
            session_id=501,
            start_ms=15000,
            end_ms=45000,
            source_window_id=1,
            title="快速排序复杂度",
        ),
        EvidenceChunk(
            chunk_id="c2",
            content="最坏情况下如果每次枢轴选在端点，时间复杂度退化为 O(n^2)。",
            source="milvus_hybrid",
            score=0.82,
            video_id=901,
            series_id=3189,
            session_id=501,
            start_ms=60000,
            end_ms=95000,
            source_window_id=2,
            title="最坏情况分析",
        ),
    ]

    guard = EvidenceGuard.from_chunks(chunks)
    assert list(guard.evidence_map.keys()) == ["E1", "E2"]

    raw_stream = (
        "快速排序平均复杂度是 O(n log n)[E1]，"
        "但不要相信编造引用[E9]或区间外时间99:00，视频00:20处确实讲了分治[E2]。"
    )
    stream_filter = guard.create_stream_filter(window_size=48)
    emitted = "".join(stream_filter.feed(ch) for ch in raw_stream) + stream_filter.flush()

    assert "[E1]" in emitted
    assert "[E2]" in emitted
    assert "[E9]" not in emitted
    assert "99:00" not in emitted
    assert "00:20" in emitted  # 20s is inside E1 [15s, 45s]
    assert stream_filter.ungrounded_stripped == 2  # [E9] + 99:00

    citations = stream_filter.resolved_citations()
    assert [c.evidence_id for c in citations] == ["E1", "E2"]
    assert citations[0].video_id == 901
    assert citations[0].start_seconds == 15.0
    assert citations[0].end_seconds == 45.0
    assert "O(n log n)" in citations[0].quote


# ---------------------------------------------------------------------------
# Slice 3: 4-Node Async LangGraph + L1 (<0.35) -> L2 escalation + timeout grace
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_l1_low_rerank_auto_escalates_to_l2_4node_graph_and_skips_broken_neo4j() -> None:
    """When L1 Top-1 Rerank < 0.35, EduTutorEngine escalates to L2 4-node LangGraph; Neo4j failure is silently skipped."""
    from collections.abc import AsyncIterator
    from typing import Any

    from app.ai_engine.graph import EduTutorEngine
    from app.ai_engine.harness import EduHarness, ScopeGuard
    from app.ai_engine.retrievers import MultiSourceRetriever
    from app.ai_engine.schemas import RouteTier
    from app.core.providers import (
        EmbeddingResult,
        LLMCompletionResult,
        LLMStreamChunk,
        LLMUsage,
        ModelTier,
        RerankResult,
    )

    sha = "a" * 64
    gen = "1" * 64

    async def _resolve_ctx(ctx_id: str, uid: int) -> dict[str, Any]:
        return {
            "user_id": uid,
            "series_id": 3189,
            "series_code": "CS101",
            "session_id": 501,
            "video": {"video_id": 901},
        }

    async def _load_pub(vid: int) -> dict[str, Any]:
        return {
            "video_id": vid,
            "rag_status": "ready",
            "artifact_sha256": sha,
            "artifact_id": gen,
        }

    class _StubEmbedder:
        async def embed(self, texts: list[str]) -> EmbeddingResult:
            return EmbeddingResult(vectors=[[0.1] * 1024 for _ in texts], dim=1024, backend="stub", model="bge-m3")

    rerank_calls = 0

    class _EscalatingReranker:
        async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
            nonlocal rerank_calls
            rerank_calls += 1
            # Call 1 (L1): score 0.21 < 0.35 -> triggers L1 -> L2 escalation!
            # Call 2 (L2): score 0.88 -> passes gate
            base = 0.21 if rerank_calls == 1 else 0.88
            scores = [max(0.05, base - 0.05 * i) for i in range(len(documents))]
            return RerankResult(scores=scores, evaluated_count=len(documents), truncated_docs=0, backend="stub")

    def _milvus_rows(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": "m1",
                "content": "动态规划通过状态转移方程避免重复子问题计算。",
                "content_type": "doc_chunk",
                "tenant_id": "course_public",
                "series_id": 3189,
                "series_code": "CS101",
                "session_id": 501,
                "video_id": 901,
                "generation": gen,
                "artifact_sha256": sha,
                "start_ms": 30000,
                "end_ms": 60000,
                "source_window_id": 1,
                "score": 0.7,
            },
            {
                "chunk_id": "m2",
                "content": "重叠子问题与最优子结构是动态规划的两个核心性质。",
                "content_type": "doc_chunk",
                "tenant_id": "course_public",
                "series_id": 3189,
                "series_code": "CS101",
                "session_id": 501,
                "video_id": 901,
                "generation": gen,
                "artifact_sha256": sha,
                "start_ms": 65000,
                "end_ms": 95000,
                "source_window_id": 2,
                "score": 0.65,
            },
        ]

    seen_tiers: list[ModelTier] = []

    class _StubLLM:
        async def complete(self, messages: list[dict[str, Any]], *, tier: ModelTier | str = ModelTier.FAST, **kwargs: Any) -> LLMCompletionResult:
            t = tier if isinstance(tier, ModelTier) else ModelTier(str(tier))
            seen_tiers.append(t)
            return LLMCompletionResult(
                content="动态规划核心性质\n重叠子问题与状态转移",
                tier=t,
                model="stub-fast",
                provider_fingerprint="stub#1",
                usage=LLMUsage(prompt_tokens=10, completion_tokens=10, total_tokens=20),
            )

        async def stream(self, messages: list[dict[str, Any]], *, tier: ModelTier | str = ModelTier.FAST, **kwargs: Any) -> AsyncIterator[LLMStreamChunk]:
            t = tier if isinstance(tier, ModelTier) else ModelTier(str(tier))
            seen_tiers.append(t)
            text = "动态规划利用状态转移避免重复计算[E1]，忽略假引用[E9]。"
            for ch in text:
                yield LLMStreamChunk(
                    delta=ch,
                    tier=t,
                    model="stub-strong",
                    provider_fingerprint="stub#2",
                    done=False,
                )
            yield LLMStreamChunk(
                delta="",
                tier=t,
                model="stub-strong",
                provider_fingerprint="stub#2",
                done=True,
                usage=LLMUsage(prompt_tokens=40, completion_tokens=20, total_tokens=60),
            )

    async def _broken_neo4j(scope: Any, query: str) -> list[Any]:
        raise ConnectionError("Neo4j VM unreachable")

    retriever = MultiSourceRetriever(
        embedder=_StubEmbedder(),
        reranker=_EscalatingReranker(),
        milvus_search_fn=_milvus_rows,
    )
    harness = EduHarness(
        scope_guard=ScopeGuard(resolve_context_fn=_resolve_ctx, publication_loader=_load_pub),
        retriever=retriever,
    )
    engine = EduTutorEngine(
        harness=harness,
        llm=_StubLLM(),
        kg_retriever=_broken_neo4j,
    )

    events = []
    async for ev in engine.stream_turn(
        query="动态规划是什么",
        user_id=7,
        role="student",
        study_context_id="ctx-1",
    ):
        events.append(ev)

    names = [e.event for e in events]
    assert names[0] == "start"
    assert "retrieval" in names
    assert "token" in names
    assert names[-1] == "done"

    token_text = "".join(e.data["delta"] for e in events if e.event == "token")
    assert "[E1]" in token_text
    assert "[E9]" not in token_text

    done_payload = events[-1].data
    assert done_payload["code"] == 0
    assert done_payload["message"] == "ok"
    data = done_payload["data"]
    assert data["route_tier"] == RouteTier.L2.value
    assert data["ungrounded_stripped"] == 1
    assert data["citations"][0]["video_id"] == 901
    assert data["citations"][0]["start_seconds"] == 30.0
    assert ModelTier.STRONG in seen_tiers


@pytest.mark.asyncio
async def test_budget_timeout_degrades_gracefully_without_hanging() -> None:
    """When LLM generation exceeds L1/L2 total budget, EduTutorEngine degrades gracefully and still emits done."""
    import asyncio
    from collections.abc import AsyncIterator
    from typing import Any

    from app.ai_engine.graph import EduTutorEngine
    from app.ai_engine.harness import EduHarness, ScopeGuard
    from app.ai_engine.retrievers import MultiSourceRetriever
    from app.core.providers import EmbeddingResult, LLMCompletionResult, LLMStreamChunk, ModelTier, RerankResult

    sha = "c" * 64
    gen = "2" * 64

    async def _resolve_ctx(ctx_id: str, uid: int) -> dict[str, Any]:
        return {"user_id": uid, "series_id": 3189, "series_code": "CS101", "session_id": 501, "video": {"video_id": 901}}

    async def _load_pub(vid: int) -> dict[str, Any]:
        return {"video_id": vid, "rag_status": "ready", "artifact_sha256": sha, "artifact_id": gen}

    class _FastEmbed:
        async def embed(self, texts: list[str]) -> EmbeddingResult:
            return EmbeddingResult(vectors=[[0.1] * 1024 for _ in texts], dim=1024, backend="stub", model="bge-m3")

    class _GoodRerank:
        async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
            return RerankResult(scores=[0.9] * len(documents), evaluated_count=len(documents), truncated_docs=0, backend="stub")

    def _rows(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": "m1",
                "content": "链表插入操作的时间复杂度是 O(1)。",
                "content_type": "doc_chunk",
                "tenant_id": "course_public",
                "series_id": 3189,
                "series_code": "CS101",
                "session_id": 501,
                "video_id": 901,
                "generation": gen,
                "artifact_sha256": sha,
                "start_ms": 10000,
                "end_ms": 25000,
                "source_window_id": 1,
                "score": 0.9,
            }
        ]

    class _HangingLLM:
        async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMCompletionResult:
            await asyncio.sleep(5.0)
            raise AssertionError("should have timed out")

        async def stream(self, messages: list[dict[str, Any]], *, tier: ModelTier | str = ModelTier.FAST, **kwargs: Any) -> AsyncIterator[LLMStreamChunk]:
            yield LLMStreamChunk(delta="先给出部分", tier=ModelTier.FAST, model="stub", provider_fingerprint="s#1")
            await asyncio.sleep(5.0)
            yield LLMStreamChunk(delta="不会到达", tier=ModelTier.FAST, model="stub", provider_fingerprint="s#1", done=True)

    harness = EduHarness(
        scope_guard=ScopeGuard(resolve_context_fn=_resolve_ctx, publication_loader=_load_pub),
        retriever=MultiSourceRetriever(embedder=_FastEmbed(), reranker=_GoodRerank(), milvus_search_fn=_rows),
    )
    engine = EduTutorEngine(
        harness=harness,
        llm=_HangingLLM(),
        l1_budget_s=0.25,
        l2_budget_s=0.35,
    )

    events = []
    async with asyncio.timeout(2.0):
        async for ev in engine.stream_turn(
            query="链表插入复杂度",
            user_id=7,
            role="student",
            study_context_id="ctx-timeout",
        ):
            events.append(ev)

    assert events[-1].event == "done"
    assert events[-1].data["code"] == 0
    assert events[-1].data["data"]["degraded_reason"] is not None
    assert "timeout" in events[-1].data["data"]["degraded_reason"]


# ---------------------------------------------------------------------------
# Slice 4: POST /api/chat/stream frozen 5-event SSE + AI_ENGINE_V2_ENABLED + 403
# ---------------------------------------------------------------------------


def _parse_sse_frames(raw_text: str) -> list[tuple[str, dict]]:
    import json

    frames: list[tuple[str, dict]] = []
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
async def test_chat_stream_router_v2_frozen_sse_socratic_and_cross_course_403(monkeypatch: pytest.MonkeyPatch) -> None:
    """POST /api/chat/stream emits frozen 5-event SSE with V2 fields, blocks cross-course with 403."""
    from collections.abc import AsyncIterator
    from typing import Any

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    from app.ai_engine.graph import EduTutorEngine
    from app.ai_engine.harness import EduHarness, ScopeGuard
    from app.ai_engine.retrievers import MultiSourceRetriever
    from app.ai_engine.socratic_skill import SocraticSkill
    from app.auth import CurrentUser, get_current_user
    from app.auth.schemas import UserRole
    from app.chat.router import get_ai_engine_v2, router as chat_router
    from app.common.exceptions import AppException
    from app.core.providers import EmbeddingResult, LLMCompletionResult, LLMStreamChunk, LLMUsage, ModelTier, RerankResult

    monkeypatch.setenv("AI_ENGINE_V2_ENABLED", "true")
    sha = "d" * 64
    gen = "3" * 64

    async def _resolve_ctx(ctx_id: str, uid: int) -> dict[str, Any]:
        return {"user_id": uid, "series_id": 3189, "series_code": "CS101", "session_id": 501, "video": {"video_id": 901}}

    async def _load_pub(vid: int) -> dict[str, Any]:
        return {"video_id": vid, "rag_status": "ready", "artifact_sha256": sha, "artifact_id": gen}

    class _Embed:
        async def embed(self, texts: list[str]) -> EmbeddingResult:
            return EmbeddingResult(vectors=[[0.1] * 1024 for _ in texts], dim=1024, backend="stub", model="bge-m3")

    class _Rerank:
        async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
            return RerankResult(scores=[0.85] * len(documents), evaluated_count=len(documents), truncated_docs=0, backend="stub")

    def _rows(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        return [
            {
                "chunk_id": "m1",
                "content": "二分查找要求数组有序，时间复杂度为 O(log n)。",
                "content_type": "doc_chunk",
                "tenant_id": "course_public",
                "series_id": 3189,
                "series_code": "CS101",
                "session_id": 501,
                "video_id": 901,
                "generation": gen,
                "artifact_sha256": sha,
                "start_ms": 20000,
                "end_ms": 50000,
                "source_window_id": 1,
                "score": 0.9,
            }
        ]

    class _SpoilerLLM:
        async def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMCompletionResult:
            return LLMCompletionResult(content="二分查找", tier=ModelTier.FAST, model="s", provider_fingerprint="s#1")

        async def stream(self, messages: list[dict[str, Any]], *, tier: ModelTier | str = ModelTier.FAST, **kwargs: Any) -> AsyncIterator[LLMStreamChunk]:
            text = "结合二分查找定义[E1]，其实答案是B，另外忽略[E9]与99:00。"
            for ch in text:
                yield LLMStreamChunk(delta=ch, tier=ModelTier.FAST, model="s", provider_fingerprint="s#1")
            yield LLMStreamChunk(
                delta="", tier=ModelTier.FAST, model="s", provider_fingerprint="s#1", done=True,
                usage=LLMUsage(prompt_tokens=20, completion_tokens=15, total_tokens=35),
            )

    class _MemRedis:
        def __init__(self) -> None:
            self.h: dict[str, dict[str, str]] = {}

        async def hgetall(self, key: str) -> dict[str, str]:
            return dict(self.h.get(key, {}))

        async def hset(self, key: str, mapping: dict[str, str]) -> int:
            self.h.setdefault(key, {}).update({k: str(v) for k, v in mapping.items()})
            return len(mapping)

        async def expire(self, key: str, ttl: int) -> bool:
            return True

    engine = EduTutorEngine(
        harness=EduHarness(
            scope_guard=ScopeGuard(resolve_context_fn=_resolve_ctx, publication_loader=_load_pub),
            retriever=MultiSourceRetriever(embedder=_Embed(), reranker=_Rerank(), milvus_search_fn=_rows),
        ),
        llm=_SpoilerLLM(),
        socratic_skill=SocraticSkill(redis_client=_MemRedis()),
    )

    test_app = FastAPI()

    @test_app.exception_handler(AppException)
    async def _handle_app_exc(request: Any, exc: AppException) -> Any:
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=exc.http_status, content={"code": exc.code, "message": exc.message, "data": None})

    from types import SimpleNamespace

    test_app.include_router(chat_router)
    test_app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        user_id=7, username="stu", role=UserRole.STUDENT
    )
    test_app.dependency_overrides[get_ai_engine_v2] = lambda: engine

    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        # 1) Normal Socratic turn -> frozen 5-event SSE, spoiler redacted, [E9]/99:00 stripped
        resp = await client.post(
            "/api/chat/stream",
            json={
                "query": "二分查找的时间复杂度是多少",
                "study_context_id": "ctx-valid",
                "tutor_mode": "socratic",
                "question_id": "q100",
                "stream": True,
            },
        )
        assert resp.status_code == 200
        frames = _parse_sse_frames(resp.text)
        ev_names = [f[0] for f in frames]
        assert ev_names[0] == "start"
        assert "retrieval" in ev_names
        assert "token" in ev_names
        assert ev_names[-1] == "done"

        accumulated = "".join(payload["delta"] for ev, payload in frames if ev == "token")
        assert "[E1]" in accumulated
        assert "[E9]" not in accumulated
        assert "99:00" not in accumulated
        assert "答案是B" not in accumulated

        done_frame = frames[-1][1]
        assert done_frame["code"] == 0
        assert done_frame["message"] == "ok"
        d = done_frame["data"]
        assert d["route_tier"] == "L1"
        assert d["cache_hit"] is False
        assert d["hint_level"] == 1
        assert d["ungrounded_stripped"] == 2
        assert d["citations"][0]["start_seconds"] == 20.0
        assert d["metrics"]["socratic_redacted"] >= 1

        # 2) Cross-course study_context reuse -> synchronous HTTP 403 before SSE opens
        bad = await client.post(
            "/api/chat/stream",
            json={
                "query": "跨课偷看",
                "study_context_id": "ctx-valid",
                "study_context": {"series_id": 9999},
                "stream": True,
            },
        )
        assert bad.status_code == 403


@pytest.mark.asyncio
async def test_ai_engine_v2_disabled_falls_back_to_legacy_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    """When AI_ENGINE_V2_ENABLED=false, POST /api/chat/stream keeps legacy service_chat_stream as T16 baseline."""
    from types import SimpleNamespace
    from typing import Any

    from fastapi import FastAPI
    from httpx import ASGITransport, AsyncClient

    import app.chat.router as chat_router_mod
    from app.auth import get_current_user
    from app.auth.schemas import UserRole

    monkeypatch.setenv("AI_ENGINE_V2_ENABLED", "false")
    legacy_called = False
    v2_called = False

    class _NeverEngine:
        async def stream_turn(self, **kwargs: Any):
            nonlocal v2_called
            v2_called = True
            yield  # pragma: no cover

    async def _fake_legacy_stream(req: Any, *, user_id: int, role: Any):
        nonlocal legacy_called
        legacy_called = True

        async def _toks():
            yield "legacy-ok"

        async def _fin(answer: str, degraded_extra: Any = None):
            return {
                "session_id": "s-legacy",
                "message_id": "m-legacy",
                "retrieved_count": 0,
                "final_count": 0,
                "latency_ms": 1,
                "rewrite_query": None,
                "degraded_reason": None,
            }

        bundle = SimpleNamespace(docs=[], graph_entities=[], raw_retrieved_count=0, rewrite_query=None, degraded_reason=None)
        return SimpleNamespace(session_id="s-legacy"), bundle, [], _toks(), _fin, []

    monkeypatch.setattr(chat_router_mod, "service_chat_stream", _fake_legacy_stream)

    test_app = FastAPI()
    test_app.include_router(chat_router_mod.router)
    test_app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
        user_id=7, username="stu", role=UserRole.STUDENT
    )
    test_app.dependency_overrides[chat_router_mod.get_ai_engine_v2] = lambda: _NeverEngine()

    async with AsyncClient(transport=ASGITransport(app=test_app), base_url="http://test") as client:
        resp = await client.post(
            "/api/chat/stream",
            json={"query": "测试消融开关", "study_context_id": "ctx-ablation", "stream": True},
        )
        assert resp.status_code == 200
        assert legacy_called is True
        assert v2_called is False
        frames = _parse_sse_frames(resp.text)
        assert frames[-1][0] == "done"
        assert frames[-1][1]["code"] == 0




