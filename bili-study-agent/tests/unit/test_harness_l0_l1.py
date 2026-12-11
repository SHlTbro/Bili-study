"""Unit tests for EduHarness (T06): schemas, guard, router, cache, retriever, audit."""
from __future__ import annotations

import hashlib

import pytest
from pydantic import ValidationError


SHA_A = "a" * 64
SHA_B = "b" * 64
GEN_A = "1" * 64


# ============================================================
# Slice 1: schemas.py (StudyScope, RouteTier, EvidenceChunk, AuditRecord)
# ============================================================
class TestSchemasContract:
    def test_study_scope_digest_binds_five_isolation_dimensions(self) -> None:
        from app.ai_engine.schemas import StudyScope

        scope = StudyScope(
            role_bucket="student",
            user_id=101,
            series_id=3189,
            series_code="CS101",
            session_id=501,
            video_id=901,
            artifact_sha256=SHA_A,
            generation=GEN_A,
            tutor_mode="socratic",
        )
        expected = hashlib.sha256(
            f"student|3189|901|{SHA_A}|socratic".encode("utf-8")
        ).hexdigest()[:16]
        assert scope.scope_digest == expected

        # Different user in same role_bucket/course/video/version/mode shares L0 cache scope
        same_bucket_other_user = scope.model_copy(update={"user_id": 202})
        assert same_bucket_other_user.scope_digest == scope.scope_digest

        # Changing any of the 5 isolation dimensions produces a distinct scope_digest
        assert scope.model_copy(update={"role_bucket": "teacher"}).scope_digest != scope.scope_digest
        assert scope.model_copy(update={"series_id": 3190}).scope_digest != scope.scope_digest
        assert scope.model_copy(update={"video_id": 902}).scope_digest != scope.scope_digest
        assert scope.model_copy(update={"artifact_sha256": SHA_B}).scope_digest != scope.scope_digest
        assert scope.model_copy(update={"tutor_mode": "direct"}).scope_digest != scope.scope_digest

    def test_study_scope_rejects_invalid_ids_and_digests(self) -> None:
        from app.ai_engine.schemas import StudyScope

        with pytest.raises(ValidationError):
            StudyScope(role_bucket="student", user_id=0, series_id=3189)
        with pytest.raises(ValidationError):
            StudyScope(
                role_bucket="student",
                user_id=101,
                series_id=3189,
                session_id=501,
                video_id=901,
                artifact_sha256="not-a-sha256",
            )

    def test_route_tier_evidence_chunk_and_audit_record_contract(self) -> None:
        from app.ai_engine.schemas import AuditRecord, EvidenceChunk, RouteTier

        assert RouteTier.L0.value == "L0"
        assert RouteTier.L1.value == "L1"
        assert RouteTier.L2.value == "L2"

        chunk = EvidenceChunk(
            chunk_id="win-1",
            content="快速排序的平均时间复杂度是 O(n log n)。",
            source="transcript_bm25_recovery",
            score=0.92,
            video_id=901,
            series_id=3189,
            session_id=501,
            start_ms=12_000,
            end_ms=45_000,
            source_window_id=1,
            artifact_sha256=SHA_A,
        )
        assert chunk.start_ms == 12_000
        assert chunk.end_ms == 45_000

        record = AuditRecord(
            user_id=101,
            role_bucket="student",
            series_id=3189,
            session_id=501,
            video_id=901,
            artifact_sha256=SHA_A,
            tutor_mode="socratic",
            query="快排复杂度是多少",
            route_tier=RouteTier.L0,
            cache_layer="L0a_exact",
            retrieved_count=0,
            citation_count=1,
            llm_tokens=0,
            latency_ms=2,
        )
        assert len(record.audit_id) >= 16
        assert record.route_tier is RouteTier.L0
        assert record.llm_tokens == 0


# ============================================================
# Slice 2: ScopeGuard (enrollment 403, cross-lesson 403, READY artifact bind)
# ============================================================
class TestScopeGuard:
    @pytest.mark.asyncio
    async def test_unenrolled_student_raises_http_403(self) -> None:
        from app.ai_engine.harness import ScopeGuard
        from app.common.exceptions import AppException

        async def _deny_unenrolled(session_id: int, user_id: int) -> dict:
            raise AppException("40330", "需要报名该课程后才能使用本课 Agent", http_status=403)

        guard = ScopeGuard(
            load_context_fn=_deny_unenrolled,
            resolve_context_fn=lambda cid, uid: _deny_unenrolled(0, uid),
            publication_loader=lambda vid: None,
        )
        with pytest.raises(AppException) as exc_info:
            await guard.authorize(user_id=101, role="student", session_id=501)
        assert exc_info.value.http_status == 403
        assert exc_info.value.code == "40330"

    @pytest.mark.asyncio
    async def test_cross_lesson_or_cross_course_study_context_reuse_raises_403(self) -> None:
        from app.ai_engine.harness import ScopeGuard
        from app.common.exceptions import AppException

        async def _resolve_ctx(context_id: str, user_id: int) -> dict:
            return {
                "user_id": user_id,
                "series_id": 3189,
                "series_code": "CS101",
                "session_id": 501,
                "video": {"video_id": 901},
            }

        async def _load_pub(video_id: int) -> dict | None:
            return {
                "video_id": video_id,
                "artifact_id": GEN_A,
                "artifact_sha256": SHA_A,
                "rag_status": "ready",
            }

        guard = ScopeGuard(
            resolve_context_fn=_resolve_ctx,
            load_context_fn=lambda sid, uid: _resolve_ctx("sc_x", uid),
            publication_loader=_load_pub,
        )

        # Cross-series tamper -> 403
        with pytest.raises(AppException) as exc_series:
            await guard.authorize(
                user_id=101,
                role="student",
                study_context_id="sc_course_a",
                requested_series_id=3190,
            )
        assert exc_series.value.http_status == 403

        # Cross-session tamper -> 403
        with pytest.raises(AppException) as exc_session:
            await guard.authorize(
                user_id=101,
                role="student",
                study_context_id="sc_course_a",
                requested_session_id=502,
            )
        assert exc_session.value.http_status == 403

        # Cross-video tamper -> 403
        with pytest.raises(AppException) as exc_video:
            await guard.authorize(
                user_id=101,
                role="student",
                study_context_id="sc_course_a",
                requested_video_id=999,
            )
        assert exc_video.value.http_status == 403

    @pytest.mark.asyncio
    async def test_authorized_scope_binds_latest_ready_artifact_only(self) -> None:
        from app.ai_engine.harness import ScopeGuard

        async def _load_ctx(session_id: int, user_id: int) -> dict:
            return {
                "user_id": user_id,
                "series_id": 3189,
                "series_code": "CS101",
                "session_id": session_id,
                "video": {"video_id": 901},
            }

        async def _ready_pub(video_id: int) -> dict | None:
            return {
                "video_id": video_id,
                "artifact_id": GEN_A,
                "artifact_sha256": SHA_A,
                "rag_status": "ready",
            }

        guard = ScopeGuard(
            load_context_fn=_load_ctx,
            resolve_context_fn=lambda cid, uid: _load_ctx(501, uid),
            publication_loader=_ready_pub,
        )
        scope = await guard.authorize(
            user_id=101,
            role="student",
            session_id=501,
            requested_series_id=3189,
            requested_video_id=901,
            tutor_mode="socratic",
        )
        assert scope.series_id == 3189
        assert scope.session_id == 501
        assert scope.video_id == 901
        assert scope.artifact_sha256 == SHA_A
        assert scope.generation == GEN_A
        assert scope.tutor_mode == "socratic"

        # Non-ready publication must NOT be bound
        async def _pending_pub(video_id: int) -> dict | None:
            return {
                "video_id": video_id,
                "artifact_id": GEN_A,
                "artifact_sha256": SHA_A,
                "rag_status": "pending",
            }

        guard_pending = ScopeGuard(
            load_context_fn=_load_ctx,
            resolve_context_fn=lambda cid, uid: _load_ctx(501, uid),
            publication_loader=_pending_pub,
        )
        scope_pending = await guard_pending.authorize(user_id=101, role="student", session_id=501)
        assert scope_pending.artifact_sha256 is None
        assert scope_pending.generation is None


# ============================================================
# Slice 3: ComplexityRouter (< 3ms 0-LLM) & BudgetBreaker (asyncio.timeout)
# ============================================================
class TestRouterAndBudgetBreaker:
    def test_complexity_router_classifies_greeting_l1_l2_under_3ms(self) -> None:
        from app.ai_engine.harness import ComplexityRouter
        from app.ai_engine.schemas import RouteTier, StudyScope

        scope = StudyScope(
            role_bucket="student",
            user_id=101,
            series_id=3189,
            session_id=501,
            video_id=901,
            artifact_sha256=SHA_A,
            generation=GEN_A,
        )
        router = ComplexityRouter()

        d_greet = router.route("你好！", scope=scope)
        assert d_greet.tier is RouteTier.L0
        assert d_greet.intent == "greeting"
        assert d_greet.skip_retrieval is True
        assert d_greet.latency_ms < 3.0

        d_l1 = router.route("快速排序的平均时间复杂度是多少？", scope=scope)
        assert d_l1.tier is RouteTier.L1
        assert d_l1.skip_retrieval is False
        assert d_l1.cache_eligible is True
        assert d_l1.latency_ms < 3.0

        d_l2 = router.route("请对比快速排序和归并排序的稳定性与空间复杂度，并一步步推导最坏情况。", scope=scope)
        assert d_l2.tier is RouteTier.L2
        assert d_l2.skip_retrieval is False
        assert d_l2.latency_ms < 3.0

    @pytest.mark.asyncio
    async def test_budget_breaker_enforces_step_and_total_asyncio_timeout(self) -> None:
        import asyncio

        from app.ai_engine.harness import BudgetBreaker, BudgetExceededError

        breaker = BudgetBreaker(total_timeout_s=0.15, step_timeouts={"retrieve": 0.05})

        async def _fast() -> str:
            await asyncio.sleep(0.01)
            return "ok"

        async def _slow() -> str:
            await asyncio.sleep(0.2)
            return "late"

        assert await breaker.run_step("retrieve", _fast()) == "ok"

        with pytest.raises(BudgetExceededError) as step_exc:
            await breaker.run_step("retrieve", _slow())
        assert step_exc.value.step_name == "retrieve"

        with pytest.raises(BudgetExceededError) as total_exc:
            async with breaker.total_budget(timeout_s=0.05):
                await asyncio.sleep(0.2)
        assert total_exc.value.step_name == "total_budget"


# ============================================================
# Slice 4: SemanticCache (Int8 quantization, L0a exact 0ms, L0b cos>=0.935, guards)
# ============================================================
class _InMemoryRedis:
    """Minimal async Redis test double for pure unit tests (VM Redis is tested in integration)."""

    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.lists: dict[str, list[str]] = {}
        self.ttls: dict[str, int] = {}

    async def get(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set(self, key: str, value: str, *, ex: int | None = None) -> bool:
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = int(ex)
        return True

    async def lpush(self, key: str, *values: str) -> int:
        bucket = self.lists.setdefault(key, [])
        for v in values:
            bucket.insert(0, v)
        return len(bucket)

    async def ltrim(self, key: str, start: int, end: int) -> bool:
        bucket = self.lists.get(key, [])
        if end < 0:
            end = len(bucket) + end
        self.lists[key] = bucket[start : end + 1]
        return True

    async def lrange(self, key: str, start: int, end: int) -> list[str]:
        bucket = self.lists.get(key, [])
        if end < 0:
            end = len(bucket) + end
        return list(bucket[start : end + 1])

    async def expire(self, key: str, seconds: int) -> bool:
        self.ttls[key] = int(seconds)
        return True


def _unit_vec(seed_index: int, *, dim: int = 1024, tilt: float = 0.0) -> list[float]:
    import math

    vec = [0.0] * dim
    vec[seed_index % dim] = 1.0
    vec[(seed_index + 1) % dim] = tilt
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


class TestSemanticCache:
    def test_int8_quantization_preserves_cosine_within_tolerance(self) -> None:
        from app.ai_engine.semantic_cache import cosine_int8, quantize_int8

        v1 = _unit_vec(10, tilt=0.2)
        v2 = _unit_vec(10, tilt=0.25)
        v_ortho = _unit_vec(500, tilt=0.0)

        b1, s1 = quantize_int8(v1)
        b2, s2 = quantize_int8(v2)
        b3, s3 = quantize_int8(v_ortho)

        assert len(b1) == 1024
        assert cosine_int8(b1, s1, b1, s1) == pytest.approx(1.0, abs=0.005)
        assert cosine_int8(b1, s1, b2, s2) >= 0.99
        assert cosine_int8(b1, s1, b3, s3) == pytest.approx(0.0, abs=0.005)

    @pytest.mark.asyncio
    async def test_l0a_exact_hit_skips_embedder_and_l0b_int8_hits_paraphrase(self) -> None:
        from app.ai_engine.schemas import StudyScope
        from app.ai_engine.semantic_cache import SemanticCache
        from app.core.providers import EmbeddingResult

        redis = _InMemoryRedis()
        embed_calls: list[list[str]] = []

        class _CountingEmbedder:
            async def embed(self, texts: list[str]) -> EmbeddingResult:
                embed_calls.append(list(texts))
                t = texts[0]
                if "快排" in t or "快速排序" in t:
                    tilt = 0.0 if "快排" in t else 0.15  # cos ~ 0.989 >= 0.935
                    vec = _unit_vec(7, tilt=tilt)
                else:
                    vec = _unit_vec(77, tilt=0.0)  # orthogonal -> cos = 0.0
                return EmbeddingResult(vectors=[vec], dim=1024, backend="local_bge_m3", model="bge-m3")

        scope = StudyScope(
            role_bucket="student",
            user_id=101,
            series_id=3189,
            session_id=501,
            video_id=901,
            artifact_sha256=SHA_A,
            generation=GEN_A,
            tutor_mode="socratic",
        )
        cache = SemanticCache(redis_client=redis, embedder=_CountingEmbedder())
        citations = [{"video_id": 901, "start_ms": 12000, "end_ms": 45000, "source_window_id": 1}]

        stored = await cache.store(
            scope=scope,
            query="快排时间复杂度是多少？",
            answer="快速排序平均时间复杂度为 O(n log n) [1]。",
            citations=citations,
        )
        assert stored is True
        assert len(embed_calls) == 1

        # L0a Exact Key hit: 0 embedder calls (skips BGE-M3 completely)
        embed_calls.clear()
        exact_hit = await cache.lookup(scope=scope, query="快排时间复杂度是多少")
        assert exact_hit.hit is True
        assert exact_hit.layer == "L0a_exact"
        assert exact_hit.similarity == 1.0
        assert len(embed_calls) == 0
        assert exact_hit.citations == citations

        # L0b Int8 bucket hit for paraphrase (cos >= 0.935)
        para_hit = await cache.lookup(scope=scope, query="请问快速排序的平均复杂度怎么算？")
        assert para_hit.hit is True
        assert para_hit.layer == "L0b_int8"
        assert para_hit.similarity >= 0.935
        assert len(embed_calls) == 1

        # Unrelated question -> miss
        miss = await cache.lookup(scope=scope, query="红黑树怎么左旋？")
        assert miss.hit is False

    @pytest.mark.asyncio
    async def test_version_upgrade_invalidates_and_dirty_answers_never_stored(self) -> None:
        from app.ai_engine.schemas import StudyScope
        from app.ai_engine.semantic_cache import SemanticCache
        from app.core.providers import EmbeddingResult

        redis = _InMemoryRedis()

        class _StaticEmbedder:
            async def embed(self, texts: list[str]) -> EmbeddingResult:
                return EmbeddingResult(
                    vectors=[_unit_vec(12, tilt=0.0) for _ in texts],
                    dim=1024,
                    backend="local_bge_m3",
                    model="bge-m3",
                )

        scope_v1 = StudyScope(
            role_bucket="student",
            user_id=101,
            series_id=3189,
            session_id=501,
            video_id=901,
            artifact_sha256=SHA_A,
            generation=GEN_A,
        )
        scope_v2 = scope_v1.model_copy(update={"artifact_sha256": SHA_B})
        cache = SemanticCache(redis_client=redis, embedder=_StaticEmbedder(), bucket_limit=50)
        citations = [{"video_id": 901, "start_ms": 1000, "end_ms": 5000}]

        # Degraded answer MUST NOT be cached
        assert (
            await cache.store(
                scope=scope_v1,
                query="降级问题",
                answer="这是降级回答",
                citations=citations,
                degraded_reason="milvus_zero_recall_transcript_bm25_recovery",
            )
            is False
        )
        # 0-citation answer MUST NOT be cached
        assert (
            await cache.store(
                scope=scope_v1,
                query="无引用问题",
                answer="没有引用的回答",
                citations=[],
            )
            is False
        )
        assert redis.kv == {}
        assert redis.lists == {}

        # Clean answer cached in v1 naturally misses in v2 after artifact_sha256 update
        assert await cache.store(scope=scope_v1, query="正常问题", answer="干净回答 [1]", citations=citations) is True
        assert (await cache.lookup(scope=scope_v1, query="正常问题")).hit is True
        assert (await cache.lookup(scope=scope_v2, query="正常问题")).hit is False

        # Bucket cap enforcement (50 items max per scope)
        for i in range(55):
            await cache.store(
                scope=scope_v1,
                query=f"批量问题-{i}",
                answer=f"答案-{i} [1]",
                citations=citations,
                query_vector=_unit_vec(i + 20),
            )
        bucket_key = cache.bucket_key(scope_v1)
        assert len(redis.lists[bucket_key]) == 50


# ============================================================
# Slice 5: MultiSourceRetriever (Milvus Hybrid + Scope Defense + 0-Recall BM25 Recovery)
# ============================================================
class TestMultiSourceRetriever:
    @pytest.mark.asyncio
    async def test_milvus_zero_recall_recovers_from_ready_transcript_bm25_and_marks_degraded(self) -> None:
        from app.ai_engine.retrievers import MultiSourceRetriever
        from app.ai_engine.schemas import StudyScope
        from app.core.providers import EmbeddingResult, RerankResult

        scope = StudyScope(
            role_bucket="student",
            user_id=101,
            series_id=3189,
            series_code="CS101",
            session_id=501,
            video_id=901,
            artifact_sha256=SHA_A,
            generation=GEN_A,
        )

        class _Embedder:
            async def embed(self, texts: list[str]) -> EmbeddingResult:
                return EmbeddingResult(vectors=[_unit_vec(1)], dim=1024, backend="local_bge_m3", model="bge-m3")

        class _Reranker:
            async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
                return RerankResult(
                    scores=[1.0 / (i + 1) for i in range(len(documents))],
                    evaluated_count=len(documents),
                    truncated_docs=0,
                    backend="local_gpu",
                )

        def _empty_milvus(*args, **kwargs) -> list[dict]:
            return []

        async def _artifact_loader(video_id: int, expected_sha256: str) -> dict | None:
            assert video_id == 901
            assert expected_sha256 == SHA_A
            return {
                "artifact_sha256": SHA_A,
                "source": {"title": "数据结构：排序算法"},
                "transcript": {
                    "segments": [
                        {"start": 0.0, "end": 18.0, "text": "本节先介绍冒泡排序的基本交换思想。"},
                        {"start": 18.0, "end": 36.0, "text": "冒泡排序最坏时间复杂度是 O(n^2)。"},
                        {"start": 40.0, "end": 62.0, "text": "接下来讲快速排序的基准值划分与分治递归。"},
                        {"start": 62.0, "end": 80.0, "text": "快速排序的平均时间复杂度为 O(n log n)，原地分区空间 O(log n)。"},
                    ]
                },
                "chapters": [
                    {"title": "快速排序原理", "start": 40.0, "summary": "分治划分与时间复杂度分析"},
                ],
            }

        retriever = MultiSourceRetriever(
            embedder=_Embedder(),
            reranker=_Reranker(),
            milvus_search_fn=_empty_milvus,
            artifact_loader=_artifact_loader,
        )
        res = await retriever.retrieve("快速排序的时间复杂度和分治划分是什么？", scope=scope, top_k=3)

        assert res.recovered_from_transcript is True
        assert res.degraded_reason == "milvus_zero_recall_transcript_bm25_recovery"
        assert len(res.chunks) >= 1
        top_chunk = res.chunks[0]
        assert top_chunk.source == "transcript_bm25_recovery"
        assert "快速排序" in top_chunk.content
        assert top_chunk.video_id == 901
        assert top_chunk.artifact_sha256 == SHA_A
        assert top_chunk.start_ms == 40_000
        assert top_chunk.end_ms == 80_000
        assert top_chunk.source_window_id is not None

    @pytest.mark.asyncio
    async def test_milvus_normal_hit_enforces_scope_defense_in_depth_and_reranks(self) -> None:
        from app.ai_engine.retrievers import MultiSourceRetriever
        from app.ai_engine.schemas import StudyScope
        from app.core.providers import EmbeddingResult, RerankResult

        scope = StudyScope(
            role_bucket="student",
            user_id=101,
            series_id=3189,
            series_code="CS101",
            session_id=501,
            video_id=901,
            artifact_sha256=SHA_A,
            generation=GEN_A,
        )

        class _Embedder:
            async def embed(self, texts: list[str]) -> EmbeddingResult:
                return EmbeddingResult(vectors=[_unit_vec(2)], dim=1024, backend="local_bge_m3", model="bge-m3")

        class _Reranker:
            async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
                # Score the second valid doc higher if multiple exist
                return RerankResult(
                    scores=[0.95 for _ in documents],
                    evaluated_count=len(documents),
                    truncated_docs=0,
                    backend="local_gpu",
                )

        def _milvus_with_cross_course_leak(*args, **kwargs) -> list[dict]:
            return [
                # Valid in-scope hit
                {
                    "chunk_id": "c_valid",
                    "content": "快速排序通过基准值分区实现 O(n log n) 排序。",
                    "score": 0.88,
                    "tenant_id": "course_public",
                    "content_type": "doc_chunk",
                    "series_id": 3189,
                    "series_code": "CS101",
                    "session_id": 501,
                    "video_id": 901,
                    "generation": GEN_A,
                    "distill_artifact_sha256": SHA_A,
                    "start_seconds": 40.0,
                    "end_seconds": 80.0,
                },
                # Cross-course leak that must be stripped by defense-in-depth
                {
                    "chunk_id": "c_leak_other_course",
                    "content": "其他课程的机密内容",
                    "score": 0.99,
                    "tenant_id": "course_public",
                    "content_type": "doc_chunk",
                    "series_id": 9999,
                    "series_code": "OTHER",
                    "session_id": 888,
                    "video_id": 777,
                    "generation": GEN_A,
                    "distill_artifact_sha256": SHA_A,
                },
                # Stale artifact version leak that must be stripped
                {
                    "chunk_id": "c_leak_old_sha",
                    "content": "旧版本字幕内容",
                    "score": 0.97,
                    "tenant_id": "course_public",
                    "content_type": "doc_chunk",
                    "series_id": 3189,
                    "series_code": "CS101",
                    "session_id": 501,
                    "video_id": 901,
                    "generation": GEN_A,
                    "distill_artifact_sha256": SHA_B,
                },
            ]

        retriever = MultiSourceRetriever(
            embedder=_Embedder(),
            reranker=_Reranker(),
            milvus_search_fn=_milvus_with_cross_course_leak,
            artifact_loader=lambda vid, sha: None,
        )
        res = await retriever.retrieve("快速排序", scope=scope, top_k=5)

        assert res.recovered_from_transcript is False
        assert res.degraded_reason is None
        assert [c.chunk_id for c in res.chunks] == ["c_valid"]
        assert res.chunks[0].start_ms == 40_000
        assert res.chunks[0].end_ms == 80_000


# ============================================================
# Slice 6: AsyncAuditWriter (ai_engine_audit_log) & EduHarness orchestration
# ============================================================
class TestAuditWriterAndEduHarness:
    @pytest.mark.asyncio
    async def test_async_audit_writer_non_blocking_batch_flush_and_graceful_close(self) -> None:
        from app.ai_engine.audit_writer import AUDIT_TABLE_DDL, AsyncAuditWriter
        from app.ai_engine.schemas import AuditRecord, RouteTier

        assert "CREATE TABLE IF NOT EXISTS ai_engine_audit_log" in AUDIT_TABLE_DDL
        assert "rag_audit_log" not in AUDIT_TABLE_DDL

        persisted: list[list[AuditRecord]] = []

        async def _sink(batch: list[AuditRecord]) -> None:
            persisted.append(list(batch))

        writer = AsyncAuditWriter(sink=_sink, batch_size=3, flush_interval_s=0.05, max_queue_size=10)
        writer.start()

        for i in range(5):
            ok = writer.enqueue(
                AuditRecord(
                    user_id=101,
                    role_bucket="student",
                    series_id=3189,
                    query=f"q-{i}",
                    route_tier=RouteTier.L1,
                    latency_ms=10 + i,
                )
            )
            assert ok is True

        await writer.aclose()
        flat = [rec for batch in persisted for rec in batch]
        assert len(flat) == 5
        assert [r.query for r in flat] == [f"q-{i}" for i in range(5)]

    @pytest.mark.asyncio
    async def test_eduharness_end_to_end_l0_hit_and_degraded_recovery_no_cache_pollution(self) -> None:
        from app.ai_engine.audit_writer import AsyncAuditWriter
        from app.ai_engine.harness import ComplexityRouter, EduHarness, ScopeGuard
        from app.ai_engine.retrievers import MultiSourceRetriever
        from app.ai_engine.schemas import AuditRecord, RouteTier
        from app.ai_engine.semantic_cache import SemanticCache
        from app.core.providers import EmbeddingResult, RerankResult

        redis = _InMemoryRedis()
        audits: list[AuditRecord] = []

        async def _audit_sink(batch: list[AuditRecord]) -> None:
            audits.extend(batch)

        async def _load_ctx(session_id: int, user_id: int) -> dict:
            return {
                "user_id": user_id,
                "series_id": 3189,
                "series_code": "CS101",
                "session_id": session_id,
                "video": {"video_id": 901},
            }

        async def _ready_pub(video_id: int) -> dict:
            return {
                "video_id": video_id,
                "artifact_id": GEN_A,
                "artifact_sha256": SHA_A,
                "rag_status": "ready",
            }

        class _Embedder:
            async def embed(self, texts: list[str]) -> EmbeddingResult:
                return EmbeddingResult(vectors=[_unit_vec(5)], dim=1024, backend="local_bge_m3", model="bge-m3")

        class _Reranker:
            async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
                return RerankResult(
                    scores=[0.9 for _ in documents],
                    evaluated_count=len(documents),
                    truncated_docs=0,
                    backend="local_gpu",
                )

        async def _artifact_loader(video_id: int, expected_sha256: str) -> dict:
            return {
                "artifact_sha256": expected_sha256,
                "source": {"title": "算法课"},
                "transcript": {
                    "segments": [
                        {"start": 5.0, "end": 25.0, "text": "归并排序是稳定的 O(n log n) 排序算法。"},
                    ]
                },
            }

        writer = AsyncAuditWriter(sink=_audit_sink, batch_size=10, flush_interval_s=0.1)
        harness = EduHarness(
            scope_guard=ScopeGuard(
                load_context_fn=_load_ctx,
                resolve_context_fn=lambda cid, uid: _load_ctx(501, uid),
                publication_loader=_ready_pub,
            ),
            router=ComplexityRouter(),
            semantic_cache=SemanticCache(redis_client=redis, embedder=_Embedder()),
            retriever=MultiSourceRetriever(
                embedder=_Embedder(),
                reranker=_Reranker(),
                milvus_search_fn=lambda *a, **kw: [],  # Force 0-recall recovery
                artifact_loader=_artifact_loader,
            ),
            audit_writer=writer,
        )

        # Turn 1: Milvus returns 0 -> transcript recovery succeeds with degraded_reason -> finalize MUST NOT cache
        turn1 = await harness.prepare_turn(
            "归并排序稳定吗？",
            user_id=101,
            role="student",
            session_id=501,
        )
        assert turn1.cache_hit is None or turn1.cache_hit.hit is False
        assert turn1.retrieval is not None
        assert turn1.retrieval.recovered_from_transcript is True
        assert turn1.degraded_reason is not None

        cached = await harness.finalize_turn(
            turn1,
            query="归并排序稳定吗？",
            answer="归并排序是稳定的排序算法 [1]。",
            citations=[{"video_id": 901, "start_ms": 5000, "end_ms": 25000}],
            llm_tokens=120,
        )
        assert cached is False  # Degraded turn must NOT pollute cache
        assert redis.kv == {}

        # Greeting turn short-circuits at L0 without retrieval
        greet_turn = await harness.prepare_turn("你好", user_id=101, role="student", session_id=501)
        assert greet_turn.route.tier is RouteTier.L0
        assert greet_turn.retrieval is None

        await writer.aclose()
        assert len(audits) >= 2


# ============================================================
# Gate 4 Adversarial Regression Tests (/interrogate fixes)
# ============================================================
class TestInterrogateRegressions:
    @pytest.mark.asyncio
    async def test_scope_guard_rejects_bool_ids_and_missing_rag_status(self) -> None:
        from app.ai_engine.harness import ScopeGuard
        from app.common.exceptions import AppException

        async def _load_ctx(session_id: int, user_id: int) -> dict:
            return {
                "user_id": user_id,
                "series_id": 3189,
                "series_code": "CS101",
                "session_id": session_id,
                "video": {"video_id": 901},
            }

        async def _missing_status_pub(video_id: int) -> dict:
            return {"video_id": video_id, "artifact_id": GEN_A, "artifact_sha256": SHA_A}

        guard = ScopeGuard(
            load_context_fn=_load_ctx,
            resolve_context_fn=lambda cid, uid: _load_ctx(501, uid),
            publication_loader=_missing_status_pub,
        )
        # bool session_id must be rejected with 403
        with pytest.raises(AppException) as exc:
            await guard.authorize(user_id=101, role="student", session_id=True)  # type: ignore[arg-type]
        assert exc.value.http_status == 403

        # Missing rag_status must fail-closed (not bind artifact)
        scope = await guard.authorize(user_id=101, role="student", session_id=501)
        assert scope.artifact_sha256 is None
        assert scope.generation is None

    @pytest.mark.asyncio
    async def test_budget_breaker_preserves_step_name_inside_total_budget(self) -> None:
        import asyncio

        from app.ai_engine.harness import BudgetBreaker, BudgetExceededError

        breaker = BudgetBreaker(total_timeout_s=1.0, step_timeouts={"retrieve": 0.03})

        async def _slow_retrieve() -> None:
            await asyncio.sleep(0.2)

        with pytest.raises(BudgetExceededError) as exc:
            async with breaker.total_budget():
                await breaker.run_step("retrieve", _slow_retrieve())
        assert exc.value.step_name == "retrieve"

    @pytest.mark.asyncio
    async def test_retriever_blocks_cross_user_internal_masked_video_and_preserves_degraded_on_empty_recovery(
        self,
    ) -> None:
        from app.ai_engine.retrievers import MultiSourceRetriever
        from app.ai_engine.schemas import StudyScope
        from app.core.providers import EmbeddingResult, RerankResult

        scope = StudyScope(
            role_bucket="student",
            user_id=101,
            series_id=3189,
            series_code="CS101",
            session_id=501,
            video_id=901,
            artifact_sha256=SHA_A,
            generation=GEN_A,
        )

        class _Embedder:
            async def embed(self, texts: list[str]) -> EmbeddingResult:
                return EmbeddingResult(vectors=[_unit_vec(9)], dim=1024, backend="local_bge_m3", model="bge-m3")

        class _Reranker:
            async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
                return RerankResult(
                    scores=[0.8 for _ in documents],
                    evaluated_count=len(documents),
                    truncated_docs=0,
                    backend="local_gpu",
                )

        def _adversarial_milvus(*args, **kwargs) -> list[dict]:
            return [
                # Cross-user private note masquerading in same series_code
                {
                    "chunk_id": "leak_other_user",
                    "content": "用户999的私密笔记",
                    "tenant_id": "user_999",
                    "content_type": "doc_chunk",
                    "series_code": "CS101",
                    "internal": False,
                },
                # Internal doc for student
                {
                    "chunk_id": "leak_internal",
                    "content": "内部运维文档",
                    "tenant_id": "course_public",
                    "content_type": "doc_chunk",
                    "series_code": "CS101",
                    "internal": True,
                },
                # Top-level video_id=0 masking metadata video_id=777
                {
                    "chunk_id": "leak_masked_video",
                    "content": "其他视频片段",
                    "tenant_id": "course_public",
                    "content_type": "doc_chunk",
                    "series_code": "CS101",
                    "video_id": 0,
                    "metadata": {"video_id": 777, "series_id": 9999, "distill_artifact_sha256": SHA_B},
                },
            ]

        async def _bad_artifact_loader(video_id: int, expected_sha: str) -> dict:
            # Missing artifact_sha256 -> fail-closed refuse recovery, must still set degraded_reason
            return {
                "transcript": {
                    "segments": [{"start": "invalid", "end": float("nan"), "text": "畸形时间戳"}]
                }
            }

        async def _chapters(sc: StudyScope) -> list[dict]:
            return [{"title": "快速排序章节", "start": 10.0, "summary": "分治排序算法讲解"}]

        retriever = MultiSourceRetriever(
            embedder=_Embedder(),
            reranker=_Reranker(),
            milvus_search_fn=_adversarial_milvus,
            artifact_loader=_bad_artifact_loader,
            chapter_loader=_chapters,
        )
        res = await retriever.retrieve("快速排序", scope=scope, top_k=5)
        # All 3 adversarial Milvus leaks stripped; recovery refused due to missing sha256; chapter hit preserved; degraded_reason MUST NOT be None
        assert all(c.source == "chapter_tree" for c in res.chunks)
        assert len(res.chunks) == 1
        assert res.degraded_reason is not None
        assert "sha_mismatch" in res.degraded_reason

    @pytest.mark.asyncio
    async def test_cache_blocks_empty_dict_private_citation_and_videoless_session_collision(self) -> None:
        from app.ai_engine.schemas import StudyScope
        from app.ai_engine.semantic_cache import SemanticCache

        redis = _InMemoryRedis()
        s1 = StudyScope(role_bucket="student", user_id=101, series_id=3189, session_id=501)
        s2 = StudyScope(role_bucket="student", user_id=101, series_id=3189, session_id=502)
        assert s1.scope_digest != s2.scope_digest

        cache = SemanticCache(redis_client=redis, embedder=None)
        # Empty dict citation MUST be rejected
        assert await cache.store(scope=s1, query="q1", answer="ans", citations=[{}]) is False
        # Private-tenant citation MUST be rejected from shared cache
        assert (
            await cache.store(
                scope=s1,
                query="q2",
                answer="ans",
                citations=[{"chunk_id": "c1", "tenant_id": "user_101"}],
            )
            is False
        )
        assert redis.kv == {}






