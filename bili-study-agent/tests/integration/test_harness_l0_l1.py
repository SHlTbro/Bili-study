"""Real-VM integration tests for EduHarness (T06) against 192.168.85.101 Redis/Milvus/MySQL."""
from __future__ import annotations

import math
import time
import uuid

import pytest
import redis.asyncio as aioredis

from app.ai_engine.audit_writer import AsyncAuditWriter, ensure_audit_schema
from app.ai_engine.harness import ComplexityRouter, EduHarness, ScopeGuard
from app.ai_engine.retrievers import MultiSourceRetriever
from app.ai_engine.schemas import AuditRecord, RouteTier, StudyScope
from app.ai_engine.semantic_cache import SemanticCache
from app.common.exceptions import AppException
from app.config import settings
from app.core.providers import EmbeddingResult, RerankResult
from app.database import close_mysql, execute_write, fetch_all, fetch_one, init_mysql


SHA_V1 = "a" * 64
SHA_V2 = "b" * 64
GEN_V1 = "1" * 64


def _unit_vec(seed: int, *, dim: int = 1024, tilt: float = 0.0) -> list[float]:
    vec = [0.0] * dim
    vec[seed % dim] = 1.0
    vec[(seed + 1) % dim] = tilt
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


async def _cleanup_redis_prefix(client: aioredis.Redis, prefix: str) -> int:
    cursor = 0
    deleted = 0
    pattern = f"{prefix}:*"
    while True:
        cursor, keys = await client.scan(cursor=cursor, match=pattern, count=200)
        if keys:
            deleted += int(await client.delete(*keys))
        if cursor == 0:
            break
    return deleted


@pytest.mark.asyncio
async def test_vm_redis_l0a_exact_l0b_int8_isolation_and_dirty_guard() -> None:
    """Real VM Redis: L0a 0ms exact (skip BGE-M3), L0b cos>=0.935 (<110ms), version invalidation, dirty guard."""
    prefix = f"edu:sc:t06test:{uuid.uuid4().hex[:8]}"
    client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    embed_calls: list[str] = []

    class _ParaphraseEmbedder:
        async def embed(self, texts: list[str]) -> EmbeddingResult:
            embed_calls.append(texts[0])
            text = texts[0]
            if "快速排序" in text or "快排" in text:
                tilt = 0.0 if "快排" in text else 0.12  # cos ~ 0.992 >= 0.935
                vec = _unit_vec(17, tilt=tilt)
            else:
                vec = _unit_vec(511, tilt=0.0)
            return EmbeddingResult(vectors=[vec], dim=1024, backend="local_bge_m3", model="bge-m3")

    scope_v1 = StudyScope(
        role_bucket="student",
        user_id=101,
        series_id=3189,
        series_code="CS101",
        session_id=501,
        video_id=901,
        artifact_sha256=SHA_V1,
        generation=GEN_V1,
        tutor_mode="socratic",
    )
    scope_v2 = scope_v1.model_copy(update={"artifact_sha256": SHA_V2})
    scope_other_course = scope_v1.model_copy(update={"series_id": 3190})
    citations = [{"video_id": 901, "start_ms": 12000, "end_ms": 45000, "source_window_id": 1}]

    try:
        assert await client.ping() is True
        cache = SemanticCache(redis_client=client, embedder=_ParaphraseEmbedder(), key_prefix=prefix)

        # Degraded & 0-citation answers must never be written to real VM Redis
        assert (
            await cache.store(
                scope=scope_v1,
                query="降级查询",
                answer="降级回答",
                citations=citations,
                degraded_reason="milvus_zero_recall_transcript_bm25_recovery",
            )
            is False
        )
        assert (
            await cache.store(scope=scope_v1, query="无引用查询", answer="无引用回答", citations=[])
            is False
        )

        # Store clean cited answer
        assert (
            await cache.store(
                scope=scope_v1,
                query="快排时间复杂度是多少？",
                answer="快速排序平均时间复杂度为 O(n log n) [1]。",
                citations=citations,
            )
            is True
        )

        # L0a Exact hit: 0 embedder calls (skips BGE-M3), fast RTT
        embed_calls.clear()
        exact = await cache.lookup(scope=scope_v1, query="快排时间复杂度是多少")
        assert exact.hit is True
        assert exact.layer == "L0a_exact"
        assert exact.similarity == 1.0
        assert len(embed_calls) == 0
        assert exact.latency_ms < 110.0

        # L0b Int8 paraphrase hit: cos >= 0.935, < 110ms, 0 LLM tokens
        para = await cache.lookup(scope=scope_v1, query="请问快速排序的平均时间复杂度怎么算？")
        assert para.hit is True
        assert para.layer == "L0b_int8"
        assert para.similarity >= 0.935
        assert para.latency_ms < 110.0
        assert len(embed_calls) == 1

        # Version upgrade (artifact_sha256 change) naturally invalidates old cache
        assert (await cache.lookup(scope=scope_v2, query="快排时间复杂度是多少")).hit is False
        # Cross-course isolation
        assert (await cache.lookup(scope=scope_other_course, query="快排时间复杂度是多少")).hit is False
    finally:
        await _cleanup_redis_prefix(client, prefix)
        await client.aclose()


@pytest.mark.asyncio
async def test_vm_redis_100_int8_cache_entries_memory_delta_under_1_2mb() -> None:
    """Real VM Redis acceptance: 100 Int8 semantic cache entries consume < 1.2 MB memory."""
    prefix = f"edu:sc:t06mem:{uuid.uuid4().hex[:8]}"
    client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)
    citations = [{"video_id": 901, "start_ms": 10000, "end_ms": 42000, "source_window_id": 2}]

    try:
        assert await client.ping() is True
        cache = SemanticCache(redis_client=client, embedder=None, key_prefix=prefix, bucket_limit=50)

        before_info = await client.info("memory")
        used_before = int(before_info["used_memory"])

        # Write 100 Int8 entries across 2 video scopes (50 per bucket -> 100 exact keys + 2x50 Int8 bucket entries)
        for video_idx in range(2):
            scope = StudyScope(
                role_bucket="student",
                user_id=101,
                series_id=3189,
                session_id=501 + video_idx,
                video_id=901 + video_idx,
                artifact_sha256=SHA_V1,
                generation=GEN_V1,
                tutor_mode="standard",
            )
            for i in range(50):
                ok = await cache.store(
                    scope=scope,
                    query=f"视频{video_idx}第{i}个知识点问题是什么？",
                    answer=f"这是视频{video_idx}第{i}个知识点的证据锚定回答，核心原理清晰 [1]。",
                    citations=citations,
                    query_vector=_unit_vec(video_idx * 100 + i, tilt=0.05),
                )
                assert ok is True

        after_info = await client.info("memory")
        used_after = int(after_info["used_memory"])
        delta_bytes = max(0, used_after - used_before)

        # Also measure exact sum of MEMORY USAGE for all created test keys
        cursor = 0
        key_bytes_total = 0
        key_count = 0
        while True:
            cursor, keys = await client.scan(cursor=cursor, match=f"{prefix}:*", count=200)
            for k in keys:
                usage = await client.memory_usage(k)
                if usage is not None:
                    key_bytes_total += int(usage)
                    key_count += 1
            if cursor == 0:
                break

        limit_bytes = int(1.2 * 1024 * 1024)  # 1.2 MB = 1,258,291 bytes
        print(
            f"\n[VM Redis Memory Proof] keys={key_count}, exact_key_bytes={key_bytes_total} "
            f"({key_bytes_total / (1024 * 1024):.3f} MB), info_delta_bytes={delta_bytes} "
            f"({delta_bytes / (1024 * 1024):.3f} MB), limit={limit_bytes} (1.200 MB)"
        )
        assert key_count == 102  # 100 L0a exact keys + 2 L0b Int8 buckets (50 entries each)
        assert key_bytes_total < limit_bytes
        assert delta_bytes < limit_bytes
    finally:
        await _cleanup_redis_prefix(client, prefix)
        await client.aclose()


@pytest.mark.asyncio
async def test_vm_milvus_zero_recall_triggers_transcript_bm25_recovery_and_blocks_cache_write() -> None:
    """Real VM Milvus hybrid_search returning 0 rows triggers ms-level transcript BM25 recovery."""
    prefix = f"edu:sc:t06milvus:{uuid.uuid4().hex[:8]}"
    redis_client = aioredis.from_url(settings.REDIS_URL, decode_responses=True)

    # Use an isolated synthetic video/artifact identity guaranteed to have 0 vectors in live VM Milvus
    scope = StudyScope(
        role_bucket="student",
        user_id=101,
        series_id=999901,
        series_code="T06_ZERO_RECALL_PROBE",
        session_id=999901,
        video_id=999901,
        artifact_sha256=SHA_V1,
        generation=GEN_V1,
    )

    class _UnitEmbedder:
        async def embed(self, texts: list[str]) -> EmbeddingResult:
            return EmbeddingResult(vectors=[_unit_vec(3)], dim=1024, backend="local_bge_m3", model="bge-m3")

    class _PassReranker:
        async def rerank(self, query: str, documents: list[str], *, top_k: int | None = None) -> RerankResult:
            return RerankResult(
                scores=[1.0 for _ in documents],
                evaluated_count=len(documents),
                truncated_docs=0,
                backend="local_gpu",
            )

    async def _ready_artifact_loader(video_id: int, expected_sha256: str) -> dict:
        assert video_id == 999901
        assert expected_sha256 == SHA_V1
        return {
            "artifact_sha256": SHA_V1,
            "source": {"title": "图论与拓扑排序"},
            "transcript": {
                "segments": [
                    {"start": 0.0, "end": 20.0, "text": "本节讲解有向无环图 DAG 的基本性质。"},
                    {"start": 20.0, "end": 42.0, "text": "拓扑排序使用 Kahn 算法维护入度为 0 的队列。"},
                    {"start": 45.0, "end": 75.0, "text": "如果最终输出的节点数小于总节点数，说明图中存在环。"},
                ]
            },
        }

    try:
        retriever = MultiSourceRetriever(
            embedder=_UnitEmbedder(),
            reranker=_PassReranker(),
            # Default milvus_search_fn hits real VM Milvus 192.168.85.101:19530
            artifact_loader=_ready_artifact_loader,
        )
        t0 = time.perf_counter()
        result = await retriever.retrieve("Kahn 算法如何做拓扑排序？", scope=scope, top_k=3)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert result.raw_milvus_count == 0
        assert result.recovered_from_transcript is True
        assert result.degraded_reason == "milvus_zero_recall_transcript_bm25_recovery"
        assert len(result.chunks) >= 1
        assert "Kahn" in result.chunks[0].content
        assert result.chunks[0].start_ms == 0
        assert result.chunks[0].end_ms == 42_000

        # Ensure degraded recovery result is strictly refused by real VM Redis SemanticCache
        cache = SemanticCache(redis_client=redis_client, embedder=_UnitEmbedder(), key_prefix=prefix)
        stored = await cache.store(
            scope=scope,
            query="Kahn 算法如何做拓扑排序？",
            answer="拓扑排序使用 Kahn 算法维护入度为 0 的队列 [1]。",
            citations=[{"video_id": 999901, "start_ms": 0, "end_ms": 42000}],
            degraded_reason=result.degraded_reason,
        )
        assert stored is False
        print(f"\n[VM Milvus 0-Recall Recovery Proof] elapsed={elapsed_ms:.1f}ms, chunks={len(result.chunks)}")
    finally:
        await _cleanup_redis_prefix(redis_client, prefix)
        await redis_client.aclose()


@pytest.mark.asyncio
async def test_vm_mysql_audit_writer_and_scope_guard_403() -> None:
    """Real VM MySQL: idempotent ai_engine_audit_log batch insert + ScopeGuard unenrolled HTTP 403."""
    await init_mysql()
    audit_ids: list[str] = []
    try:
        # 1) Idempotent DDL & async batch audit write to ai_engine_audit_log
        await ensure_audit_schema()
        writer = AsyncAuditWriter(batch_size=2, flush_interval_s=0.05)
        writer.start()
        for idx in range(2):
            rec = AuditRecord(
                user_id=999901,
                role_bucket="student",
                series_id=3189,
                session_id=501,
                video_id=901,
                artifact_sha256=SHA_V1,
                tutor_mode="standard",
                query=f"t06_integration_audit_{idx}",
                route_tier=RouteTier.L0,
                cache_layer="L0a_exact",
                retrieved_count=0,
                citation_count=1,
                llm_tokens=0,
                latency_ms=3,
            )
            audit_ids.append(rec.audit_id)
            assert writer.enqueue(rec) is True
        await writer.aclose()

        rows = await fetch_all(
            "SELECT audit_id, route_tier, cache_layer, llm_tokens FROM ai_engine_audit_log WHERE audit_id IN (%s, %s)",
            (audit_ids[0], audit_ids[1]),
        )
        assert len(rows) == 2
        assert all(r["route_tier"] == "L0" and r["llm_tokens"] == 0 for r in rows)

        # 2) Real MySQL ScopeGuard: pick an existing active session and verify an unenrolled user gets HTTP 403
        sess_row = await fetch_one(
            "SELECT id FROM series_cohort_session WHERE teaching_status<>'cancelled' ORDER BY id ASC LIMIT 1"
        )
        assert sess_row is not None
        real_session_id = int(sess_row["id"])
        harness = EduHarness(scope_guard=ScopeGuard(), router=ComplexityRouter())
        with pytest.raises(AppException) as exc_info:
            await harness.prepare_turn(
                "这节课讲了什么？",
                user_id=999_999_999,  # Non-enrolled synthetic user id
                role="student",
                session_id=real_session_id,
            )
        assert exc_info.value.http_status == 403
        assert exc_info.value.code == "40330"
    finally:
        if audit_ids:
            await execute_write(
                "DELETE FROM ai_engine_audit_log WHERE audit_id IN (%s, %s)",
                (audit_ids[0], audit_ids[1]),
            )
        await close_mysql()
