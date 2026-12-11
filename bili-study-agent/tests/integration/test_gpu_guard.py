"""Real-hardware integration tests for T05 GpuResourceGuard (RTX 4060 8GB + VM Redis/MySQL)."""
from __future__ import annotations

import asyncio
import time

import pytest
import redis.asyncio as aioredis

# T05: Import gpu_guard before torch so PYTORCH_CUDA_ALLOC_CONF takes effect before CUDA init.
from app.core.gpu_guard import (
    DEFAULT_PYTORCH_CUDA_ALLOC_CONF,
    OFFLINE_LEASE_KEY,
    GpuResourceGuard,
    OfflineLeaseBusyError,
    configure_cuda_allocator,
)

import torch

from app.config import settings
from app.core.providers import LocalOrCloudEmbedder, LocalOrCloudReranker
from app.database import close_mysql, close_redis, fetch_all, fetch_one, init_mysql, init_redis

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Real RTX 4060 CUDA device required for T05 hardware integration tests",
)

PEAK_VRAM_LIMIT_MB = 6.8 * 1024.0  # 6963.2 MB


def _make_real_redis() -> aioredis.Redis:
    return aioredis.from_url(settings.REDIS_URL, decode_responses=True)


def test_real_redis_offline_lease_evicts_reranker_releases_vram_and_bypasses_online_requests() -> None:
    async def _run() -> None:
        configure_cuda_allocator()
        client = _make_real_redis()
        guard = GpuResourceGuard(redis_client_factory=lambda: client)
        reranker = LocalOrCloudReranker(gpu_guard=guard, cloud_url="", cloud_api_key="", redis_client=client)
        await client.delete(OFFLINE_LEASE_KEY)
        try:
            # 1) Load real local Reranker with 50 docs -> hard-capped to Top-20
            docs = [f"数据结构第{i}讲：二叉树与快速排序时间复杂度分析。" + ("背景知识" * 400) for i in range(50)]
            r1 = await reranker.rerank("快速排序的时间复杂度", docs)
            assert r1.backend == "local_gpu"
            assert r1.evaluated_count == 20
            assert r1.truncated_docs == 30
            assert len(r1.scores) == 20

            torch.cuda.synchronize()
            before_reserved_mb = torch.cuda.memory_reserved(0) / (1024.0 * 1024.0)
            before_alloc_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)

            # 2) Acquire real Redis edu:gpu:offline_lease -> auto evict Reranker & flush VRAM
            async with guard.offline_exclusive(redis_client=client, holder="t05-it-whisper"):
                ttl = await client.ttl(OFFLINE_LEASE_KEY)
                assert 500 < ttl <= 600

                torch.cuda.synchronize()
                after_reserved_mb = torch.cuda.memory_reserved(0) / (1024.0 * 1024.0)
                after_alloc_mb = torch.cuda.memory_allocated(0) / (1024.0 * 1024.0)
                released_reserved_mb = before_reserved_mb - after_reserved_mb
                released_alloc_mb = before_alloc_mb - after_alloc_mb
                print(
                    f"\n[T05 VRAM Evict] reserved: {before_reserved_mb:.1f}MB -> {after_reserved_mb:.1f}MB "
                    f"(released {released_reserved_mb:.1f}MB) | "
                    f"allocated: {before_alloc_mb:.1f}MB -> {after_alloc_mb:.1f}MB "
                    f"(released {released_alloc_mb:.1f}MB)"
                )
                assert released_reserved_mb > 1200.0 or released_alloc_mb > 1000.0, (
                    f"Expected >1.2GB VRAM release, got reserved={released_reserved_mb:.1f}MB, "
                    f"alloc={released_alloc_mb:.1f}MB"
                )
                assert guard.snapshot(offline_lease_ttl=ttl)["reranker_loaded"] is False
                assert guard.snapshot(offline_lease_ttl=ttl)["channel_mode"] == "offline_bypass"

                # Online rerank transparently bypasses to RRF without 500
                r_bypass = await reranker.rerank("快速排序", docs[:25])
                assert r_bypass.backend == "rrf_passthrough"
                assert r_bypass.degraded_reason == "offline_lease_rrf_bypass"
                assert r_bypass.evaluated_count == 20
                assert len(r_bypass.scores) == 20

                # Contending offline worker must be blocked by Redis SET NX
                with pytest.raises(OfflineLeaseBusyError):
                    async with guard.offline_exclusive(redis_client=client, holder="t05-it-mineru"):
                        pass

            # 3) Lease released cleanly & on-demand reload works
            assert await client.get(OFFLINE_LEASE_KEY) is None
            r_reload = await reranker.rerank("快速排序", docs[:3])
            assert r_reload.backend == "local_gpu"
            assert len(r_reload.scores) == 3
        finally:
            await client.delete(OFFLINE_LEASE_KEY)
            await reranker.aclose()
            await guard.aclose()
            await client.aclose()

    asyncio.run(_run())


def test_real_rtx4060_concurrent_10_embed_rerank_keeps_mysql_crud_p95_under_25ms_and_peak_vram_under_6_8gb() -> None:
    async def _run() -> None:
        configure_cuda_allocator()
        await init_mysql()
        await init_redis()
        guard = GpuResourceGuard()
        embedder = LocalOrCloudEmbedder(gpu_guard=guard, cloud_base_url="", cloud_api_key="")
        reranker = LocalOrCloudReranker(gpu_guard=guard, cloud_url="", cloud_api_key="")
        try:
            # Warm up singletons once so steady-state concurrency measures inference & event-loop isolation
            warm_emb = await embedder.embed(["预热向量编码"])
            assert warm_emb.dim == 1024
            warm_rk = await reranker.rerank("预热", ["文档一", "文档二"])
            assert warm_rk.backend == "local_gpu"

            torch.cuda.reset_peak_memory_stats(0)

            # Warm MySQL pool connection
            assert await fetch_one("SELECT 1 AS ok") is not None

            mysql_latencies_ms: list[float] = []

            async def _mysql_crud_probes() -> None:
                for _ in range(20):
                    t0 = time.perf_counter()
                    rows = await fetch_all("SELECT id FROM question LIMIT 5")
                    assert isinstance(rows, list)
                    mysql_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    await asyncio.sleep(0.01)

            embed_tasks = [
                asyncio.create_task(embedder.embed([f"并发向量测试第{i}条：操作系统的进程调度与虚拟内存分页"]))
                for i in range(5)
            ]
            rerank_docs = [f"候选文档{j}：快速排序与归并排序对比分析。" for j in range(20)]
            rerank_tasks = [
                asyncio.create_task(reranker.rerank(f"并发重排查询{i}", rerank_docs))
                for i in range(5)
            ]
            probe_task = asyncio.create_task(_mysql_crud_probes())

            emb_results = await asyncio.gather(*embed_tasks)
            rk_results = await asyncio.gather(*rerank_tasks)
            await probe_task

            for er in emb_results:
                assert er.dim == 1024
                assert len(er.vectors) == 1 and len(er.vectors[0]) == 1024
                assert er.backend == "local_bge_m3"
            for rr in rk_results:
                assert rr.backend == "local_gpu"
                assert len(rr.scores) == 20

            sorted_ms = sorted(mysql_latencies_ms)
            p95_idx = min(len(sorted_ms) - 1, int(len(sorted_ms) * 0.95))
            p95_ms = sorted_ms[p95_idx]
            peak_alloc_mb = torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0)
            peak_reserved_mb = torch.cuda.max_memory_reserved(0) / (1024.0 * 1024.0)
            print(
                f"\n[T05 RTX 4060 Stress] 10-way concurrent embed+rerank | "
                f"MySQL CRUD P95={p95_ms:.2f}ms (max={max(sorted_ms):.2f}ms) | "
                f"Peak VRAM allocated={peak_alloc_mb:.1f}MB, reserved={peak_reserved_mb:.1f}MB "
                f"(limit={PEAK_VRAM_LIMIT_MB:.1f}MB)"
            )
            assert p95_ms < 25.0, f"MySQL CRUD P95 {p95_ms:.2f}ms >= 25ms under 10-way GPU concurrency"
            assert peak_reserved_mb < PEAK_VRAM_LIMIT_MB, (
                f"Peak reserved VRAM {peak_reserved_mb:.1f}MB exceeded 6.8GB limit"
            )
            assert peak_alloc_mb < PEAK_VRAM_LIMIT_MB
        finally:
            await guard.evict_reranker()
            await embedder.aclose()
            await reranker.aclose()
            await guard.aclose()
            await close_redis()
            await close_mysql()

    asyncio.run(_run())


def test_real_infra_snapshot_returns_gpu_and_redis_sections() -> None:
    from app.admin.infra import service as infra_service

    async def _run() -> None:
        await init_redis()
        try:
            snap = await infra_service.build_snapshot()
            assert snap["redis"]["available"] is True
            assert snap["gpu"]["available"] is True
            assert snap["gpu"]["cuda_available"] is True
            assert snap["gpu"]["total_mb"] > 4000.0
            assert "expandable_segments:True" in snap["gpu"]["allocator_conf"] or (
                snap["gpu"]["allocator_conf"] == DEFAULT_PYTORCH_CUDA_ALLOC_CONF
            )
        finally:
            await close_redis()

    asyncio.run(_run())
