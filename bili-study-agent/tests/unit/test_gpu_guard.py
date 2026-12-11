"""Unit tests for GpuResourceGuard, EmbeddingProvider, and RerankProvider (T05)."""
from __future__ import annotations

import asyncio
import threading
import time

import pytest

from app.core.gpu_guard import (
    DEFAULT_PYTORCH_CUDA_ALLOC_CONF,
    OFFLINE_LEASE_KEY,
    OFFLINE_LEASE_TTL_SECONDS,
    RERANK_IDLE_EVICT_SECONDS,
    RERANK_MAX_DOC_CHARS,
    RERANK_MAX_DOCS,
    GpuResourceGuard,
    OfflineLeaseBusyError,
    configure_cuda_allocator,
)


def test_configure_cuda_allocator_sets_default_without_clobbering_existing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
    applied = configure_cuda_allocator()
    assert applied == "expandable_segments:True,max_split_size_mb:128"
    assert applied == DEFAULT_PYTORCH_CUDA_ALLOC_CONF

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")
    preserved = configure_cuda_allocator()
    assert preserved == "max_split_size_mb:64"


def test_concurrent_gpu_calls_run_serialized_off_event_loop_with_low_latency_heartbeats() -> None:
    async def _run() -> None:
        guard = GpuResourceGuard()
        main_tid = threading.get_ident()
        worker_tids: set[int] = set()
        active = 0
        max_active = 0
        state_lock = threading.Lock()

        def _blocking_gpu_work(idx: int) -> int:
            nonlocal active, max_active
            with state_lock:
                active += 1
                max_active = max(max_active, active)
                worker_tids.add(threading.get_ident())
            time.sleep(0.03)
            with state_lock:
                active -= 1
            return idx * 2

        latencies_ms: list[float] = []

        async def _measure_event_loop_probes() -> None:
            for _ in range(15):
                t0 = time.perf_counter()
                await asyncio.sleep(0.002)
                latencies_ms.append((time.perf_counter() - t0 - 0.002) * 1000.0)

        try:
            gpu_tasks = [asyncio.create_task(guard.run_gpu(_blocking_gpu_work, i)) for i in range(10)]
            probe_task = asyncio.create_task(_measure_event_loop_probes())
            results = await asyncio.gather(*gpu_tasks)
            await probe_task
        finally:
            await guard.aclose()

        assert results == [i * 2 for i in range(10)]
        assert max_active == 1
        assert len(worker_tids) == 1
        assert main_tid not in worker_tids

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))
        assert sorted_lat[p95_idx] < 25.0, f"Event loop blocked: P95 jitter={sorted_lat[p95_idx]:.2f}ms"

    asyncio.run(_run())


def test_rerank_truncates_to_top_20_and_caps_document_length() -> None:
    async def _run() -> None:
        observed_docs: list[str] = []

        def _fake_rerank(query: str, docs: list[str]) -> list[float]:
            observed_docs.extend(docs)
            return [float(len(docs) - i) for i in range(len(docs))]

        guard = GpuResourceGuard(rerank_fn=_fake_rerank)
        try:
            docs = [f"doc-{i}-" + ("x" * (RERANK_MAX_DOC_CHARS + 500)) for i in range(50)]
            result = await guard.rerank("什么是快速排序？", docs)
        finally:
            await guard.aclose()

        assert RERANK_MAX_DOCS == 20
        assert len(observed_docs) == 20
        assert all(len(d) <= RERANK_MAX_DOC_CHARS for d in observed_docs)
        assert result.evaluated_count == 20
        assert result.truncated_docs == 30
        assert len(result.scores) == 20
        assert result.channel == "local_gpu"

    asyncio.run(_run())


def test_reranker_auto_evicts_after_180s_idle_using_injected_clock() -> None:
    async def _run() -> None:
        now = [1000.0]
        evict_calls = [0]

        def _fake_rerank(query: str, docs: list[str]) -> list[float]:
            return [1.0 for _ in docs]

        def _fake_evict() -> bool:
            evict_calls[0] += 1
            return True

        guard = GpuResourceGuard(
            clock=lambda: now[0],
            rerank_fn=_fake_rerank,
            reranker_evict_fn=_fake_evict,
            reranker_loaded_fn=lambda: evict_calls[0] == 0,
        )
        try:
            assert RERANK_IDLE_EVICT_SECONDS == 180.0
            await guard.rerank("q", ["a", "b"])
            assert guard.snapshot()["reranker_loaded"] is True

            now[0] = 1000.0 + 179.0
            assert await guard.maybe_evict_idle_reranker() is False
            assert evict_calls[0] == 0

            now[0] = 1000.0 + 180.0
            assert await guard.maybe_evict_idle_reranker() is True
            assert evict_calls[0] == 1
            assert guard.snapshot()["reranker_loaded"] is False

            # Idempotent when already evicted
            now[0] = 1000.0 + 400.0
            assert await guard.maybe_evict_idle_reranker() is False
            assert evict_calls[0] == 1
        finally:
            await guard.aclose()

    asyncio.run(_run())


class _InMemoryLeaseRedis:
    """Minimal async Redis surface implementing SET NX EX, GET, TTL, EVAL for unit-level lease tests."""

    def __init__(self) -> None:
        self.store: dict[str, tuple[str, int]] = {}

    async def set(self, key: str, value: str, *, nx: bool = False, ex: int | None = None) -> bool | None:
        if nx and key in self.store:
            return None
        self.store[key] = (value, int(ex or -1))
        return True

    async def get(self, key: str) -> str | None:
        entry = self.store.get(key)
        return entry[0] if entry is not None else None

    async def ttl(self, key: str) -> int:
        entry = self.store.get(key)
        return entry[1] if entry is not None else -2

    async def eval(self, script: str, numkeys: int, key: str, token: str) -> int:
        assert numkeys == 1
        entry = self.store.get(key)
        if entry is not None and entry[0] == token:
            del self.store[key]
            return 1
        return 0


def test_offline_exclusive_acquires_redis_lease_evicts_reranker_and_blocks_contenders() -> None:
    async def _run() -> None:
        redis = _InMemoryLeaseRedis()
        evict_calls = [0]

        def _fake_evict() -> bool:
            evict_calls[0] += 1
            return True

        guard = GpuResourceGuard(
            reranker_evict_fn=_fake_evict,
            reranker_loaded_fn=lambda: evict_calls[0] == 0,
        )
        try:
            assert OFFLINE_LEASE_KEY == "edu:gpu:offline_lease"
            assert OFFLINE_LEASE_TTL_SECONDS == 600
            assert await guard.is_offline_lease_active(redis_client=redis) is False

            async with guard.offline_exclusive(redis_client=redis, holder="faster-whisper"):
                assert evict_calls[0] == 1
                assert await guard.is_offline_lease_active(redis_client=redis) is True
                assert await redis.ttl(OFFLINE_LEASE_KEY) == 600
                assert guard.snapshot(offline_lease_ttl=600)["channel_mode"] == "offline_bypass"

                # Second contender must be rejected with OfflineLeaseBusyError
                with pytest.raises(OfflineLeaseBusyError):
                    async with guard.offline_exclusive(redis_client=redis, holder="mineru"):
                        pass

            # Released cleanly on exit
            assert await guard.is_offline_lease_active(redis_client=redis) is False
            assert await redis.get(OFFLINE_LEASE_KEY) is None
        finally:
            await guard.aclose()

    asyncio.run(_run())


def test_offline_exclusive_does_not_delete_lease_stolen_by_another_holder() -> None:
    async def _run() -> None:
        redis = _InMemoryLeaseRedis()
        guard = GpuResourceGuard(reranker_evict_fn=lambda: False)
        try:
            async with guard.offline_exclusive(redis_client=redis, holder="worker-a"):
                # Simulate TTL expiry + worker-b taking the lease before worker-a exits
                redis.store[OFFLINE_LEASE_KEY] = ("worker-b:other-token", 600)
            # Worker-a's Lua release must NOT delete worker-b's token
            assert await redis.get(OFFLINE_LEASE_KEY) == "worker-b:other-token"
        finally:
            await guard.aclose()

    asyncio.run(_run())


def test_embedder_bypasses_to_same_space_cloud_during_offline_lease_and_validates_1024_dim() -> None:
    import httpx

    from app.core.providers import EmbeddingProvider, LocalOrCloudEmbedder

    async def _run() -> None:
        redis = _InMemoryLeaseRedis()
        local_called = [0]
        cloud_called = [0]

        def _local_embed(texts: list[str]) -> list[list[float]]:
            local_called[0] += 1
            return [[0.1] * 1024 for _ in texts]

        def _cloud_handler(request: httpx.Request) -> httpx.Response:
            cloud_called[0] += 1
            return httpx.Response(
                200,
                json={"data": [{"index": 0, "embedding": [0.25] * 1024}]},
            )

        guard = GpuResourceGuard(embed_fn=_local_embed, reranker_evict_fn=lambda: False)
        embedder = LocalOrCloudEmbedder(
            gpu_guard=guard,
            cloud_base_url="https://api.siliconflow.cn/v1",
            cloud_api_key="sk-test-embed",
            cloud_model="BAAI/bge-m3",
            transport=httpx.MockTransport(_cloud_handler),
            redis_client=redis,
        )
        assert isinstance(embedder, EmbeddingProvider)
        try:
            async with guard.offline_exclusive(redis_client=redis, holder="mineru"):
                res = await embedder.embed(["线性代数特征值"])
            assert local_called[0] == 0
            assert cloud_called[0] == 1
            assert res.dim == 1024
            assert len(res.vectors) == 1 and len(res.vectors[0]) == 1024
            assert res.backend == "cloud_bge_m3"
            assert res.degraded_reason == "offline_lease_cloud_bypass"
        finally:
            await embedder.aclose()
            await guard.aclose()

    asyncio.run(_run())


def test_embedder_bypasses_to_local_cpu_bge_m3_when_no_cloud_configured_during_offline_lease() -> None:
    from app.core.providers import LocalOrCloudEmbedder

    async def _run() -> None:
        redis = _InMemoryLeaseRedis()
        gpu_called = [0]
        cpu_called = [0]

        def _gpu_embed(texts: list[str]) -> list[list[float]]:
            gpu_called[0] += 1
            return [[0.1] * 1024 for _ in texts]

        def _cpu_embed(texts: list[str]) -> list[list[float]]:
            cpu_called[0] += 1
            return [[0.5] * 1024 for _ in texts]

        guard = GpuResourceGuard(embed_fn=_gpu_embed, reranker_evict_fn=lambda: False)
        embedder = LocalOrCloudEmbedder(
            gpu_guard=guard,
            cloud_base_url="",
            cloud_api_key="",
            cpu_embed_fn=_cpu_embed,
            redis_client=redis,
        )
        try:
            async with guard.offline_exclusive(redis_client=redis, holder="faster-whisper"):
                res = await embedder.embed(["二叉树前序遍历"])
            assert gpu_called[0] == 0
            assert cpu_called[0] == 1
            assert res.dim == 1024
            assert res.backend == "cpu_bge_m3"
            assert res.degraded_reason == "offline_lease_cpu_bypass"
        finally:
            await embedder.aclose()
            await guard.aclose()

    asyncio.run(_run())


def test_embedder_enforces_vec_lock_rejects_wrong_dim_and_forbids_pseudo_vectors() -> None:
    import httpx

    from app.core.providers import LocalOrCloudEmbedder, VectorSpaceLockError

    async def _run() -> None:
        # 1) Wrong dimension from local encoder must raise VectorSpaceLockError (never pad/trim)
        guard_bad = GpuResourceGuard(embed_fn=lambda texts: [[0.1] * 768 for _ in texts])
        embedder_bad = LocalOrCloudEmbedder(
            gpu_guard=guard_bad,
            cloud_base_url="",
            cloud_api_key="",
            cpu_embed_fn=lambda texts: (_ for _ in ()).throw(RuntimeError("cpu unavailable")),
        )
        try:
            with pytest.raises(VectorSpaceLockError):
                await embedder_bad.embed(["测试维度校验"])
        finally:
            await embedder_bad.aclose()
            await guard_bad.aclose()

        # 2) Wrong dimension from cloud encoder must raise VectorSpaceLockError
        redis = _InMemoryLeaseRedis()
        guard_cloud = GpuResourceGuard(reranker_evict_fn=lambda: False)
        embedder_cloud = LocalOrCloudEmbedder(
            gpu_guard=guard_cloud,
            cloud_base_url="https://api.siliconflow.cn/v1",
            cloud_api_key="sk-test",
            cloud_model="BAAI/bge-m3",
            transport=httpx.MockTransport(
                lambda req: httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.1] * 512}]})
            ),
            cpu_embed_fn=lambda texts: (_ for _ in ()).throw(RuntimeError("cpu unavailable")),
            redis_client=redis,
        )
        try:
            async with guard_cloud.offline_exclusive(redis_client=redis, holder="mineru"):
                with pytest.raises(VectorSpaceLockError):
                    await embedder_cloud.embed(["测试云端维度校验"])
        finally:
            await embedder_cloud.aclose()
            await guard_cloud.aclose()

    asyncio.run(_run())


def test_reranker_bypasses_to_rrf_or_cloud_without_500_during_offline_lease() -> None:
    from app.core.providers import LocalOrCloudReranker, RerankProvider

    async def _run() -> None:
        redis = _InMemoryLeaseRedis()
        local_called = [0]

        def _local_rerank(query: str, docs: list[str]) -> list[float]:
            local_called[0] += 1
            return [1.0 for _ in docs]

        guard = GpuResourceGuard(rerank_fn=_local_rerank, reranker_evict_fn=lambda: False)
        reranker = LocalOrCloudReranker(
            gpu_guard=guard,
            cloud_url="",
            cloud_api_key="",
            redis_client=redis,
        )
        assert isinstance(reranker, RerankProvider)
        try:
            docs = [f"doc-{i}" for i in range(30)]
            async with guard.offline_exclusive(redis_client=redis, holder="faster-whisper"):
                res = await reranker.rerank("梯度下降原理", docs)
            assert local_called[0] == 0
            assert res.backend == "rrf_passthrough"
            assert res.degraded_reason == "offline_lease_rrf_bypass"
            assert res.evaluated_count == 20
            assert res.truncated_docs == 10
            assert len(res.scores) == 20
            # Strictly monotonically decreasing RRF scores preserving upstream rank order
            assert all(res.scores[i] > res.scores[i + 1] for i in range(len(res.scores) - 1))
        finally:
            await reranker.aclose()
            await guard.aclose()

    asyncio.run(_run())


def test_infra_snapshot_exposes_readonly_gpu_section() -> None:
    from app.admin.infra import service as infra_service

    async def _run() -> None:
        gpu_part = await infra_service.collect_gpu_snapshot()
        assert isinstance(gpu_part, dict)
        assert gpu_part["available"] is True
        for key in (
            "cuda_available",
            "allocated_mb",
            "reserved_mb",
            "peak_allocated_mb",
            "total_mb",
            "bge_m3_loaded",
            "reranker_loaded",
            "offline_lease_active",
            "channel_mode",
            "allocator_conf",
        ):
            assert key in gpu_part, f"Missing GPU snapshot field: {key}"

    asyncio.run(_run())


def test_interrogate_non_bge_cloud_model_is_never_used_as_same_space_bypass() -> None:
    import httpx

    from app.core.providers import LocalOrCloudEmbedder

    async def _run() -> None:
        redis = _InMemoryLeaseRedis()
        cloud_called = [0]
        cpu_called = [0]

        def _cloud_handler(request: httpx.Request) -> httpx.Response:
            cloud_called[0] += 1
            return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.2] * 1024}]})

        def _cpu_embed(texts: list[str]) -> list[list[float]]:
            cpu_called[0] += 1
            return [[0.3] * 1024 for _ in texts]

        guard = GpuResourceGuard(reranker_evict_fn=lambda: False)
        embedder = LocalOrCloudEmbedder(
            gpu_guard=guard,
            cloud_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
            cloud_api_key="sk-foreign",
            cloud_model="text-embedding-v3",  # NOT BGE-M3!
            cpu_embed_fn=_cpu_embed,
            transport=httpx.MockTransport(_cloud_handler),
            redis_client=redis,
        )
        try:
            async with guard.offline_exclusive(redis_client=redis, holder="whisper"):
                res = await embedder.embed(["异源模型禁止混用"])
            assert cloud_called[0] == 0
            assert cpu_called[0] == 1
            assert res.backend == "cpu_bge_m3"
            assert res.degraded_reason == "offline_lease_cpu_bypass"
        finally:
            await embedder.aclose()
            await guard.aclose()

    asyncio.run(_run())


def test_interrogate_zero_and_nan_vectors_are_rejected_by_vec_lock() -> None:
    from app.core.providers import LocalOrCloudEmbedder, VectorSpaceLockError

    async def _run() -> None:
        for bad_vec in ([0.0] * 1024, [float("nan")] + [0.1] * 1023, [float("inf")] + [0.1] * 1023):
            guard = GpuResourceGuard(embed_fn=lambda texts, v=bad_vec: [list(v) for _ in texts])
            embedder = LocalOrCloudEmbedder(
                gpu_guard=guard,
                cloud_base_url="",
                cloud_api_key="",
                cpu_embed_fn=lambda texts: (_ for _ in ()).throw(RuntimeError("cpu unavailable")),
            )
            try:
                with pytest.raises(VectorSpaceLockError):
                    await embedder.embed(["脏向量拦截"])
            finally:
                await embedder.aclose()
                await guard.aclose()

    asyncio.run(_run())


def test_interrogate_offline_lease_releases_cleanly_even_if_evict_raises() -> None:
    async def _run() -> None:
        redis = _InMemoryLeaseRedis()

        def _boom() -> bool:
            raise RuntimeError("cuda sync failure")

        guard = GpuResourceGuard(reranker_evict_fn=_boom)
        try:
            with pytest.raises(RuntimeError, match="cuda sync failure"):
                async with guard.offline_exclusive(redis_client=redis, holder="mineru"):
                    pass
            # Lease key and local flag must both be cleaned up
            assert await redis.get(OFFLINE_LEASE_KEY) is None
            assert await guard.is_offline_lease_active(redis_client=redis) is False
        finally:
            await guard.aclose()

    asyncio.run(_run())


def test_interrogate_reranker_top_k_above_20_is_still_hard_capped_to_20() -> None:
    from app.core.providers import LocalOrCloudReranker

    async def _run() -> None:
        seen_len = [0]

        def _local_rerank(query: str, docs: list[str]) -> list[float]:
            seen_len[0] = len(docs)
            return [1.0 for _ in docs]

        guard = GpuResourceGuard(rerank_fn=_local_rerank)
        reranker = LocalOrCloudReranker(gpu_guard=guard)
        try:
            res = await reranker.rerank("q", [f"d{i}" for i in range(45)], top_k=50)
            assert seen_len[0] == 20
            assert res.evaluated_count == 20
            assert res.truncated_docs == 25
        finally:
            await reranker.aclose()
            await guard.aclose()

    asyncio.run(_run())


def test_interrogate_snapshot_reflects_external_reranker_reload_after_eviction() -> None:
    async def _run() -> None:
        loaded = [True]

        def _evict() -> bool:
            loaded[0] = False
            return True

        guard = GpuResourceGuard(
            reranker_evict_fn=_evict,
            reranker_loaded_fn=lambda: loaded[0],
        )
        try:
            assert guard.snapshot()["reranker_loaded"] is True
            assert await guard.evict_reranker() is True
            assert guard.snapshot()["reranker_loaded"] is False
            # External legacy path reloads Reranker singleton directly
            loaded[0] = True
            assert guard.snapshot()["reranker_loaded"] is True
        finally:
            await guard.aclose()

    asyncio.run(_run())


def test_interrogate_cross_process_offline_lease_proactively_evicts_resident_reranker() -> None:
    async def _run() -> None:
        redis = _InMemoryLeaseRedis()
        # Simulate another process (e.g., faster-whisper CLI) holding edu:gpu:offline_lease
        await redis.set(OFFLINE_LEASE_KEY, "external-whisper-worker:abc123", nx=True, ex=600)

        loaded = [True]
        evict_calls = [0]

        def _evict() -> bool:
            evict_calls[0] += 1
            loaded[0] = False
            return True

        guard = GpuResourceGuard(
            reranker_evict_fn=_evict,
            reranker_loaded_fn=lambda: loaded[0],
            redis_client_factory=lambda: redis,
        )
        try:
            assert await guard.is_offline_lease_active() is True
            assert evict_calls[0] == 1
            assert loaded[0] is False
        finally:
            await guard.aclose()

    asyncio.run(_run())
