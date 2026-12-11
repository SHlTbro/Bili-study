"""RTX 4060 8GB GpuResourceGuard and local BGE/Rerank thread isolation (T05)."""
from __future__ import annotations

import asyncio
import functools
import gc
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

from loguru import logger

DEFAULT_PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True,max_split_size_mb:128"
RERANK_MAX_DOCS = 20
RERANK_MAX_DOC_CHARS = 1500
RERANK_IDLE_EVICT_SECONDS = 180.0
OFFLINE_LEASE_KEY = "edu:gpu:offline_lease"
OFFLINE_LEASE_TTL_SECONDS = 600
_RELEASE_LEASE_LUA = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
else
    return 0
end
""".strip()


class OfflineLeaseBusyError(RuntimeError):
    """Raised when edu:gpu:offline_lease is already held by another worker."""


def configure_cuda_allocator(*, force: bool = False) -> str:
    """Inject PYTORCH_CUDA_ALLOC_CONF before the first `import torch`."""
    current = (os.environ.get("PYTORCH_CUDA_ALLOC_CONF") or "").strip()
    if force or not current:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = DEFAULT_PYTORCH_CUDA_ALLOC_CONF
        return DEFAULT_PYTORCH_CUDA_ALLOC_CONF
    return current


# Ensure the allocator configuration is applied at module import time before torch initializes.
configure_cuda_allocator()

_T = TypeVar("_T")


@dataclass(frozen=True)
class RerankGuardResult:
    """Result returned by GpuResourceGuard.rerank()."""

    scores: list[float]
    evaluated_count: int
    truncated_docs: int
    truncated_chars_count: int
    channel: str = "local_gpu"
    degraded_reason: str | None = None


def _default_local_rerank(query: str, docs: list[str]) -> list[float]:
    """Run local bge-reranker-v2-m3 using the process-wide Reranker singleton under inference_mode."""
    import torch

    from app.knowledge.reranker import Reranker

    rk = Reranker.get()
    with torch.inference_mode():
        scores = rk.rerank(query, docs)
    if scores is None:
        raise RuntimeError(f"Local reranker unavailable: {rk.load_error or 'unknown'}")
    return [float(s) for s in scores]


def _default_evict_reranker() -> bool:
    """Thread-safely unload the Reranker singleton and flush CUDA allocator cache."""
    from app.knowledge.reranker import Reranker

    inst = Reranker._instance  # noqa: SLF001 - intentional singleton eviction
    evicted_model = None
    evicted_tokenizer = None
    evicted = False
    if inst is not None:
        with inst._load_lock:  # noqa: SLF001 - serialize against concurrent _load()
            if inst._model is None and inst._tokenizer is None:  # noqa: SLF001
                inst._load_error = None  # noqa: SLF001
            else:
                evicted_model = inst._model  # noqa: SLF001
                evicted_tokenizer = inst._tokenizer  # noqa: SLF001
                inst._model = None  # noqa: SLF001
                inst._tokenizer = None  # noqa: SLF001
                inst._load_error = None  # noqa: SLF001
                evicted = True

    if evicted:
        del evicted_model
        del evicted_tokenizer
        gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001
        logger.warning("[GpuGuard] CUDA cache flush failed during reranker eviction: {}", exc)
    if evicted:
        logger.info("[GpuGuard] Local Reranker evicted and CUDA cache flushed")
    return evicted


def _default_local_embed(texts: list[str]) -> list[list[float]]:
    """Run local BGE-M3 dense encoding reusing the process-wide embedder._get_bge_model() singleton."""
    import torch

    from app.config import settings
    from app.knowledge.importer import embedder

    model = embedder._get_bge_model()  # noqa: SLF001 - intentional singleton reuse
    if model is None:
        raise RuntimeError("Local BGE-M3 model is unavailable")
    with torch.inference_mode():
        out = model.encode(
            texts,
            batch_size=int(getattr(settings, "EMBED_BATCH_SIZE", 8) or 8),
            max_length=8192,
        )
    raw_vecs = out.get("dense_vecs", []) if isinstance(out, dict) else out
    if len(raw_vecs) != len(texts):
        raise RuntimeError(f"Local BGE-M3 returned {len(raw_vecs)} vectors for {len(texts)} texts")
    return embedder._l2_normalize([[float(x) for x in v] for v in raw_vecs])  # noqa: SLF001


def _resolve_redis_client(redis_client: Any | None) -> Any | None:
    if redis_client is not None:
        return redis_client
    try:
        from app.database import get_redis

        return get_redis()
    except Exception:  # noqa: BLE001
        return None


def _default_is_reranker_loaded() -> bool:
    try:
        from app.knowledge.reranker import Reranker

        inst = Reranker._instance  # noqa: SLF001
        return bool(inst is not None and inst._model is not None)  # noqa: SLF001
    except Exception:  # noqa: BLE001
        return False


def _default_is_bge_loaded() -> bool:
    try:
        from app.knowledge.importer import embedder

        return embedder._BGE_MODEL is not None  # noqa: SLF001
    except Exception:  # noqa: BLE001
        return False


def _probe_cuda_memory() -> dict[str, Any]:
    """Read-only CUDA VRAM probe. Never allocates tensors."""
    try:
        import torch

        if not torch.cuda.is_available():
            return {
                "cuda_available": False,
                "device_name": None,
                "allocated_mb": 0.0,
                "reserved_mb": 0.0,
                "peak_allocated_mb": 0.0,
                "total_mb": 0.0,
                "free_mb": 0.0,
                "utilization_pct": 0.0,
            }
        props = torch.cuda.get_device_properties(0)
        total_bytes = int(props.total_memory)
        free_bytes, _ = torch.cuda.mem_get_info(0)
        allocated_bytes = int(torch.cuda.memory_allocated(0))
        reserved_bytes = int(torch.cuda.memory_reserved(0))
        peak_bytes = int(torch.cuda.max_memory_allocated(0))
        used_bytes = max(0, total_bytes - free_bytes)
        mb = 1024.0 * 1024.0
        return {
            "cuda_available": True,
            "device_name": str(torch.cuda.get_device_name(0)),
            "allocated_mb": round(allocated_bytes / mb, 1),
            "reserved_mb": round(reserved_bytes / mb, 1),
            "peak_allocated_mb": round(peak_bytes / mb, 1),
            "total_mb": round(total_bytes / mb, 1),
            "free_mb": round(free_bytes / mb, 1),
            "utilization_pct": round((used_bytes / total_bytes) * 100.0, 1) if total_bytes else 0.0,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "cuda_available": False,
            "device_name": None,
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "total_mb": 0.0,
            "free_mb": 0.0,
            "utilization_pct": 0.0,
            "error": f"{type(exc).__name__}: {str(exc)[:120]}",
        }


class GpuResourceGuard:
    """Single-threaded GPU executor + semaphore isolating FastAPI's event loop."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] | None = None,
        rerank_max_docs: int = RERANK_MAX_DOCS,
        rerank_max_doc_chars: int = RERANK_MAX_DOC_CHARS,
        rerank_idle_evict_seconds: float = RERANK_IDLE_EVICT_SECONDS,
        embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
        rerank_fn: Callable[[str, list[str]], list[float]] | None = None,
        reranker_evict_fn: Callable[[], bool] | None = None,
        reranker_loaded_fn: Callable[[], bool] | None = None,
        bge_loaded_fn: Callable[[], bool] | None = None,
        redis_client_factory: Callable[[], Any | None] | None = None,
    ) -> None:
        self._clock = clock or time.monotonic
        self._rerank_max_docs = max(1, int(rerank_max_docs))
        self._rerank_max_doc_chars = max(1, int(rerank_max_doc_chars))
        self._rerank_idle_evict_seconds = max(1.0, float(rerank_idle_evict_seconds))
        self._embed_fn = embed_fn or _default_local_embed
        self._rerank_fn = rerank_fn or _default_local_rerank
        self._reranker_evict_fn = reranker_evict_fn or _default_evict_reranker
        self._reranker_loaded_fn = reranker_loaded_fn or _default_is_reranker_loaded
        self._bge_loaded_fn = bge_loaded_fn or _default_is_bge_loaded
        self._redis_client_factory = redis_client_factory

        self._executor: ThreadPoolExecutor | None = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="gpu-guard",
        )
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._closed = False
        self._last_rerank_at: float | None = None
        self._reranker_evicted = False
        self._local_offline_lease_held = False
        self._reaper_task: asyncio.Task[None] | None = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(1)
            self._semaphore_loop = loop
        return self._semaphore

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._closed:
            raise RuntimeError("GpuResourceGuard is closed")
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="gpu-guard",
            )
        return self._executor

    async def run_gpu(self, fn: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        """Run a blocking GPU callable on the dedicated single-worker executor."""
        executor = self._ensure_executor()
        sem = self._get_semaphore()
        loop = asyncio.get_running_loop()
        bound = functools.partial(fn, *args, **kwargs) if (args or kwargs) else fn
        async with sem:
            return await loop.run_in_executor(executor, bound)

    async def embed_local(self, texts: list[str]) -> list[list[float]]:
        """Run local BGE-M3 dense encoding off the event loop via the single-thread GPU executor."""
        if not texts:
            return []
        return await self.run_gpu(self._embed_fn, list(texts))

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        max_docs: int | None = None,
        max_doc_chars: int | None = None,
    ) -> RerankGuardResult:
        """Run local reranker off the event loop with hard Top-20 & doc length caps."""
        if not documents:
            return RerankGuardResult(
                scores=[],
                evaluated_count=0,
                truncated_docs=0,
                truncated_chars_count=0,
                channel="local_gpu",
            )

        cap_docs = min(self._rerank_max_docs, max(1, int(max_docs))) if max_docs is not None else self._rerank_max_docs
        cap_chars = (
            min(self._rerank_max_doc_chars, max(1, int(max_doc_chars)))
            if max_doc_chars is not None
            else self._rerank_max_doc_chars
        )

        sliced = list(documents[:cap_docs])
        truncated_docs = max(0, len(documents) - len(sliced))
        capped_docs: list[str] = []
        truncated_chars_count = 0
        for doc in sliced:
            text = str(doc or "")
            if len(text) > cap_chars:
                truncated_chars_count += 1
                capped_docs.append(text[:cap_chars])
            else:
                capped_docs.append(text)

        scores = await self.run_gpu(self._rerank_fn, str(query or ""), capped_docs)
        self._last_rerank_at = self._clock()
        self._reranker_evicted = False
        return RerankGuardResult(
            scores=[float(s) for s in scores],
            evaluated_count=len(capped_docs),
            truncated_docs=truncated_docs,
            truncated_chars_count=truncated_chars_count,
            channel="local_gpu",
        )

    async def evict_reranker(self) -> bool:
        """Unload local reranker on the GPU executor thread and flush CUDA cache."""
        evicted = await self.run_gpu(self._reranker_evict_fn)
        if evicted:
            self._reranker_evicted = True
            self._last_rerank_at = None
        return bool(evicted)

    async def maybe_evict_idle_reranker(self) -> bool:
        """Evict local reranker if offline lease is active or idle >= rerank_idle_evict_seconds."""
        loaded = bool(self._reranker_loaded_fn())
        if not loaded:
            self._last_rerank_at = None
            self._reranker_evicted = True
            return False
        if await self.is_offline_lease_active():
            return await self.evict_reranker()
        if self._last_rerank_at is None:
            # Loaded by a legacy code path outside guard.rerank(); start tracking idle window now.
            self._last_rerank_at = self._clock()
            self._reranker_evicted = False
            return False
        idle_s = self._clock() - self._last_rerank_at
        if idle_s < self._rerank_idle_evict_seconds:
            return False
        return await self.evict_reranker()

    def snapshot(self, *, offline_lease_ttl: int | None = None) -> dict[str, Any]:
        """Return a read-only GPU VRAM, model residency, and channel snapshot."""
        mem = _probe_cuda_memory()
        lease_active = self._local_offline_lease_held or (
            offline_lease_ttl is not None and offline_lease_ttl != -2
        )
        reranker_loaded = bool(self._reranker_loaded_fn())
        bge_loaded = bool(self._bge_loaded_fn())
        channel_mode = "offline_bypass" if lease_active else ("local_gpu" if mem["cuda_available"] else "cpu_or_cloud")
        idle_seconds = (
            round(max(0.0, self._clock() - self._last_rerank_at), 1)
            if self._last_rerank_at is not None and reranker_loaded
            else None
        )
        return {
            **mem,
            "allocator_conf": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", ""),
            "bge_m3_loaded": bge_loaded,
            "reranker_loaded": reranker_loaded,
            "reranker_idle_seconds": idle_seconds,
            "reranker_idle_evict_seconds": self._rerank_idle_evict_seconds,
            "rerank_max_docs": self._rerank_max_docs,
            "rerank_max_doc_chars": self._rerank_max_doc_chars,
            "offline_lease_active": lease_active,
            "offline_lease_ttl_seconds": offline_lease_ttl,
            "channel_mode": channel_mode,
        }

    def _get_redis(self, redis_client: Any | None = None) -> Any | None:
        if redis_client is not None:
            return redis_client
        if self._redis_client_factory is not None:
            return self._redis_client_factory()
        return _resolve_redis_client(None)

    async def is_offline_lease_active(self, *, redis_client: Any | None = None) -> bool:
        """Check whether edu:gpu:offline_lease is currently held locally or in Redis."""
        if self._local_offline_lease_held:
            return True
        client = self._get_redis(redis_client)
        if client is None:
            return False
        try:
            val = await client.get(OFFLINE_LEASE_KEY)
            active = val is not None
        except Exception as exc:  # noqa: BLE001 - Redis outage must not break online queries
            logger.warning("[GpuGuard] Redis offline lease probe failed: {}", exc)
            return False
        if active and self._reranker_loaded_fn():
            # Another process holds edu:gpu:offline_lease: proactively evict our resident Reranker.
            try:
                await self.evict_reranker()
            except Exception as exc:  # noqa: BLE001
                logger.warning("[GpuGuard] Cross-process reranker eviction failed: {}", exc)
        return active

    async def get_offline_lease_ttl(self, *, redis_client: Any | None = None) -> int | None:
        """Read-only TTL query for edu:gpu:offline_lease (-2 means absent)."""
        client = self._get_redis(redis_client)
        if client is None:
            return None
        try:
            return int(await client.ttl(OFFLINE_LEASE_KEY))
        except Exception:  # noqa: BLE001
            return None

    @asynccontextmanager
    async def offline_exclusive(
        self,
        *,
        redis_client: Any | None = None,
        holder: str = "offline-worker",
        ttl_seconds: int = OFFLINE_LEASE_TTL_SECONDS,
    ) -> AsyncIterator[str]:
        """Acquire cross-process Redis exclusive GPU lease, evict Reranker, and flush VRAM."""
        client = self._get_redis(redis_client)
        if client is None:
            raise RuntimeError("Redis client is required to acquire edu:gpu:offline_lease")

        token = f"{holder}:{uuid.uuid4().hex}"
        acquired = await client.set(OFFLINE_LEASE_KEY, token, nx=True, ex=int(ttl_seconds))
        if not acquired:
            raise OfflineLeaseBusyError(f"GPU offline lease '{OFFLINE_LEASE_KEY}' is already held")

        self._local_offline_lease_held = True
        try:
            await self.evict_reranker()
            logger.info("[GpuGuard] Acquired offline GPU lease holder={} ttl={}s", holder, ttl_seconds)
            yield token
        finally:
            self._local_offline_lease_held = False
            try:
                await client.eval(_RELEASE_LEASE_LUA, 1, OFFLINE_LEASE_KEY, token)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[GpuGuard] Failed to release offline GPU lease cleanly: {}", exc)

    def start_idle_reaper(self, *, interval_seconds: float = 30.0) -> None:
        """Start background task periodically evicting idle Reranker (>= 180s)."""
        if self._reaper_task is not None and not self._reaper_task.done():
            return

        async def _loop() -> None:
            while not self._closed:
                try:
                    await asyncio.sleep(interval_seconds)
                    if not self._closed:
                        await self.maybe_evict_idle_reranker()
                except asyncio.CancelledError:
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("[GpuGuard] Idle reaper iteration error: {}", exc)

        self._reaper_task = asyncio.create_task(_loop(), name="gpu-guard-idle-reaper")

    async def stop_idle_reaper(self) -> None:
        task = self._reaper_task
        self._reaper_task = None
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    async def aclose(self) -> None:
        """Gracefully stop background reaper and shut down the dedicated GPU executor."""
        self._closed = True
        await self.stop_idle_reaper()
        executor = self._executor
        self._executor = None
        if executor is not None:
            loop = asyncio.get_running_loop()
            await loop.run_in_executor(None, functools.partial(executor.shutdown, wait=True))


_default_guard: GpuResourceGuard | None = None


def get_gpu_guard() -> GpuResourceGuard:
    """Return the process-wide default GpuResourceGuard singleton."""
    global _default_guard
    if _default_guard is None:
        _default_guard = GpuResourceGuard()
    return _default_guard


async def close_gpu_guard() -> None:
    """Close and reset the process-wide default GpuResourceGuard singleton."""
    global _default_guard
    if _default_guard is not None:
        guard = _default_guard
        _default_guard = None
        await guard.aclose()
