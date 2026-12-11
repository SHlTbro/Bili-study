"""Async batched audit writer persisting to incremental table ai_engine_audit_log (T06)."""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any

from loguru import logger

from app.ai_engine.schemas import AuditRecord

AUDIT_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS ai_engine_audit_log (
    id BIGINT UNSIGNED NOT NULL AUTO_INCREMENT PRIMARY KEY,
    audit_id VARCHAR(64) NOT NULL,
    user_id BIGINT UNSIGNED NOT NULL,
    role_bucket VARCHAR(32) NOT NULL,
    series_id BIGINT UNSIGNED NULL,
    session_id BIGINT UNSIGNED NULL,
    video_id BIGINT UNSIGNED NULL,
    artifact_sha256 CHAR(64) NULL,
    tutor_mode VARCHAR(32) NOT NULL DEFAULT 'standard',
    query TEXT NOT NULL,
    route_tier VARCHAR(8) NOT NULL,
    cache_layer VARCHAR(32) NULL,
    retrieved_count INT NOT NULL DEFAULT 0,
    citation_count INT NOT NULL DEFAULT 0,
    llm_tokens INT NOT NULL DEFAULT 0,
    latency_ms INT NOT NULL DEFAULT 0,
    degraded_reason VARCHAR(255) NULL,
    error_code VARCHAR(32) NULL,
    created_at DATETIME(6) NOT NULL,
    UNIQUE KEY uk_ai_engine_audit_id (audit_id),
    KEY idx_ai_engine_audit_user_created (user_id, created_at),
    KEY idx_ai_engine_audit_series_tier (series_id, route_tier, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci
""".strip()

_INSERT_SQL = (
    "INSERT INTO ai_engine_audit_log "
    "(audit_id, user_id, role_bucket, series_id, session_id, video_id, artifact_sha256, "
    "tutor_mode, query, route_tier, cache_layer, retrieved_count, citation_count, "
    "llm_tokens, latency_ms, degraded_reason, error_code, created_at) "
    "VALUES (%s,%s,%s,%s,%s,%s,%s, %s,%s,%s,%s,%s,%s, %s,%s,%s,%s,%s)"
)


async def ensure_audit_schema() -> None:
    """Idempotently create the incremental ai_engine_audit_log table without altering legacy tables."""
    from app.database import execute_write

    await execute_write(AUDIT_TABLE_DDL)


def _record_to_row(rec: AuditRecord) -> tuple[Any, ...]:
    created = rec.created_at
    if created.tzinfo is not None:
        created = created.astimezone(timezone.utc).replace(tzinfo=None)
    return (
        rec.audit_id,
        int(rec.user_id),
        rec.role_bucket,
        rec.series_id,
        rec.session_id,
        rec.video_id,
        rec.artifact_sha256,
        rec.tutor_mode,
        rec.query,
        rec.route_tier.value,
        rec.cache_layer,
        int(rec.retrieved_count),
        int(rec.citation_count),
        int(rec.llm_tokens),
        int(rec.latency_ms),
        rec.degraded_reason[:255] if rec.degraded_reason else None,
        rec.error_code,
        created if isinstance(created, datetime) else datetime.utcnow(),
    )


async def _default_mysql_batch_sink(batch: list[AuditRecord]) -> None:
    """Persist a batch of AuditRecords into ai_engine_audit_log; auto-create table on 1146 once."""
    if not batch:
        return
    from app.database import transaction

    rows = [_record_to_row(rec) for rec in batch]
    for attempt in range(2):
        try:
            async with transaction() as (_, cur):
                await cur.executemany(_INSERT_SQL, rows)
            return
        except Exception as exc:  # noqa: BLE001
            err_no = exc.args[0] if exc.args else None
            if err_no == 1146 and attempt == 0:
                await ensure_audit_schema()
                continue
            raise


class AsyncAuditWriter:
    """Non-blocking asyncio.Queue batched audit writer with graceful flush."""

    def __init__(
        self,
        *,
        sink: Callable[[list[AuditRecord]], Awaitable[None]] | None = None,
        batch_size: int = 32,
        flush_interval_s: float = 1.0,
        max_queue_size: int = 1024,
    ) -> None:
        self._sink = sink or _default_mysql_batch_sink
        self._batch_size = max(1, int(batch_size))
        self._flush_interval_s = max(0.01, float(flush_interval_s))
        self._queue: asyncio.Queue[AuditRecord] = asyncio.Queue(maxsize=max(1, int(max_queue_size)))
        self._task: asyncio.Task[None] | None = None
        self._stop_event: asyncio.Event | None = None
        self._closed = False
        self.dropped_count: int = 0
        self.flushed_count: int = 0
        self.failed_count: int = 0

    @property
    def pending_count(self) -> int:
        return self._queue.qsize()

    def enqueue(self, record: AuditRecord) -> bool:
        """Non-blocking enqueue; drops with counter increment when full so request path never blocks."""
        if self._closed:
            self.dropped_count += 1
            return False
        try:
            self._queue.put_nowait(record)
            return True
        except asyncio.QueueFull:
            self.dropped_count += 1
            logger.warning("[AsyncAuditWriter] Audit queue full (dropped={})", self.dropped_count)
            return False

    def start(self) -> None:
        """Start the background batch flusher task if not already running."""
        if self._closed:
            return
        if self._task is not None and not self._task.done():
            return
        self._stop_event = asyncio.Event()
        self._task = asyncio.create_task(self._worker_loop(), name="ai-engine-audit-writer")

    async def _drain_batch(self, limit: int) -> list[AuditRecord]:
        batch: list[AuditRecord] = []
        while len(batch) < limit:
            try:
                batch.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    async def _emit_batch(self, batch: list[AuditRecord]) -> int:
        if not batch:
            return 0
        try:
            await self._sink(batch)
            self.flushed_count += len(batch)
            return len(batch)
        except Exception as exc:  # noqa: BLE001
            self.failed_count += len(batch)
            logger.warning("[AsyncAuditWriter] Audit sink error (batch={}): {}", len(batch), exc)
            return 0
        finally:
            for _ in batch:
                self._queue.task_done()

    async def _worker_loop(self) -> None:
        stop_event = self._stop_event
        while not self._closed:
            get_task = asyncio.create_task(self._queue.get())
            stop_task = asyncio.create_task(stop_event.wait()) if stop_event is not None else None
            wait_set = {get_task} | ({stop_task} if stop_task is not None else set())
            done, pending = await asyncio.wait(
                wait_set,
                timeout=self._flush_interval_s,
                return_when=asyncio.FIRST_COMPLETED,
            )
            for p in pending:
                p.cancel()
            if get_task in done and not get_task.cancelled():
                first = get_task.result()
                batch = [first]
                if self._batch_size > 1:
                    batch.extend(await self._drain_batch(self._batch_size - 1))
                await self._emit_batch(batch)
            elif stop_task is not None and stop_task in done:
                break

    async def flush(self) -> int:
        """Immediately drain and persist all currently queued records."""
        total = 0
        while True:
            batch = await self._drain_batch(self._batch_size)
            if not batch:
                break
            total += await self._emit_batch(batch)
        return total

    async def aclose(self) -> None:
        """Gracefully stop the background worker without aborting in-flight batches, then flush."""
        self._closed = True
        if self._stop_event is not None:
            self._stop_event.set()
        task = self._task
        self._task = None
        if task is not None and not task.done():
            await task
        await self.flush()
