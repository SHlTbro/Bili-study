"""L0 two-tier semantic cache: L0a Exact Key (0ms) + L0b Int8 vector bucket (T06)."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from loguru import logger

from app.ai_engine.schemas import StudyScope
from app.core.providers import VEC_LOCK_DIM

DEFAULT_CACHE_PREFIX = "edu:sc"
DEFAULT_CACHE_TTL_SECONDS = 3600 * 12
DEFAULT_BUCKET_LIMIT = 50
DEFAULT_COSINE_THRESHOLD = 0.935

_TRAILING_PUNCT_RE = re.compile(r"[?？!！。.,，;；:：~～\s]+$")
_CITATION_ANCHOR_KEYS = ("chunk_id", "source_window_id", "video_id", "quote", "content", "doc_id")


def normalize_query(query: str) -> str:
    """Canonicalize query text for L0a exact lookup while preserving semantic content."""
    collapsed = " ".join((query or "").strip().lower().split())
    return _TRAILING_PUNCT_RE.sub("", collapsed)


def query_sha16(query: str) -> str:
    """Return 16-hex SHA-256 digest of the normalized query."""
    return hashlib.sha256(normalize_query(query).encode("utf-8")).hexdigest()[:16]


def quantize_int8(vector: Sequence[float]) -> tuple[bytes, float]:
    """L2-normalize a 1024-dim float vector and symmetrically quantize to 1024-byte Int8."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.shape[0] != VEC_LOCK_DIM:
        raise ValueError(f"Expected {VEC_LOCK_DIM}-dim vector, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector contains non-finite values")
    norm = float(np.linalg.norm(arr))
    if norm <= 0.0:
        raise ValueError("Zero-norm vector cannot be quantized")
    unit = arr / norm
    max_abs = float(np.max(np.abs(unit)))
    scale = max_abs / 127.0 if max_abs > 0.0 else 1.0
    quantized = np.clip(np.rint(unit / scale), -127, 127).astype(np.int8)
    return quantized.tobytes(), scale


def cosine_int8(
    a_bytes: bytes,
    a_scale: float = 1.0,
    b_bytes: bytes = b"",
    b_scale: float = 1.0,
) -> float:
    """Compute cosine similarity between two 1024-byte Int8 quantized vectors."""
    if len(a_bytes) != VEC_LOCK_DIM or len(b_bytes) != VEC_LOCK_DIM:
        raise ValueError(f"Expected {VEC_LOCK_DIM}-byte Int8 vectors")
    a = np.frombuffer(a_bytes, dtype=np.int8).astype(np.float32) * float(a_scale)
    b = np.frombuffer(b_bytes, dtype=np.int8).astype(np.float32) * float(b_scale)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 0.0:
        return 0.0
    sim = float(np.dot(a, b)) / denom
    return max(-1.0, min(1.0, sim))


def _sanitize_citations(citations: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Keep only non-empty, grounded citations and reject any private-tenant citation."""
    valid: list[dict[str, Any]] = []
    for item in citations or []:
        if not isinstance(item, dict) or not item:
            continue
        tenant = str(item.get("tenant_id") or "").strip().lower()
        if tenant.startswith("user_"):
            # Never allow user-private citations into shared scope cache
            return []
        if not any(item.get(k) not in (None, "") for k in _CITATION_ANCHOR_KEYS):
            continue
        valid.append(dict(item))
    return valid


@dataclass(frozen=True)
class CacheLookupResult:
    """Result returned by SemanticCache.lookup()."""

    hit: bool
    layer: str | None = None  # "L0a_exact" | "L0b_int8" | None
    answer: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    similarity: float = 0.0
    latency_ms: float = 0.0
    query_vector: list[float] | None = None


class SemanticCache:
    """Scope-isolated L0a Exact + L0b Int8 semantic cache backed by Redis."""

    def __init__(
        self,
        *,
        redis_client: Any | None = None,
        embedder: Any | None = None,
        key_prefix: str = DEFAULT_CACHE_PREFIX,
        ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
        bucket_limit: int = DEFAULT_BUCKET_LIMIT,
        cos_threshold: float = DEFAULT_COSINE_THRESHOLD,
    ) -> None:
        self._redis_client = redis_client
        self._embedder = embedder
        self._key_prefix = (key_prefix or DEFAULT_CACHE_PREFIX).strip().rstrip(":")
        self._ttl_seconds = max(30, int(ttl_seconds))
        self._bucket_limit = max(1, int(bucket_limit))
        self._cos_threshold = float(cos_threshold)

    def _get_redis(self) -> Any | None:
        if self._redis_client is not None:
            return self._redis_client
        try:
            from app.database import get_redis

            return get_redis()
        except Exception:  # noqa: BLE001
            return None

    def exact_key(self, scope: StudyScope, query: str) -> str:
        return f"{self._key_prefix}:ex:{scope.scope_digest}:{query_sha16(query)}"

    def bucket_key(self, scope: StudyScope) -> str:
        return f"{self._key_prefix}:bk:{scope.scope_digest}"

    async def _embed_query(self, normalized_query: str) -> list[float] | None:
        if self._embedder is None:
            return None
        res = await self._embedder.embed([normalized_query])
        if res is None or not getattr(res, "vectors", None):
            return None
        return list(res.vectors[0])

    @staticmethod
    def _decode_json(raw: Any) -> dict[str, Any] | None:
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="replace")
        if not isinstance(raw, str):
            return None
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None

    async def lookup(
        self,
        *,
        scope: StudyScope,
        query: str,
        query_vector: list[float] | None = None,
    ) -> CacheLookupResult:
        t0 = time.perf_counter()
        norm_q = normalize_query(query)
        if not norm_q:
            return CacheLookupResult(hit=False, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))

        redis = self._get_redis()
        if redis is None:
            return CacheLookupResult(hit=False, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))

        # 1) L0a Exact Key: 0ms path, skips BGE-M3 completely
        ex_key = self.exact_key(scope, norm_q)
        try:
            raw_exact = await redis.get(ex_key)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[SemanticCache] L0a exact lookup failed: {}", exc)
            return CacheLookupResult(hit=False, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))

        exact_doc = self._decode_json(raw_exact)
        if exact_doc and isinstance(exact_doc.get("a"), str):
            valid_cits = _sanitize_citations(exact_doc.get("c"))
            if valid_cits:
                return CacheLookupResult(
                    hit=True,
                    layer="L0a_exact",
                    answer=exact_doc["a"],
                    citations=valid_cits,
                    similarity=1.0,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    query_vector=query_vector,
                )

        # 2) L0b Int8 Vector Bucket: skip embedding if bucket is empty
        bk_key = self.bucket_key(scope)
        try:
            raw_entries = await redis.lrange(bk_key, 0, self._bucket_limit - 1)
        except Exception as exc:  # noqa: BLE001
            logger.warning("[SemanticCache] L0b bucket read failed: {}", exc)
            return CacheLookupResult(hit=False, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))

        if not raw_entries:
            return CacheLookupResult(
                hit=False,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                query_vector=query_vector,
            )

        vec = query_vector
        if vec is None:
            try:
                vec = await self._embed_query(norm_q)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[SemanticCache] Query embedding failed during L0b lookup: {}", exc)
                return CacheLookupResult(hit=False, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))

        if vec is None:
            return CacheLookupResult(hit=False, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))

        try:
            q_bytes, q_scale = quantize_int8(vec)
        except ValueError as exc:
            logger.warning("[SemanticCache] Query vector quantization rejected: {}", exc)
            return CacheLookupResult(hit=False, latency_ms=round((time.perf_counter() - t0) * 1000.0, 3))

        best_sim = -1.0
        best_doc: dict[str, Any] | None = None
        best_cits: list[dict[str, Any]] = []
        for raw_item in raw_entries:
            item = self._decode_json(raw_item)
            if not item or not isinstance(item.get("v"), str) or not isinstance(item.get("a"), str):
                continue
            item_cits = _sanitize_citations(item.get("c"))
            if not item_cits:
                continue
            try:
                c_bytes = base64.b64decode(item["v"].encode("ascii"))
                c_scale = float(item.get("s", 1.0) or 1.0)
                sim = cosine_int8(q_bytes, q_scale, c_bytes, c_scale)
            except Exception:  # noqa: BLE001
                continue
            if sim > best_sim:
                best_sim = sim
                best_doc = item
                best_cits = item_cits

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if best_doc is not None and best_sim >= self._cos_threshold:
            return CacheLookupResult(
                hit=True,
                layer="L0b_int8",
                answer=best_doc["a"],
                citations=best_cits,
                similarity=round(best_sim, 6),
                latency_ms=elapsed_ms,
                query_vector=vec,
            )

        return CacheLookupResult(
            hit=False,
            similarity=round(max(0.0, best_sim), 6) if best_sim > 0 else 0.0,
            latency_ms=elapsed_ms,
            query_vector=vec,
        )

    async def store(
        self,
        *,
        scope: StudyScope,
        query: str,
        answer: str,
        citations: Sequence[dict[str, Any]],
        query_vector: list[float] | None = None,
        degraded_reason: str | None = None,
    ) -> bool:
        """Persist a verified, non-degraded, citation-grounded answer atomically to L0a + L0b."""
        # Hard write guard: degraded or 0-citation / private answers MUST NEVER enter cache
        if degraded_reason is not None:
            return False
        citation_list = _sanitize_citations(citations)
        if not citation_list:
            return False
        norm_q = normalize_query(query)
        clean_answer = (answer or "").strip()
        if not norm_q or not clean_answer:
            return False

        redis = self._get_redis()
        if redis is None:
            return False

        ex_key = self.exact_key(scope, norm_q)
        vec = query_vector
        if vec is None and self._embedder is not None:
            try:
                vec = await self._embed_query(norm_q)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[SemanticCache] Embedding failed during store; writing L0a only: {}", exc)
                vec = None

        # Pre-serialize and validate all payloads in memory BEFORE touching Redis
        try:
            exact_payload = json.dumps(
                {"a": clean_answer, "c": citation_list},
                ensure_ascii=False,
                separators=(",", ":"),
            )
            bucket_entry: str | None = None
            if vec is not None:
                q_bytes, q_scale = quantize_int8(vec)
                bucket_entry = json.dumps(
                    {
                        "v": base64.b64encode(q_bytes).decode("ascii"),
                        "s": round(q_scale, 6),
                        "q": query_sha16(norm_q),
                        "a": clean_answer,
                        "c": citation_list,
                    },
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("[SemanticCache] Payload serialization/quantization failed: {}", exc)
            return False

        bk_key = self.bucket_key(scope)
        try:
            if hasattr(redis, "pipeline"):
                async with redis.pipeline(transaction=True) as pipe:
                    pipe.set(ex_key, exact_payload, ex=self._ttl_seconds)
                    if bucket_entry is not None:
                        pipe.lpush(bk_key, bucket_entry)
                        pipe.ltrim(bk_key, 0, self._bucket_limit - 1)
                        pipe.expire(bk_key, self._ttl_seconds)
                    await pipe.execute()
            else:
                await redis.set(ex_key, exact_payload, ex=self._ttl_seconds)
                if bucket_entry is not None:
                    await redis.lpush(bk_key, bucket_entry)
                    await redis.ltrim(bk_key, 0, self._bucket_limit - 1)
                    await redis.expire(bk_key, self._ttl_seconds)
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("[SemanticCache] Cache store failed: {}", exc)
            return False
