"""Multi-source retriever with T05 GPU-guarded embed/rerank and 0-recall BM25 recovery (T06)."""
from __future__ import annotations

import asyncio
import inspect
import math
import re
import time
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import jieba
from loguru import logger

from app.ai_engine.schemas import EvidenceChunk, StudyScope
from app.chat.retrieval_filter import (
    RetrievalCaller,
    RetrievalFilter,
    StudyRetrievalScope,
    compile_retrieval_filter,
)
from app.core.providers import (
    EmbeddingProvider,
    RerankProvider,
    get_embedding_provider,
    get_rerank_provider,
)

_TOKEN_SKIP_RE = re.compile(r"^[\s\W_]+$", re.UNICODE)
_SHARED_TENANTS = frozenset({"_default", "course_public"})


def _tokenize_bm25(text: str) -> list[str]:
    """Tokenize Chinese/English text with jieba search mode for in-memory BM25."""
    tokens: list[str] = []
    for tok in jieba.lcut_for_search((text or "").lower()):
        cleaned = tok.strip()
        if cleaned and not _TOKEN_SKIP_RE.fullmatch(cleaned):
            tokens.append(cleaned)
    return tokens


def _safe_nonneg_float(value: Any, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return max(0.0, num)


def _safe_positive_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    return num if num > 0 else None


def _safe_nonneg_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = int(value)
    except (TypeError, ValueError):
        return None
    return num if num >= 0 else None


@dataclass(frozen=True)
class _TranscriptWindow:
    source_window_id: int
    start_ms: int
    end_ms: int
    text: str


def build_source_windows_from_transcript(
    segments: list[dict[str, Any]],
    *,
    min_window_s: float = 30.0,
    target_window_s: float = 40.0,
    max_window_s: float = 45.0,
) -> list[_TranscriptWindow]:
    """Group transcript segments into deterministic 30-45s SourceWindows."""
    windows: list[_TranscriptWindow] = []
    buf: list[tuple[float, float, str]] = []

    def _flush() -> None:
        if not buf:
            return
        start_s = buf[0][0]
        end_s = buf[-1][1]
        lines = [
            f"[{int(s) // 60:02d}:{int(s) % 60:02d}] {txt}"
            for s, _, txt in buf
        ]
        windows.append(
            _TranscriptWindow(
                source_window_id=len(windows) + 1,
                start_ms=max(0, int(round(start_s * 1000.0))),
                end_ms=max(0, int(round(end_s * 1000.0))),
                text="\n".join(lines),
            )
        )
        buf.clear()

    for seg in segments:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        start_s = _safe_nonneg_float(seg.get("start"), 0.0)
        end_s = _safe_nonneg_float(seg.get("end"), start_s)
        if end_s < start_s:
            end_s = start_s
        if buf and (
            end_s - buf[0][0] > max_window_s
            or (buf[-1][1] - buf[0][0] >= min_window_s and end_s - buf[0][0] > target_window_s)
        ):
            _flush()
        buf.append((start_s, end_s, text))
    _flush()
    return windows


def _bm25_rank_windows(
    query: str,
    windows: list[_TranscriptWindow],
    *,
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[_TranscriptWindow, float]]:
    """Rank SourceWindows in memory with Okapi BM25 over jieba tokens."""
    if not windows:
        return []
    q_tokens = _tokenize_bm25(query)
    doc_tokens = [_tokenize_bm25(w.text) for w in windows]
    doc_lens = [len(toks) for toks in doc_tokens]
    avgdl = (sum(doc_lens) / len(doc_lens)) if doc_lens else 1.0
    if avgdl <= 0.0:
        avgdl = 1.0

    df: Counter[str] = Counter()
    for toks in doc_tokens:
        for t in set(toks):
            df[t] += 1

    n_docs = len(windows)
    scored: list[tuple[_TranscriptWindow, float]] = []
    for win, toks, dl in zip(windows, doc_tokens, doc_lens):
        tf = Counter(toks)
        score = 0.0
        for qt in q_tokens:
            freq = tf.get(qt, 0)
            if freq <= 0:
                continue
            n_q = df.get(qt, 0)
            idf = math.log(((n_docs - n_q + 0.5) / (n_q + 0.5)) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        scored.append((win, round(score, 6)))

    scored.sort(key=lambda pair: (-pair[1], pair[0].source_window_id))
    positive = [pair for pair in scored if pair[1] > 0.0]
    if positive:
        return positive[:top_k]

    q_chars = {ch for ch in (query or "").lower() if not ch.isspace()}
    fallback = [
        (win, float(len(q_chars & set(win.text.lower()))))
        for win in windows
    ]
    fallback.sort(key=lambda pair: (-pair[1], pair[0].source_window_id))
    return fallback[:top_k]


async def _maybe_await(val: Any) -> Any:
    if inspect.isawaitable(val):
        return await val
    return val


async def _default_artifact_loader(video_id: int, expected_sha256: str) -> dict[str, Any] | None:
    """Load the exact READY VideoArtifact matching expected_sha256 from MinIO via MySQL authority."""
    from app.domains.video_learning.publication import _read_publication, get_video_publication

    row = await get_video_publication(int(video_id))
    if not row:
        return None
    # Fail-closed: rag_status must be explicitly 'ready'
    if str(row.get("rag_status") or "").strip().lower() != "ready":
        return None
    if str(row.get("artifact_sha256") or "") != expected_sha256:
        return None
    data = await asyncio.to_thread(_read_publication, row)
    if isinstance(data, dict):
        data = {**data, "artifact_sha256": str(row["artifact_sha256"])}
    return data


def _default_milvus_search(
    dense_vec: list[float],
    sparse_vec: dict[int, float],
    *,
    tenant_ids: list[str] | None,
    top_k: int,
    filter_expr: str | None,
    include_internal: bool,
    role: str,
) -> list[dict[str, Any]]:
    from app.knowledge.importer.loader import hybrid_search

    return hybrid_search(
        dense_vec=dense_vec,
        sparse_vec=sparse_vec,
        tenant_ids=tenant_ids,
        top_k=top_k,
        filter_expr=filter_expr,
        include_internal=include_internal,
        role=role,
    )


def _build_sparse_query(query: str) -> dict[int, float]:
    try:
        from app.knowledge.importer.embedder import build_sparse_vector

        return build_sparse_vector(query) or {}
    except Exception:  # noqa: BLE001
        return {}


def _merge_row_fields(row: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Safely merge metadata and top-level Milvus row fields without letting None/0 mask video_id."""
    meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    merged: dict[str, Any] = dict(meta)
    for key, val in row.items():
        if key == "metadata":
            continue
        if val is not None:
            merged[key] = val

    meta_vid = _safe_positive_int(meta.get("video_id"))
    row_vid = _safe_positive_int(row.get("video_id"))
    if meta_vid is not None and row_vid is not None and meta_vid != row_vid:
        # Conflicting video identities -> fail-closed
        return merged, False
    if meta_vid is not None and row_vid is None:
        merged["video_id"] = meta_vid
    elif row_vid is not None:
        merged["video_id"] = row_vid
    return merged, True


def _passes_row_security(merged: dict[str, Any], scope: StudyScope, retrieval_scope: StudyRetrievalScope) -> bool:
    """Defense-in-depth check: tenant isolation + internal flag + StudyRetrievalScope."""
    tenant = str(merged.get("tenant_id") or "").strip()
    if scope.role_bucket != "admin":
        allowed_tenants = _SHARED_TENANTS | {f"user_{scope.user_id}"}
        if tenant not in allowed_tenants:
            return False
    if scope.role_bucket not in {"admin", "manager"} and bool(merged.get("internal")):
        return False

    ns = SimpleNamespace(
        tenant_id=merged.get("tenant_id"),
        content_type=merged.get("content_type"),
        series_id=_safe_positive_int(merged.get("series_id")),
        series_code=merged.get("series_code"),
        series_codes=merged.get("series_codes"),
        session_id=_safe_positive_int(merged.get("session_id")),
        video_id=_safe_positive_int(merged.get("video_id")),
        generation=merged.get("generation"),
        distill_artifact_sha256=merged.get("distill_artifact_sha256") or merged.get("artifact_sha256"),
    )
    return retrieval_scope.matches(ns)


def _seconds_to_ms(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        sec = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(sec) or sec < 0:
        return None
    return int(round(sec * 1000.0))


def _row_to_chunk(merged: dict[str, Any], *, index: int) -> EvidenceChunk | None:
    content = str(merged.get("content") or merged.get("text") or "").strip()
    if not content:
        return None
    chunk_id = str(merged.get("chunk_id") or merged.get("id") or f"milvus-{index}")
    start_ms = _safe_nonneg_int(merged.get("start_ms"))
    if start_ms is None:
        start_ms = _seconds_to_ms(merged.get("start_seconds"))
    end_ms = _safe_nonneg_int(merged.get("end_ms"))
    if end_ms is None:
        end_ms = _seconds_to_ms(merged.get("end_seconds"))
    raw_score = merged.get("score", 0.0)
    try:
        score = float(raw_score) if raw_score is not None else 0.0
        if not math.isfinite(score):
            score = 0.0
    except (TypeError, ValueError):
        score = 0.0
    extra_meta = {
        k: v
        for k, v in merged.items()
        if k not in {"content", "text"} and k in {"tenant_id", "content_type", "visibility"}
    }
    return EvidenceChunk(
        chunk_id=chunk_id,
        content=content,
        source="milvus_hybrid",
        score=score,
        video_id=_safe_positive_int(merged.get("video_id")),
        series_id=_safe_positive_int(merged.get("series_id")),
        session_id=_safe_positive_int(merged.get("session_id")),
        start_ms=start_ms,
        end_ms=end_ms,
        source_window_id=_safe_nonneg_int(merged.get("source_window_id")),
        artifact_sha256=(
            str(merged.get("distill_artifact_sha256") or merged.get("artifact_sha256"))
            if (merged.get("distill_artifact_sha256") or merged.get("artifact_sha256"))
            else None
        ),
        title=str(merged.get("title") or "") or None,
        metadata=extra_meta,
    )


@dataclass
class RetrievalResult:
    """Output returned by MultiSourceRetriever.retrieve()."""

    chunks: list[EvidenceChunk]
    degraded_reason: str | None = None
    query_vector: list[float] | None = None
    raw_milvus_count: int = 0
    recovered_from_transcript: bool = False
    latency_ms: float = 0.0
    channel_stats: dict[str, Any] = field(default_factory=dict)
    top1_rerank_score: float | None = None


def normalize_rerank_score(score: float, *, backend: str = "") -> float:
    """Normalize raw cross-encoder logits to [0, 1] while preserving already-normalized scores."""
    if not math.isfinite(score):
        return 0.0
    if backend == "local_gpu" or score < 0.0 or score > 1.0:
        clipped = max(-30.0, min(30.0, float(score)))
        return round(1.0 / (1.0 + math.exp(-clipped)), 6)
    return round(max(0.0, min(1.0, float(score))), 6)


class MultiSourceRetriever:
    """Async multi-source retriever: Milvus Hybrid + chapter tree + 0-recall BM25 recovery."""

    def __init__(
        self,
        *,
        embedder: EmbeddingProvider | None = None,
        reranker: RerankProvider | None = None,
        milvus_search_fn: Callable[..., list[dict[str, Any]]] | None = None,
        artifact_loader: Callable[[int, str], Awaitable[dict[str, Any] | None]] | None = None,
        chapter_loader: Callable[[StudyScope], Awaitable[list[dict[str, Any]]]] | None = None,
    ) -> None:
        self._embedder = embedder
        self._reranker = reranker
        self._milvus_search_fn = milvus_search_fn or _default_milvus_search
        self._artifact_loader = artifact_loader or _default_artifact_loader
        self._chapter_loader = chapter_loader

    def _get_embedder(self) -> EmbeddingProvider:
        if self._embedder is None:
            self._embedder = get_embedding_provider()
        return self._embedder

    def _get_reranker(self) -> RerankProvider:
        if self._reranker is None:
            self._reranker = get_rerank_provider()
        return self._reranker

    async def _recover_from_transcript(
        self,
        query: str,
        scope: StudyScope,
        *,
        top_k: int,
        reason: str,
    ) -> tuple[list[EvidenceChunk], str, list[dict[str, Any]]]:
        if scope.video_id is None or not scope.artifact_sha256:
            return [], f"{reason}_no_video_scope", []
        try:
            artifact = await _maybe_await(self._artifact_loader(scope.video_id, scope.artifact_sha256))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[MultiSourceRetriever] Transcript recovery artifact load failed (video_id={}): {}",
                scope.video_id,
                exc,
            )
            return [], f"{reason}_load_failed", []

        if not isinstance(artifact, dict):
            return [], f"{reason}_artifact_missing", []
        # Fail-closed version check: artifact_sha256 MUST be present and match scope
        art_sha = artifact.get("artifact_sha256")
        if not art_sha or str(art_sha) != scope.artifact_sha256:
            logger.warning(
                "[MultiSourceRetriever] Refusing transcript recovery on missing/mismatched artifact_sha256"
            )
            return [], f"{reason}_sha_mismatch", []
        if scope.generation and artifact.get("generation") and str(artifact["generation"]) != scope.generation:
            return [], f"{reason}_generation_mismatch", []

        chapters = artifact.get("chapters") if isinstance(artifact.get("chapters"), list) else []
        transcript = artifact.get("transcript")
        segments = transcript.get("segments") if isinstance(transcript, dict) else None
        if not isinstance(segments, list) or not segments:
            return [], f"{reason}_empty_transcript", chapters

        windows = build_source_windows_from_transcript(segments)
        if not windows:
            return [], f"{reason}_empty_windows", chapters
        ranked = _bm25_rank_windows(query, windows, top_k=max(1, top_k))
        title = None
        source_obj = artifact.get("source")
        if isinstance(source_obj, dict) and source_obj.get("title"):
            title = str(source_obj["title"])

        chunks: list[EvidenceChunk] = []
        for win, score in ranked:
            chunks.append(
                EvidenceChunk(
                    chunk_id=f"recovery:{scope.video_id}:{scope.artifact_sha256[:8]}:w{win.source_window_id}",
                    content=win.text,
                    source="transcript_bm25_recovery",
                    score=score,
                    video_id=scope.video_id,
                    series_id=scope.series_id,
                    session_id=scope.session_id,
                    start_ms=win.start_ms,
                    end_ms=win.end_ms,
                    source_window_id=win.source_window_id,
                    artifact_sha256=scope.artifact_sha256,
                    title=title,
                )
            )
        return chunks, reason, chapters

    async def _search_chapters(
        self,
        query: str,
        scope: StudyScope,
        *,
        preloaded_chapters: list[dict[str, Any]] | None = None,
        limit: int = 2,
    ) -> list[EvidenceChunk]:
        chapters: list[dict[str, Any]] = list(preloaded_chapters or [])
        if not chapters and self._chapter_loader is not None:
            try:
                loaded = await _maybe_await(self._chapter_loader(scope))
                if isinstance(loaded, list):
                    chapters = loaded
            except Exception as exc:  # noqa: BLE001
                logger.warning("[MultiSourceRetriever] Chapter loader failed: {}", exc)
                return []
        if not chapters:
            return []

        q_tokens = set(_tokenize_bm25(query))
        if not q_tokens:
            return []
        matched: list[tuple[float, int, dict[str, Any]]] = []
        for idx, ch in enumerate(chapters):
            if not isinstance(ch, dict):
                continue
            title = str(ch.get("title") or "").strip()
            summary = str(ch.get("summary") or "").strip()
            if not title and not summary:
                continue
            c_tokens = set(_tokenize_bm25(f"{title} {summary}"))
            overlap = len(q_tokens & c_tokens)
            if overlap > 0:
                matched.append((overlap / max(1, len(q_tokens)), idx, ch))
        matched.sort(key=lambda x: (-x[0], x[1]))
        out: list[EvidenceChunk] = []
        for score, idx, ch in matched[:limit]:
            start_ms = _seconds_to_ms(ch.get("start"))
            end_ms = _seconds_to_ms(ch.get("end"))
            out.append(
                EvidenceChunk(
                    chunk_id=f"chapter:{scope.video_id or 0}:{idx + 1}",
                    content=f"章节：{ch.get('title', '')}\n{ch.get('summary', '')}".strip(),
                    source="chapter_tree",
                    score=round(score, 4),
                    video_id=scope.video_id,
                    series_id=scope.series_id,
                    session_id=scope.session_id,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    artifact_sha256=scope.artifact_sha256,
                    title=str(ch.get("title") or "") or None,
                )
            )
        return out

    async def search_chapters(
        self,
        query: str,
        scope: StudyScope,
        *,
        preloaded_chapters: list[dict[str, Any]] | None = None,
        limit: int = 2,
    ) -> list[EvidenceChunk]:
        return await self._search_chapters(
            query,
            scope,
            preloaded_chapters=preloaded_chapters,
            limit=limit,
        )

    async def retrieve(
        self,
        query: str,
        *,
        scope: StudyScope,
        top_k: int = 5,
        candidate_k: int = 20,
        query_vector: list[float] | None = None,
        skip_rerank: bool = False,
    ) -> RetrievalResult:
        t0 = time.perf_counter()
        degraded_reasons: list[str] = []
        retrieval_scope: StudyRetrievalScope = scope.to_retrieval_scope()
        compiled = compile_retrieval_filter(
            RetrievalFilter(study_scope=retrieval_scope),
            caller=RetrievalCaller.SIXNODE,
            user_id=scope.user_id,
            role=scope.role_bucket,
        )

        # 1) Dense + Sparse encoding
        dense_vec = query_vector
        if dense_vec is None:
            emb_res = await self._get_embedder().embed([query])
            if emb_res.degraded_reason:
                degraded_reasons.append(f"embed:{emb_res.degraded_reason}")
            dense_vec = list(emb_res.vectors[0]) if emb_res.vectors else []
        sparse_vec = _build_sparse_query(query)

        # 2) Milvus Hybrid search (off the event loop)
        raw_rows: list[dict[str, Any]] = []
        milvus_failed = False
        if not compiled.no_results and dense_vec:
            try:
                include_internal = scope.role_bucket in {"admin", "manager"}
                tenant_ids = list(compiled.partition_names) if compiled.partition_names is not None else None
                raw_rows = await asyncio.to_thread(
                    self._milvus_search_fn,
                    dense_vec,
                    sparse_vec,
                    tenant_ids=tenant_ids,
                    top_k=max(top_k, candidate_k),
                    filter_expr=compiled.expression,
                    include_internal=include_internal,
                    role=scope.role_bucket,
                )
            except Exception as exc:  # noqa: BLE001
                milvus_failed = True
                logger.warning("[MultiSourceRetriever] Milvus hybrid search failed: {}", exc)

        # 3) Defense-in-depth scope, tenant & internal validation on every returned Milvus row
        scoped_chunks: list[EvidenceChunk] = []
        for idx, row in enumerate(raw_rows or []):
            if not isinstance(row, dict):
                continue
            merged, consistent = _merge_row_fields(row)
            if not consistent or not _passes_row_security(merged, scope, retrieval_scope):
                continue
            chunk = _row_to_chunk(merged, index=idx)
            if chunk is not None:
                scoped_chunks.append(chunk)

        # 4) Zero-recall self-healing via same-version READY VideoArtifact transcript BM25
        recovered = False
        preloaded_chapters: list[dict[str, Any]] = []
        if not scoped_chunks and scope.video_id is not None and scope.artifact_sha256:
            recovery_reason = (
                "milvus_error_transcript_bm25_recovery"
                if milvus_failed
                else "milvus_zero_recall_transcript_bm25_recovery"
            )
            recovered_chunks, actual_reason, preloaded_chapters = await self._recover_from_transcript(
                query, scope, top_k=top_k, reason=recovery_reason
            )
            if recovered_chunks:
                scoped_chunks = recovered_chunks
                recovered = True
            # Always record degraded_reason when zero-recall recovery path was entered
            degraded_reasons.append(actual_reason)
        elif milvus_failed:
            degraded_reasons.append("milvus_search_failed")

        # 5) Chapter tree enrichment
        chapter_chunks = await self._search_chapters(
            query, scope, preloaded_chapters=preloaded_chapters, limit=2
        )
        combined = scoped_chunks + chapter_chunks

        # 6) GPU-guarded Rerank (skip if <= 1 doc, skip_rerank, or already BM25 recovered)
        final_chunks = combined[:top_k]
        top1_rerank_score: float | None = None
        if len(combined) > 1 and not recovered and not skip_rerank:
            try:
                rr = await self._get_reranker().rerank(
                    query,
                    [c.content for c in combined],
                    top_k=min(len(combined), 20),
                )
                if rr.degraded_reason:
                    degraded_reasons.append(f"rerank:{rr.degraded_reason}")
                scored_pairs = [
                    (
                        c.model_copy(update={"score": round(float(s), 6)}),
                        normalize_rerank_score(float(s), backend=rr.backend),
                    )
                    for c, s in zip(combined[: rr.evaluated_count], rr.scores)
                ]
                scored_pairs.sort(key=lambda pair: -pair[1])
                if scored_pairs:
                    top1_rerank_score = scored_pairs[0][1]
                final_chunks = [pair[0] for pair in scored_pairs[:top_k]]
            except Exception as exc:  # noqa: BLE001
                logger.warning("[MultiSourceRetriever] Reranker failed, keeping fusion order: {}", exc)
                degraded_reasons.append("rerank:exception_passthrough")
                final_chunks = combined[:top_k]
        elif len(combined) == 1 and not recovered and not skip_rerank:
            try:
                rr = await self._get_reranker().rerank(query, [combined[0].content], top_k=1)
                if rr.scores:
                    top1_rerank_score = normalize_rerank_score(float(rr.scores[0]), backend=rr.backend)
            except Exception:  # noqa: BLE001
                pass

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RetrievalResult(
            chunks=final_chunks,
            degraded_reason=";".join(degraded_reasons) if degraded_reasons else None,
            query_vector=dense_vec or None,
            raw_milvus_count=len(raw_rows or []),
            recovered_from_transcript=recovered,
            latency_ms=elapsed_ms,
            channel_stats={
                "milvus_raw": len(raw_rows or []),
                "milvus_scoped": len(scoped_chunks) if not recovered else 0,
                "chapter_hits": len(chapter_chunks),
                "recovered_from_transcript": recovered,
            },
            top1_rerank_score=top1_rerank_score,
        )
