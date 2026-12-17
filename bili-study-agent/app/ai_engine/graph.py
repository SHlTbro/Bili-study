"""L2 4-node async LangGraph, EvidenceGuard [E1..E6] whitelist, and EduTutorEngine (T07)."""
from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from loguru import logger

from app.ai_engine.harness import BudgetExceededError, EduHarness, HarnessTurnContext
from app.ai_engine.retrievers import MultiSourceRetriever, normalize_rerank_score
from app.ai_engine.schemas import EvidenceChunk, RouteTier, StudyScope, VerifiedCitation
from app.ai_engine.socratic_skill import (
    DEFAULT_WINDOW_SIZE,
    SocraticSkill,
    SocraticState,
    redact_spoilers,
)
from app.core.providers import LLMProvider, ModelTier, get_llm_gateway, get_rerank_provider

MAX_EVIDENCE_ITEMS = 6
L1_ESCALATION_RERANK_THRESHOLD = 0.35
L2_RETRY_MIN_REMAINING_SECONDS = 6.0
DEFAULT_L1_BUDGET_SECONDS = 12.0
DEFAULT_L2_BUDGET_SECONDS = 25.0
_TIMESTAMP_TOLERANCE_SECONDS = 5.0
_TAIL_RESERVE_CHARS = 16

_EVIDENCE_TAG_RE = re.compile(r"[\[【]\s*[Ee](\d{1,3})\s*[\]】]")
_BARE_TIMESTAMP_RE = re.compile(
    r"(?:[\[【\(（]\s*)?"
    r"(?:(?P<h>\d{1,2}):(?P<m>\d{2}):(?P<s>\d{2})"
    r"|(?P<m2>\d{1,3}):(?P<s2>\d{2})"
    r"|(?P<m3>\d{1,3})分(?P<s3>\d{1,2})秒)"
    r"(?:\s*[\]】\)）])?"
)
_REWRITE_COMPLEX_MARKERS = (
    "对比",
    "区别",
    "比较",
    "推导",
    "证明",
    "一步步",
    "逐步",
    "综合",
    "先修",
    "为什么",
    "原理",
    "学习路径",
)


def _parse_timestamp_seconds(match: re.Match[str]) -> float | None:
    if match.group("h") is not None:
        return float(int(match.group("h")) * 3600 + int(match.group("m")) * 60 + int(match.group("s")))
    if match.group("m2") is not None:
        return float(int(match.group("m2")) * 60 + int(match.group("s2")))
    if match.group("m3") is not None:
        return float(int(match.group("m3")) * 60 + int(match.group("s3")))
    return None


def _clean_quote(text: str, *, max_len: int = 220) -> str:
    return " ".join((text or "").split())[:max_len]


def _citation_to_doc_dict(cit: VerifiedCitation) -> dict[str, Any]:
    """Build chat-compatible doc payload while preserving authoritative VideoArtifact timestamps."""
    return {
        "evidence_id": cit.evidence_id,
        "chunk_id": cit.chunk_id or cit.evidence_id,
        "doc_id": cit.chunk_id or cit.evidence_id,
        "title": cit.title or f"视频证据 [{cit.evidence_id}]",
        "content": cit.quote,
        "quote": cit.quote,
        "source": cit.source,
        "video_id": cit.video_id,
        "start_seconds": cit.start_seconds,
        "end_seconds": cit.end_seconds,
        "start_ms": cit.start_ms,
        "end_ms": cit.end_ms,
        "source_window_id": cit.source_window_id,
    }


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


class EvidenceStreamFilter:
    """Unified streaming lookahead filter combining 48-char Socratic anti-spoiler + EvidenceGuard stripping."""

    def __init__(
        self,
        guard: "EvidenceGuard",
        *,
        window_size: int = DEFAULT_WINDOW_SIZE,
        socratic_hint_level: int | None = None,
    ) -> None:
        self._guard = guard
        self.window_size = max(24, int(window_size))
        self._socratic_active = socratic_hint_level in (1, 2)
        self._buf: str = ""
        self.ungrounded_stripped: int = 0
        self.socratic_redacted: int = 0
        self._cited_ids: list[str] = []

    def _apply_socratic(self, text: str) -> str:
        if not self._socratic_active or not text:
            return text
        out, count = redact_spoilers(text)
        self.socratic_redacted += count
        return out

    def _apply_evidence(self, text: str) -> str:
        if not text:
            return text

        def _replace_tag(match: re.Match[str]) -> str:
            eid = f"E{int(match.group(1))}"
            if eid in self._guard.evidence_map:
                if eid not in self._cited_ids:
                    self._cited_ids.append(eid)
                return f"[{eid}]"
            self.ungrounded_stripped += 1
            return ""

        text = _EVIDENCE_TAG_RE.sub(_replace_tag, text)

        def _replace_ts(match: re.Match[str]) -> str:
            sec = _parse_timestamp_seconds(match)
            if sec is None:
                return match.group(0)
            if self._guard.is_timestamp_grounded(sec):
                return match.group(0)
            self.ungrounded_stripped += 1
            return ""

        return _BARE_TIMESTAMP_RE.sub(_replace_ts, text)

    def feed(self, delta: str) -> str:
        if not delta:
            return ""
        self._buf += delta
        if self._socratic_active:
            self._buf = self._apply_socratic(self._buf)
        if len(self._buf) <= self.window_size:
            return ""
        safe_split = max(0, len(self._buf) - _TAIL_RESERVE_CHARS)
        head = self._apply_evidence(self._buf[:safe_split])
        self._buf = head + self._buf[safe_split:]
        if len(self._buf) <= self.window_size:
            return ""
        emit_len = len(self._buf) - self.window_size
        out = self._buf[:emit_len]
        self._buf = self._buf[emit_len:]
        return out

    def flush(self) -> str:
        if not self._buf:
            return ""
        text = self._buf
        self._buf = ""
        if self._socratic_active:
            text = self._apply_socratic(text)
        return self._apply_evidence(text)

    def resolved_citations(self, *, fallback_top_n: int = 0) -> list[VerifiedCitation]:
        if self._cited_ids:
            return [self._guard.evidence_map[eid] for eid in self._cited_ids if eid in self._guard.evidence_map]
        if fallback_top_n > 0:
            return list(self._guard.evidence_map.values())[:fallback_top_n]
        return []


class EvidenceGuard:
    """Server-authoritative [E1..E6] whitelist and deterministic timestamp expansion."""

    def __init__(self, evidence_map: dict[str, VerifiedCitation]) -> None:
        self.evidence_map: dict[str, VerifiedCitation] = dict(evidence_map)
        self._intervals: list[tuple[float, float]] = []
        for cit in self.evidence_map.values():
            if cit.start_seconds is not None:
                end_s = cit.end_seconds if cit.end_seconds is not None else cit.start_seconds + 30.0
                self._intervals.append((cit.start_seconds, max(cit.start_seconds, end_s)))

    @classmethod
    def from_chunks(cls, chunks: Sequence[EvidenceChunk]) -> "EvidenceGuard":
        mapping: dict[str, VerifiedCitation] = {}
        for idx, chunk in enumerate(list(chunks)[:MAX_EVIDENCE_ITEMS], start=1):
            eid = f"E{idx}"
            start_s = round(chunk.start_ms / 1000.0, 2) if chunk.start_ms is not None else None
            end_s = round(chunk.end_ms / 1000.0, 2) if chunk.end_ms is not None else None
            mapping[eid] = VerifiedCitation(
                evidence_id=eid,
                video_id=chunk.video_id,
                start_seconds=start_s,
                end_seconds=end_s,
                start_ms=chunk.start_ms,
                end_ms=chunk.end_ms,
                source_window_id=chunk.source_window_id,
                quote=_clean_quote(chunk.content),
                title=chunk.title,
                source=chunk.source,
                chunk_id=chunk.chunk_id,
            )
        return cls(mapping)

    def is_timestamp_grounded(self, seconds: float) -> bool:
        for start_s, end_s in self._intervals:
            if (start_s - _TIMESTAMP_TOLERANCE_SECONDS) <= seconds <= (end_s + _TIMESTAMP_TOLERANCE_SECONDS):
                return True
        return False

    def create_stream_filter(
        self,
        *,
        window_size: int = DEFAULT_WINDOW_SIZE,
        socratic_hint_level: int | None = None,
    ) -> EvidenceStreamFilter:
        return EvidenceStreamFilter(
            self,
            window_size=window_size,
            socratic_hint_level=socratic_hint_level,
        )

    def sanitize_text(self, text: str) -> tuple[str, list[VerifiedCitation], int]:
        flt = self.create_stream_filter()
        out = flt.feed(text) + flt.flush()
        return out, flt.resolved_citations(), flt.ungrounded_stripped

    def format_prompt_context(self) -> str:
        if not self.evidence_map:
            return "（暂无检索到的课程证据片段）"
        lines: list[str] = []
        for eid, cit in self.evidence_map.items():
            ts = ""
            if cit.start_seconds is not None:
                mm, ss = divmod(int(cit.start_seconds), 60)
                ts = f" [{mm:02d}:{ss:02d}]"
            title = f" {cit.title}" if cit.title else ""
            lines.append(f"[{eid}]{title}{ts}: {cit.quote}")
        return "\n".join(lines)


async def default_kg_prereq_retriever(scope: StudyScope, query: str) -> list[EvidenceChunk]:
    """Query Neo4j 1..4 hop upstream prerequisite subgraph for matching course KPs; silently skip on error."""
    try:
        from app.database import fetch_all
        from app.domains.kg.neo4j_repo import query_upstream_subgraph

        kp_rows = await fetch_all(
            """
            SELECT kp_code, name, aliases_json, primary_video_id, primary_start_ms, primary_end_ms
            FROM kg_knowledge_point
            WHERE series_id = %s
            ORDER BY topo_level ASC, kp_code ASC
            LIMIT 80
            """,
            (int(scope.series_id),),
        )
        if not kp_rows:
            return []

        lowered_q = (query or "").lower()
        matched_codes: list[str] = []
        for row in kp_rows:
            name = str(row.get("name") or "").strip()
            code = str(row.get("kp_code") or "").strip()
            if not code:
                continue
            if (name and name.lower() in lowered_q) or code.lower() in lowered_q:
                matched_codes.append(code)
            if len(matched_codes) >= 2:
                break
        if not matched_codes:
            return []

        out: list[EvidenceChunk] = []
        seen: set[str] = set()
        for kp_code in matched_codes:
            sub = await query_upstream_subgraph(int(scope.series_id), kp_code, max_hops=4)
            target = sub.get("target")
            ancestors = sub.get("ancestors") or []
            if not ancestors:
                continue
            target_name = target.get("name", kp_code) if isinstance(target, dict) else kp_code
            for anc in ancestors[:4]:
                code = str(anc.get("kp_code") or "")
                if not code or code in seen:
                    continue
                seen.add(code)
                vid = int(anc.get("primary_video_id") or 0) or scope.video_id
                start_ms = int(anc.get("primary_start_ms") or 0)
                end_ms = int(anc.get("primary_end_ms") or 0)
                out.append(
                    EvidenceChunk(
                        chunk_id=f"kg:{scope.series_id}:{code}",
                        content=(
                            f"先修知识点（距「{target_name}」{anc.get('hop', 1)}跳）："
                            f"{anc.get('name', code)}（code={code}）"
                        ),
                        source="neo4j_prereq",
                        score=round(max(0.2, 0.85 - 0.12 * int(anc.get("hop", 1))), 4),
                        video_id=vid,
                        series_id=scope.series_id,
                        session_id=scope.session_id,
                        start_ms=start_ms if start_ms >= 0 else None,
                        end_ms=end_ms if end_ms > start_ms else None,
                        title=f"先修：{anc.get('name', code)}",
                    )
                )
        return out
    except Exception as exc:  # noqa: BLE001
        logger.debug("[L2Graph] Neo4j/KG prereq lookup skipped silently: {}", exc)
        return []


@dataclass(frozen=True)
class TutorEvent:
    """Typed SSE event yielded by EduTutorEngine.stream_turn()."""

    event: str
    data: dict[str, Any]


class _EduGraphState(TypedDict, total=False):
    query: str
    scope: StudyScope
    tutor_mode: str
    hint_level: int | None
    history_turns: list[tuple[str, str]]
    planned_queries: list[str]
    rewrite_query: str | None
    candidate_chunks: list[EvidenceChunk]
    top_chunks: list[EvidenceChunk]
    rerank_top1: float
    retry_count: int
    deadline_monotonic: float
    degraded_reasons: list[str]
    raw_retrieved_count: int
    answer: str
    citations: list[VerifiedCitation]
    ungrounded_stripped: int
    socratic_redacted: int
    llm_tokens: int


def _build_tutor_messages(
    *,
    query: str,
    guard: EvidenceGuard,
    tutor_mode: str,
    hint_level: int | None,
    history_turns: Sequence[tuple[str, str]] = (),
) -> list[dict[str, str]]:
    sys_parts = [
        "你是 Bili-Study 课程伴学助教。请严格依据下方编号课程证据 [E1]..[E6] 回答学生提问。",
        "规则：引用事实时必须标注对应编号如 [E1]；严禁编造不存在的编号（如 [E9]）或编造未在证据中出现的视频时间点。",
    ]
    if tutor_mode == "socratic" and hint_level is not None:
        sys_parts.append(SocraticSkill.build_prompt_instruction(hint_level))
    sys_parts.append("课程证据：\n" + guard.format_prompt_context())
    messages: list[dict[str, str]] = [{"role": "system", "content": "\n\n".join(sys_parts)}]
    for role, content in list(history_turns)[-6:]:
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)[:800]})
    messages.append({"role": "user", "content": query})
    return messages


def _dedupe_chunks(chunks: Sequence[EvidenceChunk]) -> list[EvidenceChunk]:
    seen: set[str] = set()
    out: list[EvidenceChunk] = []
    for c in chunks:
        if c.chunk_id in seen:
            continue
        seen.add(c.chunk_id)
        out.append(c)
    return out


def _should_llm_rewrite(query: str) -> bool:
    cleaned = (query or "").strip()
    if len(cleaned) >= 24 or (cleaned.count("?") + cleaned.count("？")) >= 2:
        return True
    lowered = cleaned.lower()
    return any(m in lowered for m in _REWRITE_COMPLEX_MARKERS)


class EduTutorEngine:
    """Async tutoring engine: EduHarness (L0/L1) + dynamic L2 4-node LangGraph + Socratic/Evidence guards."""

    def __init__(
        self,
        *,
        harness: EduHarness,
        llm: LLMProvider | None = None,
        socratic_skill: SocraticSkill | None = None,
        kg_retriever: Callable[[StudyScope, str], Awaitable[list[EvidenceChunk]]] | None = None,
        l1_budget_s: float = DEFAULT_L1_BUDGET_SECONDS,
        l2_budget_s: float = DEFAULT_L2_BUDGET_SECONDS,
        escalation_threshold: float = L1_ESCALATION_RERANK_THRESHOLD,
        retry_min_remaining_s: float = L2_RETRY_MIN_REMAINING_SECONDS,
    ) -> None:
        self.harness = harness
        self._llm = llm
        self.socratic_skill = socratic_skill or SocraticSkill()
        self._kg_retriever = kg_retriever or default_kg_prereq_retriever
        self.l1_budget_s = max(0.05, float(l1_budget_s))
        self.l2_budget_s = max(0.05, float(l2_budget_s))
        self.escalation_threshold = float(escalation_threshold)
        self.retry_min_remaining_s = float(retry_min_remaining_s)

    def _get_llm(self) -> LLMProvider:
        if self._llm is None:
            self._llm = get_llm_gateway()
        return self._llm

    def _get_reranker(self) -> Any:
        retriever = self.harness.retriever
        if retriever is not None and hasattr(retriever, "_get_reranker"):
            return retriever._get_reranker()
        return get_rerank_provider()

    def _compile_l2_graph(
        self,
        *,
        event_queue: asyncio.Queue[tuple[str, Any] | None],
        initial_chunks: Sequence[EvidenceChunk],
    ) -> Any:
        llm = self._get_llm()
        retriever: MultiSourceRetriever | None = self.harness.retriever
        kg_retriever = self._kg_retriever
        reranker = self._get_reranker()
        escalation_threshold = self.escalation_threshold
        retry_min_remaining_s = self.retry_min_remaining_s

        async def plan_query(state: _EduGraphState) -> dict[str, Any]:
            query = state["query"]
            remaining = state["deadline_monotonic"] - time.monotonic()
            if not _should_llm_rewrite(query) or remaining < 4.0:
                return {"planned_queries": [query], "rewrite_query": None}
            try:
                async with asyncio.timeout(min(3.0, max(0.2, remaining - 2.0))):
                    res = await llm.complete(
                        [
                            {
                                "role": "system",
                                "content": "将学生的复杂课程提问改写为最多2条简短检索子句，每行一条，不要编号和解释。",
                            },
                            {"role": "user", "content": query},
                        ],
                        tier=ModelTier.FAST,
                        max_tokens=120,
                        temperature=0.0,
                    )
                lines = [ln.strip("-•*0123456789.、 \t") for ln in (res.content or "").splitlines()]
                rewritten = [ln for ln in lines if ln][:2]
                if rewritten:
                    planned = [query] + [q for q in rewritten if q != query]
                    return {
                        "planned_queries": planned[:2],
                        "rewrite_query": " ; ".join(rewritten),
                    }
            except Exception as exc:  # noqa: BLE001
                logger.debug("[L2Graph] plan_query FAST rewrite skipped: {}", exc)
            return {"planned_queries": [query], "rewrite_query": None}

        async def parallel_retrieve(state: _EduGraphState) -> dict[str, Any]:
            scope = state["scope"]
            retry_count = int(state.get("retry_count") or 0)
            queries = list(state.get("planned_queries") or [state["query"]])
            if retry_count > 0:
                # Relaxed broad recall pass on retry
                queries = [state["query"]]
            cand_k = 30 if retry_count > 0 else 20
            top_k = 12 if retry_count > 0 else 8
            degraded = list(state.get("degraded_reasons") or [])

            async def _run_milvus(q: str) -> tuple[list[EvidenceChunk], int, str | None]:
                if retriever is None:
                    return [], 0, None
                res = await retriever.retrieve(
                    q,
                    scope=scope,
                    top_k=top_k,
                    candidate_k=cand_k,
                    skip_rerank=True,
                )
                return list(res.chunks), int(res.raw_milvus_count), res.degraded_reason

            async def _run_chapters() -> list[EvidenceChunk]:
                if retriever is None:
                    return []
                return await retriever.search_chapters(state["query"], scope, limit=3)

            async def _run_kg() -> list[EvidenceChunk]:
                try:
                    return list(await _maybe_await(kg_retriever(scope, state["query"])))
                except Exception as exc:  # noqa: BLE001
                    logger.debug("[L2Graph] Neo4j channel skipped silently: {}", exc)
                    return []

            tasks = [_run_milvus(q) for q in queries[:2]] + [_run_chapters(), _run_kg()]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            collected: list[EvidenceChunk] = list(state.get("candidate_chunks") or initial_chunks)
            raw_count = int(state.get("raw_retrieved_count") or 0)
            milvus_count = len(queries[:2])
            for idx, item in enumerate(results):
                if isinstance(item, Exception):
                    if idx < milvus_count:
                        degraded.append("l2_milvus_error")
                    continue
                if idx < milvus_count:
                    chunks_i, raw_i, deg_i = item
                    collected.extend(chunks_i)
                    raw_count += raw_i
                    if deg_i and deg_i not in degraded:
                        degraded.append(deg_i)
                else:
                    collected.extend(item)

            return {
                "candidate_chunks": _dedupe_chunks(collected),
                "raw_retrieved_count": raw_count,
                "degraded_reasons": degraded,
            }

        async def rerank_and_gate(state: _EduGraphState) -> dict[str, Any]:
            candidates = list(state.get("candidate_chunks") or [])[:20]
            retry_count = int(state.get("retry_count") or 0)
            degraded = list(state.get("degraded_reasons") or [])
            if not candidates:
                remaining = state["deadline_monotonic"] - time.monotonic()
                needs_retry = retry_count == 0 and remaining > retry_min_remaining_s
                return {
                    "top_chunks": [],
                    "rerank_top1": 0.0,
                    "retry_count": retry_count + 1 if needs_retry else retry_count,
                    "degraded_reasons": degraded,
                }

            top_chunks = candidates[:MAX_EVIDENCE_ITEMS]
            top1_score = 0.0
            try:
                rr = await reranker.rerank(
                    state["query"],
                    [c.content for c in candidates],
                    top_k=min(len(candidates), 20),
                )
                if rr.degraded_reason and f"rerank:{rr.degraded_reason}" not in degraded:
                    degraded.append(f"rerank:{rr.degraded_reason}")
                scored = [
                    (
                        c.model_copy(update={"score": round(float(s), 6)}),
                        normalize_rerank_score(float(s), backend=rr.backend),
                    )
                    for c, s in zip(candidates[: rr.evaluated_count], rr.scores)
                ]
                scored.sort(key=lambda pair: -pair[1])
                if scored:
                    top1_score = scored[0][1]
                    top_chunks = [pair[0] for pair in scored[:MAX_EVIDENCE_ITEMS]]
            except Exception as exc:  # noqa: BLE001
                logger.warning("[L2Graph] rerank_and_gate fallback passthrough: {}", exc)
                degraded.append("l2_rerank_passthrough")
                top1_score = 0.5

            remaining = state["deadline_monotonic"] - time.monotonic()
            needs_retry = (
                (len(top_chunks) < 2 or top1_score < escalation_threshold)
                and retry_count == 0
                and remaining > retry_min_remaining_s
            )
            return {
                "top_chunks": top_chunks,
                "rerank_top1": top1_score,
                "retry_count": retry_count + 1 if needs_retry else retry_count,
                "degraded_reasons": degraded,
            }

        def _route_after_gate(state: _EduGraphState) -> str:
            top_chunks = state.get("top_chunks") or []
            top1 = float(state.get("rerank_top1") or 0.0)
            retry_count = int(state.get("retry_count") or 0)
            remaining = state["deadline_monotonic"] - time.monotonic()
            if (len(top_chunks) < 2 or top1 < escalation_threshold) and retry_count == 1 and remaining > retry_min_remaining_s:
                return "parallel_retrieve"
            return "stream_synthesize"

        async def stream_synthesize(state: _EduGraphState) -> dict[str, Any]:
            top_chunks = list(state.get("top_chunks") or [])[:MAX_EVIDENCE_ITEMS]
            guard = EvidenceGuard.from_chunks(top_chunks)
            degraded = list(state.get("degraded_reasons") or [])
            await event_queue.put(
                (
                    "retrieval",
                    {
                        "guard": guard,
                        "raw_retrieved_count": int(state.get("raw_retrieved_count") or len(top_chunks)),
                        "rewrite_query": state.get("rewrite_query"),
                        "degraded_reason": ";".join(degraded) if degraded else None,
                    },
                )
            )

            socratic_lvl = state.get("hint_level") if state.get("tutor_mode") == "socratic" else None
            stream_filter = guard.create_stream_filter(
                window_size=DEFAULT_WINDOW_SIZE,
                socratic_hint_level=socratic_lvl,
            )
            messages = _build_tutor_messages(
                query=state["query"],
                guard=guard,
                tutor_mode=state.get("tutor_mode") or "standard",
                hint_level=socratic_lvl,
                history_turns=state.get("history_turns") or (),
            )

            emitted_parts: list[str] = []
            llm_tokens = 0
            remaining = max(0.05, state["deadline_monotonic"] - time.monotonic())
            try:
                async with asyncio.timeout(remaining):
                    async for chunk in llm.stream(messages, tier=ModelTier.STRONG):
                        if chunk.usage is not None and chunk.usage.total_tokens:
                            llm_tokens = max(llm_tokens, int(chunk.usage.total_tokens))
                        if chunk.delta:
                            safe_delta = stream_filter.feed(chunk.delta)
                            if safe_delta:
                                emitted_parts.append(safe_delta)
                                await event_queue.put(("token", safe_delta))
            except (TimeoutError, BudgetExceededError):
                degraded.append("l2_budget_timeout")
            finally:
                tail = stream_filter.flush()
                if tail:
                    emitted_parts.append(tail)
                    await event_queue.put(("token", tail))

            if not emitted_parts and "l2_budget_timeout" in degraded:
                fallback_msg = "当前深度推理超时，已为你保留已检索到的本节课程证据，请点击下方时间戳定位或稍后重试。"
                emitted_parts.append(fallback_msg)
                await event_queue.put(("token", fallback_msg))

            citations = stream_filter.resolved_citations(fallback_top_n=min(3, len(guard.evidence_map)))
            return {
                "answer": "".join(emitted_parts),
                "citations": citations,
                "ungrounded_stripped": stream_filter.ungrounded_stripped,
                "socratic_redacted": stream_filter.socratic_redacted,
                "llm_tokens": llm_tokens,
                "degraded_reasons": degraded,
            }

        builder: StateGraph = StateGraph(_EduGraphState)
        builder.add_node("plan_query", plan_query)
        builder.add_node("parallel_retrieve", parallel_retrieve)
        builder.add_node("rerank_and_gate", rerank_and_gate)
        builder.add_node("stream_synthesize", stream_synthesize)

        builder.add_edge(START, "plan_query")
        builder.add_edge("plan_query", "parallel_retrieve")
        builder.add_edge("parallel_retrieve", "rerank_and_gate")
        builder.add_conditional_edges(
            "rerank_and_gate",
            _route_after_gate,
            {
                "parallel_retrieve": "parallel_retrieve",
                "stream_synthesize": "stream_synthesize",
            },
        )
        builder.add_edge("stream_synthesize", END)
        return builder.compile()

    async def stream_turn(
        self,
        *,
        query: str,
        user_id: int,
        role: Any = None,
        study_context_id: str | None = None,
        session_id: int | None = None,
        chat_session_id: str | None = None,
        requested_series_id: int | None = None,
        requested_session_id: int | None = None,
        requested_video_id: int | None = None,
        tutor_mode: str = "standard",
        question_id: str | int | None = None,
        reveal_answer: bool = False,
        history_turns: Sequence[tuple[str, str]] = (),
        top_k: int = 6,
    ) -> AsyncIterator[TutorEvent]:
        """Execute one full tutoring turn and yield frozen SSE events (start/retrieval/token/done/error)."""
        t0 = time.perf_counter()
        normalized_mode = "socratic" if str(tutor_mode or "").strip().lower() == "socratic" else "standard"

        # Pre-stream authorization & L0/L1 harness preparation (AppException 403 propagates before SSE opens)
        turn_ctx: HarnessTurnContext = await self.harness.prepare_turn(
            query,
            user_id=user_id,
            role=role,
            study_context_id=study_context_id,
            session_id=session_id,
            requested_series_id=requested_series_id,
            requested_session_id=requested_session_id,
            requested_video_id=requested_video_id,
            tutor_mode=normalized_mode,
            has_history=bool(history_turns) or normalized_mode == "socratic",
            top_k=top_k,
        )

        # Socratic Redis Hash state transition (1 -> 2 -> 3)
        socratic_state: SocraticState | None = None
        if normalized_mode == "socratic":
            socratic_state = await self.socratic_skill.load_or_advance(
                user_id=turn_ctx.scope.user_id,
                session_id=turn_ctx.scope.session_id or chat_session_id or 0,
                question_id=question_id or "default",
                reveal_answer=reveal_answer,
            )
        hint_level = socratic_state.hint_level if socratic_state is not None else None
        out_session_id = chat_session_id or (str(turn_ctx.scope.session_id) if turn_ctx.scope.session_id else None)

        # Determine initial tier & dynamic L1 -> L2 escalation
        route_tier = turn_ctx.route.tier
        cache_hit = bool(turn_ctx.cache_hit and turn_ctx.cache_hit.hit)
        retrieval = turn_ctx.retrieval
        initial_chunks: list[EvidenceChunk] = list(retrieval.chunks) if retrieval is not None else []
        top1_score = getattr(retrieval, "top1_rerank_score", None)
        if (
            turn_ctx.short_circuit_answer is None
            and route_tier == RouteTier.L1
            and (
                (top1_score is not None and top1_score < self.escalation_threshold)
                or len(initial_chunks) == 0
            )
        ):
            route_tier = RouteTier.L2

        yield TutorEvent(
            event="start",
            data={
                "session_id": out_session_id,
                "query": query,
                "route_tier": route_tier.value,
                "cache_hit": cache_hit,
                "hint_level": hint_level,
                "tutor_mode": normalized_mode,
            },
        )

        # Case A: L0 short-circuit (greeting or L0 semantic cache hit)
        if turn_ctx.short_circuit_answer is not None:
            raw_cits = list(turn_ctx.short_circuit_citations or [])
            yield TutorEvent(
                event="retrieval",
                data={
                    "docs": raw_cits,
                    "graph_entities": [],
                    "citations": raw_cits,
                    "retrieved_count": len(raw_cits),
                    "final_count": len(raw_cits),
                    "rewrite_query": None,
                    "degraded_reason": turn_ctx.degraded_reason,
                    "mcp_tool_calls": [],
                    "route_tier": RouteTier.L0.value,
                    "cache_hit": cache_hit,
                    "hint_level": hint_level,
                },
            )
            answer = turn_ctx.short_circuit_answer
            l0_socratic_redacted = 0
            if normalized_mode == "socratic" and hint_level in (1, 2):
                flt = EvidenceGuard({}).create_stream_filter(
                    window_size=DEFAULT_WINDOW_SIZE,
                    socratic_hint_level=hint_level,
                )
                answer = flt.feed(answer) + flt.flush()
                l0_socratic_redacted = flt.socratic_redacted
            if answer:
                yield TutorEvent(event="token", data={"delta": answer})
            latency_ms = int(round((time.perf_counter() - t0) * 1000.0))
            yield TutorEvent(
                event="done",
                data={
                    "code": 0,
                    "message": "ok",
                    "data": {
                        "session_id": out_session_id,
                        "message_id": None,
                        "retrieved_count": len(raw_cits),
                        "final_count": len(raw_cits),
                        "latency_ms": latency_ms,
                        "rewrite_query": None,
                        "degraded_reason": turn_ctx.degraded_reason,
                        "route_tier": RouteTier.L0.value,
                        "cache_hit": cache_hit,
                        "hint_level": hint_level,
                        "citations": raw_cits,
                        "ungrounded_stripped": 0,
                        "metrics": {
                            "latency_ms": latency_ms,
                            "llm_tokens": 0,
                            "rerank_top1": None,
                            "socratic_redacted": l0_socratic_redacted,
                            "retry_count": 0,
                        },
                    },
                },
            )
            return

        # Case B: L1 fast single-hop streaming (12s total budget)
        if route_tier == RouteTier.L1:
            guard = EvidenceGuard.from_chunks(initial_chunks)
            all_docs = [_citation_to_doc_dict(c) for c in guard.evidence_map.values()]
            raw_count = int(getattr(retrieval, "raw_milvus_count", len(initial_chunks)) or len(initial_chunks))
            yield TutorEvent(
                event="retrieval",
                data={
                    "docs": all_docs,
                    "graph_entities": [],
                    "citations": [c.model_dump() for c in guard.evidence_map.values()],
                    "retrieved_count": raw_count,
                    "final_count": len(all_docs),
                    "rewrite_query": None,
                    "degraded_reason": turn_ctx.degraded_reason,
                    "mcp_tool_calls": [],
                    "route_tier": RouteTier.L1.value,
                    "cache_hit": False,
                    "hint_level": hint_level,
                },
            )

            socratic_lvl = hint_level if normalized_mode == "socratic" else None
            stream_filter = guard.create_stream_filter(
                window_size=DEFAULT_WINDOW_SIZE,
                socratic_hint_level=socratic_lvl,
            )
            messages = _build_tutor_messages(
                query=query,
                guard=guard,
                tutor_mode=normalized_mode,
                hint_level=socratic_lvl,
                history_turns=history_turns,
            )
            emitted_parts: list[str] = []
            llm_tokens = 0
            degraded_extra: str | None = None
            elapsed_s = time.perf_counter() - t0
            remaining_s = max(0.05, self.l1_budget_s - elapsed_s)

            try:
                async with asyncio.timeout(remaining_s):
                    async for chunk in self._get_llm().stream(messages, tier=ModelTier.FAST):
                        if chunk.usage is not None and chunk.usage.total_tokens:
                            llm_tokens = max(llm_tokens, int(chunk.usage.total_tokens))
                        if chunk.delta:
                            safe_delta = stream_filter.feed(chunk.delta)
                            if safe_delta:
                                emitted_parts.append(safe_delta)
                                yield TutorEvent(event="token", data={"delta": safe_delta})
            except (TimeoutError, BudgetExceededError):
                degraded_extra = "l1_budget_timeout"
            finally:
                tail = stream_filter.flush()
                if tail:
                    emitted_parts.append(tail)
                    yield TutorEvent(event="token", data={"delta": tail})

            if not emitted_parts and degraded_extra:
                fallback = "当前回答生成超时，请参考已检索到的视频证据片段或稍后重试。"
                emitted_parts.append(fallback)
                yield TutorEvent(event="token", data={"delta": fallback})

            final_answer = "".join(emitted_parts)
            citations = stream_filter.resolved_citations(fallback_top_n=min(3, len(guard.evidence_map)))
            cit_dicts = [c.model_dump() for c in citations]
            merged_degraded = ";".join(r for r in (turn_ctx.degraded_reason, degraded_extra) if r) or None
            latency_ms = int(round((time.perf_counter() - t0) * 1000.0))

            await self.harness.finalize_turn(
                turn_ctx,
                query=query,
                answer=final_answer,
                citations=cit_dicts,
                llm_tokens=llm_tokens,
                total_latency_ms=latency_ms,
                degraded_reason=degraded_extra,
            )

            yield TutorEvent(
                event="done",
                data={
                    "code": 0,
                    "message": "ok",
                    "data": {
                        "session_id": out_session_id,
                        "message_id": None,
                        "retrieved_count": raw_count,
                        "final_count": len(all_docs),
                        "latency_ms": latency_ms,
                        "rewrite_query": None,
                        "degraded_reason": merged_degraded,
                        "route_tier": RouteTier.L1.value,
                        "cache_hit": False,
                        "hint_level": hint_level,
                        "citations": cit_dicts,
                        "ungrounded_stripped": stream_filter.ungrounded_stripped,
                        "metrics": {
                            "latency_ms": latency_ms,
                            "llm_tokens": llm_tokens,
                            "rerank_top1": top1_score,
                            "socratic_redacted": stream_filter.socratic_redacted,
                            "retry_count": 0,
                        },
                    },
                },
            )
            return

        # Case C: L2 4-node async LangGraph (25s total budget, real-time asyncio.Queue streaming)
        event_queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
        compiled_graph = self._compile_l2_graph(
            event_queue=event_queue,
            initial_chunks=initial_chunks,
        )
        deadline = time.monotonic() + max(0.1, self.l2_budget_s - (time.perf_counter() - t0))
        init_state: _EduGraphState = {
            "query": query,
            "scope": turn_ctx.scope,
            "tutor_mode": normalized_mode,
            "hint_level": hint_level,
            "history_turns": list(history_turns),
            "candidate_chunks": initial_chunks,
            "raw_retrieved_count": int(getattr(retrieval, "raw_milvus_count", len(initial_chunks)) or 0),
            "retry_count": 0,
            "deadline_monotonic": deadline,
            "degraded_reasons": [turn_ctx.degraded_reason] if turn_ctx.degraded_reason else [],
        }

        graph_result: dict[str, Any] = {}
        graph_error: Exception | None = None

        async def _run_graph() -> None:
            nonlocal graph_result, graph_error
            try:
                remaining = max(0.05, deadline - time.monotonic())
                async with asyncio.timeout(remaining):
                    graph_result = await compiled_graph.ainvoke(init_state)
            except (TimeoutError, BudgetExceededError):
                graph_result = {
                    "degraded_reasons": list(init_state.get("degraded_reasons") or []) + ["l2_budget_timeout"],
                }
            except Exception as exc:  # noqa: BLE001
                graph_error = exc
            finally:
                await event_queue.put(None)

        graph_task = asyncio.create_task(_run_graph())
        retrieval_emitted = False
        streamed_parts: list[str] = []
        last_guard = EvidenceGuard.from_chunks(initial_chunks)

        try:
            while True:
                item = await event_queue.get()
                if item is None:
                    break
                kind, payload = item
                if kind == "retrieval":
                    retrieval_emitted = True
                    last_guard = payload["guard"]
                    docs_out = [_citation_to_doc_dict(c) for c in last_guard.evidence_map.values()]
                    yield TutorEvent(
                        event="retrieval",
                        data={
                            "docs": docs_out,
                            "graph_entities": [],
                            "citations": [c.model_dump() for c in last_guard.evidence_map.values()],
                            "retrieved_count": int(payload["raw_retrieved_count"]),
                            "final_count": len(docs_out),
                            "rewrite_query": payload.get("rewrite_query"),
                            "degraded_reason": payload.get("degraded_reason"),
                            "mcp_tool_calls": [],
                            "route_tier": RouteTier.L2.value,
                            "cache_hit": False,
                            "hint_level": hint_level,
                        },
                    )
                elif kind == "token":
                    streamed_parts.append(payload)
                    yield TutorEvent(event="token", data={"delta": payload})
        finally:
            if not graph_task.done():
                graph_task.cancel()
            await asyncio.gather(graph_task, return_exceptions=True)

        if graph_error is not None:
            raise graph_error

        if not retrieval_emitted:
            docs_out = [_citation_to_doc_dict(c) for c in last_guard.evidence_map.values()]
            yield TutorEvent(
                event="retrieval",
                data={
                    "docs": docs_out,
                    "graph_entities": [],
                    "citations": [c.model_dump() for c in last_guard.evidence_map.values()],
                    "retrieved_count": len(docs_out),
                    "final_count": len(docs_out),
                    "rewrite_query": None,
                    "degraded_reason": "l2_budget_timeout",
                    "mcp_tool_calls": [],
                    "route_tier": RouteTier.L2.value,
                    "cache_hit": False,
                    "hint_level": hint_level,
                },
            )

        degraded_list = [r for r in (graph_result.get("degraded_reasons") or []) if r]
        if not streamed_parts and degraded_list:
            fallback = "当前深度推理超时，请点击已检索到的课程证据时间戳或稍后重试。"
            streamed_parts.append(fallback)
            yield TutorEvent(event="token", data={"delta": fallback})

        final_answer = "".join(streamed_parts)
        citations_obj: list[VerifiedCitation] = list(
            graph_result.get("citations") or list(last_guard.evidence_map.values())[:3]
        )
        cit_dicts = [c.model_dump() for c in citations_obj]
        ungrounded_stripped = int(graph_result.get("ungrounded_stripped") or 0)
        socratic_redacted = int(graph_result.get("socratic_redacted") or 0)
        llm_tokens = int(graph_result.get("llm_tokens") or 0)
        rerank_top1 = graph_result.get("rerank_top1")
        retry_count = int(graph_result.get("retry_count") or 0)
        merged_degraded = ";".join(dict.fromkeys(degraded_list)) if degraded_list else None
        latency_ms = int(round((time.perf_counter() - t0) * 1000.0))

        # Record upgraded L2 tier on turn_ctx for audit consistency
        turn_ctx.route = type(turn_ctx.route)(
            tier=RouteTier.L2,
            intent=turn_ctx.route.intent,
            skip_retrieval=False,
            cache_eligible=turn_ctx.route.cache_eligible,
            latency_ms=turn_ctx.route.latency_ms,
            reason=turn_ctx.route.reason if turn_ctx.route.tier == RouteTier.L2 else "l1_rerank_escalated_to_l2",
        )
        await self.harness.finalize_turn(
            turn_ctx,
            query=query,
            answer=final_answer,
            citations=cit_dicts,
            llm_tokens=llm_tokens,
            total_latency_ms=latency_ms,
            degraded_reason=merged_degraded,
        )

        yield TutorEvent(
            event="done",
            data={
                "code": 0,
                "message": "ok",
                "data": {
                    "session_id": out_session_id,
                    "message_id": None,
                    "retrieved_count": int(graph_result.get("raw_retrieved_count") or len(last_guard.evidence_map)),
                    "final_count": len(last_guard.evidence_map),
                    "latency_ms": latency_ms,
                    "rewrite_query": graph_result.get("rewrite_query"),
                    "degraded_reason": merged_degraded,
                    "route_tier": RouteTier.L2.value,
                    "cache_hit": False,
                    "hint_level": hint_level,
                    "citations": cit_dicts,
                    "ungrounded_stripped": ungrounded_stripped,
                    "metrics": {
                        "latency_ms": latency_ms,
                        "llm_tokens": llm_tokens,
                        "rerank_top1": rerank_top1,
                        "socratic_redacted": socratic_redacted,
                        "retry_count": retry_count,
                    },
                },
            },
        )
