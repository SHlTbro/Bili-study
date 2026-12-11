"""EduHarness guardrails 1-3: ScopeGuard, ComplexityRouter, BudgetBreaker (T06)."""
from __future__ import annotations

import asyncio
import contextvars
import inspect
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, TypeVar

from app.ai_engine.schemas import RouteTier, StudyScope
from app.auth.schemas import UserRole
from app.common.exceptions import AppException

_T = TypeVar("_T")
_TOTAL_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "eduharness_total_deadline",
    default=None,
)

_GREETING_RE = re.compile(
    r"^\s*(你好|您好|嗨|哈喽|早安|早上好|下午好|晚上好|在吗|谢谢|感谢|多谢|拜拜|再见|hello|hi|hey|thanks|thank you)[\s!！。.~～?？]*$",
    re.IGNORECASE,
)
_COMPLEX_KEYWORDS = (
    "对比",
    "区别",
    "比较",
    "推导",
    "证明",
    "一步步",
    "逐步",
    "综合",
    "举一反三",
    "报错",
    "调试",
    "debug",
    "bug",
    "重构",
    "设计一个",
    "学习路径",
    "先修",
    "为什么",
    "原理是什么",
)


def _normalize_role_bucket(role: UserRole | str | None) -> str:
    """Fail-closed role normalization for cache/retrieval isolation."""
    if isinstance(role, UserRole):
        return role.value.lower()
    if isinstance(role, str) and role.strip():
        lowered = role.strip().lower()
        if lowered in {"student", "teacher", "manager", "admin"}:
            return lowered
    return "student"


def _require_strict_positive_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise AppException("40330", f"无效的参数 {field_name}", http_status=403)
    return value


async def _maybe_await(result: Any) -> Any:
    if inspect.isawaitable(result):
        return await result
    return result


class ScopeGuard:
    """Guardrail 1: fail-closed enrollment, cross-lesson reuse, and READY artifact binding."""

    def __init__(
        self,
        *,
        load_context_fn: Callable[[int, int], Awaitable[dict[str, Any]]] | None = None,
        resolve_context_fn: Callable[[str, int], Awaitable[dict[str, Any]]] | None = None,
        publication_loader: Callable[[int], Awaitable[dict[str, Any] | None]] | None = None,
    ) -> None:
        self._load_context_fn = load_context_fn
        self._resolve_context_fn = resolve_context_fn
        self._publication_loader = publication_loader

    async def _load_authorized_context(self, session_id: int, user_id: int) -> dict[str, Any]:
        if self._load_context_fn is not None:
            return await _maybe_await(self._load_context_fn(session_id, user_id))
        from app.domains.learning.study_context import _load_authorized_context

        return await _load_authorized_context(session_id, user_id)

    async def _resolve_study_context(self, context_id: str, user_id: int) -> dict[str, Any]:
        if self._resolve_context_fn is not None:
            return await _maybe_await(self._resolve_context_fn(context_id, user_id))
        from app.domains.learning.study_context import resolve_study_context

        return await resolve_study_context(context_id, user_id)

    async def _get_ready_publication(self, video_id: int) -> dict[str, Any] | None:
        if self._publication_loader is not None:
            return await _maybe_await(self._publication_loader(video_id))
        from app.domains.video_learning.publication import get_video_publication

        return await get_video_publication(video_id)

    async def authorize(
        self,
        *,
        user_id: int,
        role: UserRole | str | None = None,
        study_context_id: str | None = None,
        session_id: int | None = None,
        requested_series_id: int | None = None,
        requested_session_id: int | None = None,
        requested_video_id: int | None = None,
        tutor_mode: str = "standard",
    ) -> StudyScope:
        """Verify enrollment, reject cross-lesson/cross-course reuse with HTTP 403, bind READY artifact."""
        uid = _require_strict_positive_int(user_id, field_name="user_id")
        req_session_param = (
            _require_strict_positive_int(session_id, field_name="session_id")
            if session_id is not None
            else None
        )
        req_series = (
            _require_strict_positive_int(requested_series_id, field_name="requested_series_id")
            if requested_series_id is not None
            else None
        )
        req_session = (
            _require_strict_positive_int(requested_session_id, field_name="requested_session_id")
            if requested_session_id is not None
            else None
        )
        req_video = (
            _require_strict_positive_int(requested_video_id, field_name="requested_video_id")
            if requested_video_id is not None
            else None
        )

        if study_context_id:
            context = await self._resolve_study_context(study_context_id, uid)
        elif req_session_param is not None:
            context = await self._load_authorized_context(req_session_param, uid)
        else:
            raise AppException("40330", "缺少有效的学习课次或 study_context", http_status=403)

        ctx_owner = context.get("user_id")
        if ctx_owner is None or isinstance(ctx_owner, bool) or int(ctx_owner) != uid:
            raise AppException("40330", "无权复用其他用户的学习上下文", http_status=403)

        auth_series_id = int(context["series_id"])
        auth_session_id = int(context["session_id"])
        auth_series_code = str(context.get("series_code") or "")
        video_obj = context.get("video")
        auth_video_id = (
            int(video_obj["video_id"])
            if isinstance(video_obj, dict) and video_obj.get("video_id")
            else None
        )

        # Cross-course / cross-lesson / cross-video reuse defense (0% leak)
        if req_series is not None and req_series != auth_series_id:
            raise AppException("40330", "禁止跨课程复用 study_context", http_status=403)
        if req_session is not None and req_session != auth_session_id:
            raise AppException("40330", "禁止跨课次复用 study_context", http_status=403)
        if req_session_param is not None and study_context_id and req_session_param != auth_session_id:
            raise AppException("40330", "study_context 与当前课次不匹配", http_status=403)
        if req_video is not None and req_video != auth_video_id:
            raise AppException("40330", "禁止跨视频复用 study_context", http_status=403)

        artifact_sha256: str | None = None
        generation: str | None = None
        if auth_video_id is not None:
            pub = await self._get_ready_publication(auth_video_id)
            # Fail-closed: rag_status must be explicitly 'ready'
            if (
                isinstance(pub, dict)
                and str(pub.get("rag_status") or "").strip().lower() == "ready"
                and pub.get("video_id") == auth_video_id
                and pub.get("artifact_sha256")
                and pub.get("artifact_id")
            ):
                artifact_sha256 = str(pub["artifact_sha256"])
                generation = str(pub["artifact_id"])

        return StudyScope(
            role_bucket=_normalize_role_bucket(role),
            user_id=uid,
            series_id=auth_series_id,
            series_code=auth_series_code,
            session_id=auth_session_id,
            video_id=auth_video_id,
            artifact_sha256=artifact_sha256,
            generation=generation,
            tutor_mode=tutor_mode,
        )


@dataclass(frozen=True)
class RouteDecision:
    """Deterministic 0-LLM routing decision produced by ComplexityRouter."""

    tier: RouteTier
    intent: str
    skip_retrieval: bool
    cache_eligible: bool
    latency_ms: float
    reason: str


class ComplexityRouter:
    """Guardrail 2: 0-LLM deterministic complexity router (< 3ms)."""

    def __init__(self, *, long_query_chars: int = 80) -> None:
        self._long_query_chars = max(20, int(long_query_chars))

    def route(
        self,
        query: str,
        *,
        scope: StudyScope | None = None,
        has_history: bool = False,
    ) -> RouteDecision:
        t0 = time.perf_counter()
        cleaned = " ".join((query or "").strip().split())
        if not cleaned or _GREETING_RE.fullmatch(cleaned):
            elapsed = (time.perf_counter() - t0) * 1000.0
            return RouteDecision(
                tier=RouteTier.L0,
                intent="greeting",
                skip_retrieval=True,
                cache_eligible=False,
                latency_ms=round(elapsed, 4),
                reason="greeting_or_chitchat",
            )

        lowered = cleaned.lower()
        question_marks = cleaned.count("?") + cleaned.count("？")
        matched_kw = next((kw for kw in _COMPLEX_KEYWORDS if kw in lowered), None)
        if matched_kw is not None or question_marks >= 2 or len(cleaned) >= self._long_query_chars:
            elapsed = (time.perf_counter() - t0) * 1000.0
            reason = (
                f"complex_keyword:{matched_kw}"
                if matched_kw is not None
                else ("multi_question" if question_marks >= 2 else "long_query")
            )
            return RouteDecision(
                tier=RouteTier.L2,
                intent="complex_reasoning",
                skip_retrieval=False,
                cache_eligible=not has_history,
                latency_ms=round(elapsed, 4),
                reason=reason,
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        return RouteDecision(
            tier=RouteTier.L1,
            intent="single_hop_qa",
            skip_retrieval=False,
            cache_eligible=not has_history,
            latency_ms=round(elapsed, 4),
            reason="single_hop_default",
        )


class BudgetExceededError(TimeoutError):
    """Raised when a step or total turn exceeds its asyncio.timeout budget."""

    def __init__(self, step_name: str, budget_s: float, *, error_code: str = "50401") -> None:
        super().__init__(f"EduHarness budget exceeded at step '{step_name}' ({budget_s:.3f}s)")
        self.step_name = step_name
        self.budget_s = float(budget_s)
        self.error_code = error_code


class BudgetBreaker:
    """Guardrail 3: end-to-end and per-step asyncio.timeout protection."""

    def __init__(
        self,
        *,
        total_timeout_s: float = 25.0,
        step_timeouts: dict[str, float] | None = None,
    ) -> None:
        self.total_timeout_s = max(0.01, float(total_timeout_s))
        self.step_timeouts: dict[str, float] = {
            "scope_guard": 3.0,
            "cache_lookup": 0.5,
            "retrieve": 6.0,
            "generate": 18.0,
            **(step_timeouts or {}),
        }

    @asynccontextmanager
    async def total_budget(self, *, timeout_s: float | None = None) -> AsyncIterator[None]:
        budget = max(0.005, float(timeout_s if timeout_s is not None else self.total_timeout_s))
        deadline = time.monotonic() + budget
        token = _TOTAL_DEADLINE.set(deadline)
        try:
            async with asyncio.timeout(budget):
                yield
        except BudgetExceededError:
            # Preserve step-level BudgetExceededError without overwriting step_name
            raise
        except TimeoutError as exc:
            raise BudgetExceededError("total_budget", budget) from exc
        finally:
            _TOTAL_DEADLINE.reset(token)

    async def run_step(
        self,
        step_name: str,
        awaitable: Awaitable[_T],
        *,
        timeout_s: float | None = None,
    ) -> _T:
        configured = timeout_s if timeout_s is not None else self.step_timeouts.get(step_name, self.total_timeout_s)
        budget = max(0.005, float(configured))
        parent_deadline = _TOTAL_DEADLINE.get()
        if parent_deadline is not None:
            remaining = parent_deadline - time.monotonic()
            if remaining <= 0:
                if inspect.iscoroutine(awaitable):
                    awaitable.close()
                raise BudgetExceededError("total_budget", self.total_timeout_s)
            budget = min(budget, remaining)
        try:
            async with asyncio.timeout(budget):
                return await awaitable
        except BudgetExceededError:
            raise
        except TimeoutError as exc:
            raise BudgetExceededError(step_name, budget) from exc


@dataclass
class HarnessTurnContext:
    """Aggregated guardrail, routing, cache, and retrieval state for one tutoring turn."""

    scope: StudyScope
    route: RouteDecision
    cache_hit: Any | None = None
    retrieval: Any | None = None
    short_circuit_answer: str | None = None
    short_circuit_citations: list[dict[str, Any]] | None = None
    degraded_reason: str | None = None
    has_private_evidence: bool = False
    latency_ms: float = 0.0


def _chunks_contain_private_tenant(chunks: list[Any] | None) -> bool:
    for chunk in chunks or []:
        meta = getattr(chunk, "metadata", None)
        if isinstance(meta, dict):
            tenant = str(meta.get("tenant_id") or "").strip().lower()
            if tenant.startswith("user_"):
                return True
    return False


class EduHarness:
    """Lightweight async orchestration layer combining Guardrails 1-3, L0 cache, retrieval & audit."""

    def __init__(
        self,
        *,
        scope_guard: ScopeGuard | None = None,
        router: ComplexityRouter | None = None,
        budget_breaker: BudgetBreaker | None = None,
        semantic_cache: Any | None = None,
        retriever: Any | None = None,
        audit_writer: Any | None = None,
    ) -> None:
        self.scope_guard = scope_guard or ScopeGuard()
        self.router = router or ComplexityRouter()
        self.budget_breaker = budget_breaker or BudgetBreaker()
        self.semantic_cache = semantic_cache
        self.retriever = retriever
        self.audit_writer = audit_writer

    def _enqueue_audit(
        self,
        *,
        scope: StudyScope | None,
        user_id: int,
        role_bucket: str,
        query: str,
        route_tier: RouteTier,
        cache_layer: str | None = None,
        retrieved_count: int = 0,
        citation_count: int = 0,
        llm_tokens: int = 0,
        latency_ms: float = 0.0,
        degraded_reason: str | None = None,
        error_code: str | None = None,
    ) -> None:
        if self.audit_writer is None:
            return
        from app.ai_engine.schemas import AuditRecord

        safe_uid = user_id if (not isinstance(user_id, bool) and isinstance(user_id, int) and user_id > 0) else 0
        self.audit_writer.enqueue(
            AuditRecord(
                user_id=safe_uid,
                role_bucket=scope.role_bucket if scope else role_bucket,
                series_id=scope.series_id if scope else None,
                session_id=scope.session_id if scope else None,
                video_id=scope.video_id if scope else None,
                artifact_sha256=scope.artifact_sha256 if scope else None,
                tutor_mode=scope.tutor_mode if scope else "standard",
                query=query,
                route_tier=route_tier,
                cache_layer=cache_layer,
                retrieved_count=retrieved_count,
                citation_count=citation_count,
                llm_tokens=llm_tokens,
                latency_ms=max(0, int(round(latency_ms))),
                degraded_reason=degraded_reason,
                error_code=error_code,
            )
        )

    async def prepare_turn(
        self,
        query: str,
        *,
        user_id: int,
        role: UserRole | str | None = None,
        study_context_id: str | None = None,
        session_id: int | None = None,
        requested_series_id: int | None = None,
        requested_session_id: int | None = None,
        requested_video_id: int | None = None,
        tutor_mode: str = "standard",
        has_history: bool = False,
        top_k: int = 5,
    ) -> HarnessTurnContext:
        t0 = time.perf_counter()
        role_bucket = _normalize_role_bucket(role)

        async with self.budget_breaker.total_budget():
            # Guardrail 1: ScopeGuard (fail-closed HTTP 403 on unauthorized / cross-lesson reuse)
            try:
                scope = await self.budget_breaker.run_step(
                    "scope_guard",
                    self.scope_guard.authorize(
                        user_id=user_id,
                        role=role,
                        study_context_id=study_context_id,
                        session_id=session_id,
                        requested_series_id=requested_series_id,
                        requested_session_id=requested_session_id,
                        requested_video_id=requested_video_id,
                        tutor_mode=tutor_mode,
                    ),
                )
            except AppException as exc:
                self._enqueue_audit(
                    scope=None,
                    user_id=user_id,
                    role_bucket=role_bucket,
                    query=query,
                    route_tier=RouteTier.L0,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    error_code=exc.code,
                )
                raise

            # Guardrail 2: 0-LLM ComplexityRouter (< 3ms)
            decision = self.router.route(query, scope=scope, has_history=has_history)
            if decision.skip_retrieval:
                elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                self._enqueue_audit(
                    scope=scope,
                    user_id=scope.user_id,
                    role_bucket=scope.role_bucket,
                    query=query,
                    route_tier=RouteTier.L0,
                    cache_layer="L0_greeting",
                    latency_ms=elapsed,
                )
                return HarnessTurnContext(
                    scope=scope,
                    route=decision,
                    short_circuit_answer="你好！我是你的伴学助教，随时可以向我提问本节视频中的知识点。",
                    short_circuit_citations=[],
                    latency_ms=elapsed,
                )

            # L0 Semantic Cache lookup (Exact 0ms -> Int8 vector bucket)
            cache_res = None
            query_vector = None
            if decision.cache_eligible and self.semantic_cache is not None:
                cache_res = await self.budget_breaker.run_step(
                    "cache_lookup",
                    self.semantic_cache.lookup(scope=scope, query=query),
                )
                query_vector = getattr(cache_res, "query_vector", None)
                if cache_res.hit:
                    elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                    self._enqueue_audit(
                        scope=scope,
                        user_id=scope.user_id,
                        role_bucket=scope.role_bucket,
                        query=query,
                        route_tier=RouteTier.L0,
                        cache_layer=cache_res.layer,
                        citation_count=len(cache_res.citations),
                        llm_tokens=0,
                        latency_ms=elapsed,
                    )
                    return HarnessTurnContext(
                        scope=scope,
                        route=RouteDecision(
                            tier=RouteTier.L0,
                            intent=decision.intent,
                            skip_retrieval=True,
                            cache_eligible=True,
                            latency_ms=decision.latency_ms,
                            reason=f"cache_hit:{cache_res.layer}",
                        ),
                        cache_hit=cache_res,
                        short_circuit_answer=cache_res.answer,
                        short_circuit_citations=list(cache_res.citations),
                        latency_ms=elapsed,
                    )

            # Retrieval with 0-recall self-healing under Guardrail 3 timeout protection
            retrieval_res = None
            if self.retriever is not None:
                retrieval_res = await self.budget_breaker.run_step(
                    "retrieve",
                    self.retriever.retrieve(
                        query,
                        scope=scope,
                        top_k=top_k,
                        query_vector=query_vector,
                    ),
                )

            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            return HarnessTurnContext(
                scope=scope,
                route=decision,
                cache_hit=cache_res,
                retrieval=retrieval_res,
                degraded_reason=getattr(retrieval_res, "degraded_reason", None),
                has_private_evidence=_chunks_contain_private_tenant(
                    getattr(retrieval_res, "chunks", None)
                ),
                latency_ms=elapsed,
            )

    async def finalize_turn(
        self,
        turn_ctx: HarnessTurnContext,
        *,
        query: str,
        answer: str,
        citations: list[dict[str, Any]],
        llm_tokens: int = 0,
        total_latency_ms: float | None = None,
        degraded_reason: str | None = None,
        error_code: str | None = None,
    ) -> bool:
        """Persist clean cited answers into L0 cache (refusing degraded/private/0-citation) and enqueue audit."""
        merged_reasons = [r for r in (turn_ctx.degraded_reason, degraded_reason) if r]
        effective_degraded = ";".join(merged_reasons) if merged_reasons else None

        cached = False
        if (
            self.semantic_cache is not None
            and turn_ctx.route.cache_eligible
            and turn_ctx.cache_hit is not None
            and not turn_ctx.cache_hit.hit
            and error_code is None
            and not turn_ctx.has_private_evidence
        ):
            q_vec = getattr(turn_ctx.retrieval, "query_vector", None) or getattr(
                turn_ctx.cache_hit, "query_vector", None
            )
            cached = await self.semantic_cache.store(
                scope=turn_ctx.scope,
                query=query,
                answer=answer,
                citations=citations,
                query_vector=q_vec,
                degraded_reason=effective_degraded,
            )

        retrieved_count = len(turn_ctx.retrieval.chunks) if turn_ctx.retrieval is not None else 0
        self._enqueue_audit(
            scope=turn_ctx.scope,
            user_id=turn_ctx.scope.user_id,
            role_bucket=turn_ctx.scope.role_bucket,
            query=query,
            route_tier=turn_ctx.route.tier,
            cache_layer=turn_ctx.cache_hit.layer if (turn_ctx.cache_hit and turn_ctx.cache_hit.hit) else None,
            retrieved_count=retrieved_count,
            citation_count=len(citations),
            llm_tokens=llm_tokens,
            latency_ms=total_latency_ms if total_latency_ms is not None else turn_ctx.latency_ms,
            degraded_reason=effective_degraded,
            error_code=error_code,
        )
        return cached
