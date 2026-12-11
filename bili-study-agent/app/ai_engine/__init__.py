"""Lightweight async EduHarness, L0 Int8 semantic cache, retriever, and audit writer (T06)."""
from __future__ import annotations

from app.ai_engine.audit_writer import AUDIT_TABLE_DDL, AsyncAuditWriter, ensure_audit_schema
from app.ai_engine.harness import (
    BudgetBreaker,
    BudgetExceededError,
    ComplexityRouter,
    EduHarness,
    HarnessTurnContext,
    RouteDecision,
    ScopeGuard,
)
from app.ai_engine.retrievers import MultiSourceRetriever, RetrievalResult
from app.ai_engine.schemas import AuditRecord, EvidenceChunk, RouteTier, StudyScope
from app.ai_engine.semantic_cache import (
    CacheLookupResult,
    SemanticCache,
    cosine_int8,
    normalize_query,
    quantize_int8,
    query_sha16,
)

__all__ = [
    "AUDIT_TABLE_DDL",
    "AsyncAuditWriter",
    "AuditRecord",
    "BudgetBreaker",
    "BudgetExceededError",
    "CacheLookupResult",
    "ComplexityRouter",
    "EduHarness",
    "EvidenceChunk",
    "HarnessTurnContext",
    "MultiSourceRetriever",
    "RetrievalResult",
    "RouteDecision",
    "RouteTier",
    "ScopeGuard",
    "SemanticCache",
    "StudyScope",
    "cosine_int8",
    "ensure_audit_schema",
    "normalize_query",
    "quantize_int8",
    "query_sha16",
]
