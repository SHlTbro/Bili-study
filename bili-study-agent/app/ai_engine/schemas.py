"""Core domain schemas for EduHarness (T06)."""
from __future__ import annotations

import hashlib
import re
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

from app.chat.retrieval_filter import StudyRetrievalScope

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_TOKEN_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
_SAFE_SERIES_CODE_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


class RouteTier(str, Enum):
    """Execution tier selected by EduHarness."""

    L0 = "L0"
    L1 = "L1"
    L2 = "L2"


class StudyScope(BaseModel):
    """Server-verified authorization & cache-isolation boundary for one study turn."""

    model_config = ConfigDict(frozen=True)

    role_bucket: str = Field(min_length=1, max_length=32)
    user_id: StrictInt = Field(gt=0)
    series_id: StrictInt = Field(gt=0)
    series_code: str = Field(default="", max_length=128)
    session_id: StrictInt | None = Field(default=None, gt=0)
    video_id: StrictInt | None = Field(default=None, gt=0)
    artifact_sha256: str | None = None
    generation: str | None = None
    tutor_mode: str = Field(default="standard", min_length=1, max_length=32)

    @field_validator("role_bucket", "tutor_mode")
    @classmethod
    def _normalize_lower_token(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _SAFE_TOKEN_RE.fullmatch(cleaned):
            raise ValueError("token must match ^[a-z0-9_-]{1,32}$")
        return cleaned

    @field_validator("artifact_sha256", "generation")
    @classmethod
    def _validate_sha64(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip().lower()
        if not _HEX64_RE.fullmatch(cleaned):
            raise ValueError("digest must be a 64-char lowercase hex string")
        return cleaned

    @model_validator(mode="after")
    def _validate_video_publication_pairing(self) -> "StudyScope":
        if (self.artifact_sha256 is not None or self.generation is not None) and self.video_id is None:
            raise ValueError("publication digest requires video_id")
        return self

    @property
    def scope_digest(self) -> str:
        """Deterministic 16-hex isolation digest bound to role|series|video|artifact|mode.

        For video-less lessons, binds session_id in the video slot so distinct text-only
        sessions within the same series never share a cache bucket.
        """
        video_slot = str(self.video_id) if self.video_id is not None else f"s{self.session_id or 0}"
        artifact_slot = self.artifact_sha256 or "none"
        raw = f"{self.role_bucket}|{self.series_id}|{video_slot}|{artifact_slot}|{self.tutor_mode}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]

    def to_retrieval_scope(self) -> StudyRetrievalScope:
        """Convert to the Milvus W5-v1 StudyRetrievalScope contract."""
        raw_code = (self.series_code or "").strip()
        effective_code = raw_code if _SAFE_SERIES_CODE_RE.fullmatch(raw_code) else str(self.series_id)
        has_video = self.session_id is not None and self.video_id is not None
        has_pub = has_video and self.generation is not None and self.artifact_sha256 is not None
        return StudyRetrievalScope(
            series_id=self.series_id,
            series_code=effective_code,
            session_id=self.session_id if has_video else None,
            video_id=self.video_id if has_video else None,
            generation=self.generation if has_pub else None,
            artifact_sha256=self.artifact_sha256 if has_pub else None,
        )


class EvidenceChunk(BaseModel):
    """Single grounded evidence chunk returned by MultiSourceRetriever."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    content: str = Field(min_length=1)
    source: str = Field(min_length=1)
    score: float = 0.0
    video_id: int | None = None
    series_id: int | None = None
    session_id: int | None = None
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    source_window_id: int | None = Field(default=None, ge=0)
    artifact_sha256: str | None = None
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerifiedCitation(BaseModel):
    """Server-authoritative [E1..E6] citation expanded deterministically from EvidenceChunk."""

    model_config = ConfigDict(frozen=True)

    evidence_id: str = Field(min_length=2, max_length=8)
    video_id: int | None = None
    start_seconds: float | None = Field(default=None, ge=0.0)
    end_seconds: float | None = Field(default=None, ge=0.0)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    source_window_id: int | None = Field(default=None, ge=0)
    quote: str = Field(default="")
    title: str | None = None
    source: str = Field(default="milvus_hybrid")
    chunk_id: str | None = None


class AuditRecord(BaseModel):
    """Structured audit log entry persisted asynchronously to ai_engine_audit_log."""

    model_config = ConfigDict(frozen=True)

    audit_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    user_id: StrictInt = Field(ge=0)
    role_bucket: str = Field(min_length=1)
    series_id: int | None = None
    session_id: int | None = None
    video_id: int | None = None
    artifact_sha256: str | None = None
    tutor_mode: str = "standard"
    query: str
    route_tier: RouteTier
    cache_layer: str | None = None
    retrieved_count: int = Field(default=0, ge=0)
    citation_count: int = Field(default=0, ge=0)
    llm_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    degraded_reason: str | None = None
    error_code: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
