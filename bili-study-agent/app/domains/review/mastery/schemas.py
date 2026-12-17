"""Pydantic contracts for T13 mastery tracking, FSRS review scheduling, and MP-MRP remediation."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EventType = Literal["quiz_attempt", "variant_attempt", "remed_watch"]
MasteryStatus = Literal["mastered", "learning", "weak", "unstarted"]
RemediationSource = Literal["neo4j", "mysql_fallback", "empty"]

MASTERY_THRESHOLD = 0.75
REMEDIATION_BUDGET_SEC = 600.0
MERGE_GAP_MS = 15_000


class MasteryEventRequest(BaseModel):
    """Record a quiz attempt, variant attempt, or remedial video watch event."""

    model_config = ConfigDict(extra="forbid")

    series_id: int = Field(..., gt=0, description="Course series ID")
    kp_code: str = Field(..., min_length=1, max_length=64, description="KnowledgePoint code")
    event_type: EventType = Field("quiz_attempt", description="Evidence source")
    is_correct: bool | None = Field(None, description="Correctness (required for quiz/variant)")
    hint_level: int = Field(0, ge=0, le=5, description="Socratic hint level used (0=independent)")
    response_ms: int | None = Field(None, ge=0, description="Response time in milliseconds")
    bloom_level: str | None = Field(None, max_length=16, description="Bloom taxonomy tier")
    watch_ratio: float | None = Field(None, ge=0.0, le=1.0, description="Micro-lesson watch ratio")
    revealed: bool = Field(False, description="Whether the answer was revealed before answering")

    @model_validator(mode="after")
    def _check_event_fields(self) -> "MasteryEventRequest":
        self.kp_code = self.kp_code.strip()
        if not self.kp_code:
            raise ValueError("kp_code must not be blank")
        if self.event_type in ("quiz_attempt", "variant_attempt") and self.is_correct is None:
            raise ValueError(f"is_correct is required when event_type={self.event_type}")
        return self


class MasteryEventResponse(BaseModel):
    """Updated BKT + FSRS state returned after recording a mastery event."""

    model_config = ConfigDict(extra="forbid")

    series_id: int
    kp_code: str
    p_before: float
    p_after: float
    p_effective: float
    retrievability: float
    effective_guess: float
    fsrs_rating: int | None = None
    due_at: datetime | None = None
    attempt_count: int
    status: MasteryStatus


class MasteryHeatmapItem(BaseModel):
    """Single KnowledgePoint row for T14 knowledge-graph mastery heatmap rendering."""

    model_config = ConfigDict(extra="forbid")

    kp_code: str
    name: str
    topo_level: int
    primary_video_id: int
    primary_start_ms: int
    primary_end_ms: int
    p_mastery: float
    p_effective: float
    retrievability: float
    status: MasteryStatus
    due_at: datetime | None = None
    is_due: bool = False
    last_review_at: datetime | None = None
    attempt_count: int = 0
    watch_ratio: float = 0.0


class MasterySeriesResponse(BaseModel):
    """Course-wide mastery heatmap and due-review queue for the current learner."""

    model_config = ConfigDict(extra="forbid")

    series_id: int
    mastery_threshold: float = MASTERY_THRESHOLD
    items: list[MasteryHeatmapItem]
    due_reviews: list[MasteryHeatmapItem]
    stats: dict[str, int | float]


class RemediationRequest(BaseModel):
    """Request shortest micro-lesson remediation path by kp_code or (video_id, timestamp_ms)."""

    model_config = ConfigDict(extra="forbid")

    series_id: int = Field(..., gt=0, description="Course series ID")
    kp_code: str | None = Field(None, min_length=1, max_length=64, description="Target KnowledgePoint code")
    video_id: int | None = Field(None, gt=0, description="Optional video ID fallback when kp_code is omitted")
    timestamp_ms: int | None = Field(None, ge=0, description="Optional video timestamp (ms) paired with video_id")
    max_hops: int = Field(4, ge=1, le=4, description="Max upstream prerequisite hops")

    @model_validator(mode="after")
    def _check_locator(self) -> "RemediationRequest":
        if self.kp_code is not None:
            stripped = self.kp_code.strip()
            self.kp_code = stripped or None
        if self.kp_code is None and self.video_id is None:
            raise ValueError("Either kp_code or video_id must be provided")
        return self


class RemediationClip(BaseModel):
    """Single (possibly merged) micro-lesson remediation clip."""

    model_config = ConfigDict(extra="forbid")

    video_id: int
    start_ms: int
    end_ms: int
    duration_sec: float
    kp_codes: list[str]
    names: list[str]
    topo_level: int
    lesson_order: int
    p_effective_min: float
    merged_count: int = 1
    truncated_to_budget: bool = False


class RemediationPathResult(BaseModel):
    """Output of the deterministic MP-MRP remediation path planner."""

    model_config = ConfigDict(extra="forbid")

    series_id: int
    target_kp_code: str
    source: RemediationSource
    degraded_reason: str | None = None
    mastery_threshold: float = MASTERY_THRESHOLD
    budget_sec: float = REMEDIATION_BUDGET_SEC
    budget_applied: bool = False
    total_duration_sec: float
    clips: list[RemediationClip]
    selected_kps: list[str]
    skipped_mastered_kps: list[str]
    dropped_budget_kps: list[str] = Field(default_factory=list)
    compute_ms: float
