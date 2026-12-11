"""Strongly-typed Bloom 4-tier exercise schemas and misconception taxonomy (T08)."""
from __future__ import annotations

from enum import Enum
import re
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

MAX_CORRECT_TO_SHORTEST_RATIO = 2.8
_RATIO_SCALE = 10
_MAX_RATIO_SCALED = round(MAX_CORRECT_TO_SHORTEST_RATIO * _RATIO_SCALE)
MAX_BATCH_QUESTIONS = 20
_INVISIBLE_OR_SPACE_RE = re.compile(r"[\s\u200b-\u200f\u202a-\u202e\u2060\ufeff]+")


def _visible_compact_text(text: str) -> str:
    """Strip all whitespace and zero-width/invisible formatting characters."""
    return _INVISIBLE_OR_SPACE_RE.sub("", text)


class BloomLevel(str, Enum):
    """Four Bloom cognitive taxonomy tiers targeted by video exercises."""

    REMEMBER = "remember"
    UNDERSTAND = "understand"
    APPLY = "apply"
    ANALYZE = "analyze"


class MisconceptionType(str, Enum):
    """Five canonical learner misconception categories for distractor attribution."""

    CONCEPT_CONFUSION = "concept_confusion"
    CONDITION_OMISSION = "condition_omission"
    CAUSAL_REVERSAL = "causal_reversal"
    OVERGENERALIZATION = "overgeneralization"
    PROCEDURAL_SLIP = "procedural_slip"


class BloomOption(BaseModel):
    """Single A/B/C/D option with mandatory misconception metadata for distractors only."""

    model_config = ConfigDict(extra="forbid")

    label: str = Field(pattern=r"^[ABCD]$")
    content: str = Field(min_length=1, max_length=250)
    misconception_type: MisconceptionType | None = None
    misconception_label: str | None = Field(default=None, max_length=120)
    remediation_hint: str | None = Field(default=None, max_length=300)

    @model_validator(mode="after")
    def _validate_nonblank_fields(self) -> "BloomOption":
        if not _visible_compact_text(self.content):
            raise ValueError("Option content must not be blank")
        if self.misconception_label is not None and not _visible_compact_text(
            self.misconception_label
        ):
            raise ValueError("misconception_label must not be blank when provided")
        if self.remediation_hint is not None and not _visible_compact_text(
            self.remediation_hint
        ):
            raise ValueError("remediation_hint must not be blank when provided")
        return self


class DraftBloomQuestion(BaseModel):
    """LLM-generated draft question; server-owned timestamps and quotes are forbidden."""

    model_config = ConfigDict(extra="forbid")

    bloom_level: BloomLevel
    stem: str = Field(min_length=8, max_length=800)
    options: list[BloomOption] = Field(min_length=4, max_length=4)
    answer: str = Field(pattern=r"^[ABCD]$")
    analysis: str = Field(min_length=8, max_length=1000)
    source_window_id: Annotated[int, Field(ge=0, strict=True)]

    @model_validator(mode="after")
    def _validate_question_invariants(self) -> "DraftBloomQuestion":
        if not _visible_compact_text(self.stem):
            raise ValueError("Question stem must not be blank")
        if not _visible_compact_text(self.analysis):
            raise ValueError("Question analysis must not be blank")

        labels = {opt.label for opt in self.options}
        contents = {_visible_compact_text(opt.content) for opt in self.options}
        if labels != {"A", "B", "C", "D"} or len(contents) != 4:
            raise ValueError("Four distinct A/B/C/D options are required")

        for opt in self.options:
            has_any_misconception = any(
                val is not None
                for val in (
                    opt.misconception_type,
                    opt.misconception_label,
                    opt.remediation_hint,
                )
            )
            has_all_misconception = all(
                val is not None
                for val in (
                    opt.misconception_type,
                    opt.misconception_label,
                    opt.remediation_hint,
                )
            )
            if opt.label == self.answer:
                if has_any_misconception:
                    raise ValueError(
                        f"Correct option '{opt.label}' must not carry misconception fields"
                    )
            else:
                if not has_all_misconception:
                    raise ValueError(
                        f"Distractor option '{opt.label}' must provide "
                        "misconception_type, misconception_label, and remediation_hint"
                    )

        option_lengths = {
            opt.label: len(_visible_compact_text(opt.content)) for opt in self.options
        }
        shortest_len = min(option_lengths.values())
        correct_len = option_lengths[self.answer]
        # Exact scaled integer comparison equivalent to correct_len > shortest_len * MAX_CORRECT_TO_SHORTEST_RATIO
        if correct_len * _RATIO_SCALE > shortest_len * _MAX_RATIO_SCALED:
            raise ValueError(
                f"Anti-surface-cue length guard rejected question: correct option length "
                f"({correct_len}) exceeds {MAX_CORRECT_TO_SHORTEST_RATIO}x shortest option "
                f"length ({shortest_len})"
            )
        return self


class SourceWindow(BaseModel):
    """Server-indexed contiguous slice of a VideoArtifact transcript."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: Annotated[int, Field(ge=0, strict=True)]
    node_id: str = Field(min_length=1, max_length=128)
    chapter_title: str = Field(min_length=1, max_length=256)
    evidence_segment_ids: list[int] = Field(min_length=1, max_length=30)
    start_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    end_seconds: float = Field(gt=0.0, allow_inf_nan=False)
    text: str = Field(min_length=8, max_length=800)

    @property
    def start_ms(self) -> int:
        return round(self.start_seconds * 1000)

    @property
    def end_ms(self) -> int:
        return round(self.end_seconds * 1000)


class GroundedBloomQuestion(DraftBloomQuestion):
    """Server-grounded Bloom question with deterministic timestamps and verbatim transcript quote."""

    model_config = ConfigDict(extra="forbid")

    node_id: str = Field(min_length=1, max_length=128)
    evidence_segment_ids: list[int] = Field(min_length=1, max_length=30)
    start_seconds: float = Field(ge=0.0, allow_inf_nan=False)
    end_seconds: float = Field(gt=0.0, allow_inf_nan=False)
    evidence_quote: str = Field(min_length=8, max_length=800)

    @property
    def start_ms(self) -> int:
        return round(self.start_seconds * 1000)

    @property
    def end_ms(self) -> int:
        return round(self.end_seconds * 1000)


class DraftBloomBatch(BaseModel):
    """Structured batch returned by the PydanticAI generator agent."""

    model_config = ConfigDict(extra="forbid")

    questions: list[DraftBloomQuestion] = Field(min_length=1, max_length=MAX_BATCH_QUESTIONS)

    @model_validator(mode="after")
    def _validate_unique_stems(self) -> "DraftBloomBatch":
        stems = [q.stem.strip() for q in self.questions]
        if len(set(stems)) != len(stems):
            raise ValueError("All generated question stems must be distinct")
        return self


class VerificationOutcome(BaseModel):
    """Result from a downstream verification stage (T09 Blind Solver / Critic seam)."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    stage: str = Field(min_length=1, max_length=64)
    reason: str | None = Field(default=None, max_length=500)
    scores: dict[str, float] = Field(default_factory=dict)


class BloomGenerationResult(BaseModel):
    """End-to-end output of generate_bloom_drafts with audit & slot provenance."""

    model_config = ConfigDict(extra="forbid")

    questions: list[GroundedBloomQuestion]
    rejected: list[dict[str, Any]] = Field(default_factory=list)
    slots: list[dict[str, Any]] = Field(default_factory=list)
    window_count: Annotated[int, Field(ge=0, strict=True)]
    model_name: str = Field(min_length=1, max_length=128)
