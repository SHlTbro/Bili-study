"""FSRS spaced-repetition scheduler and power-law retrievability decay coupling."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any

from fsrs import Card, Rating, Scheduler

DECAY_FLOOR = 0.20
SLOW_RESPONSE_MS = 90_000
FAST_HIGH_ORDER_MS = 25_000
HIGH_BLOOM_TIERS = frozenset({"apply", "analyze"})

_DEFAULT_SCHEDULER = Scheduler(enable_fuzzing=False)


@dataclass(frozen=True)
class FsrsReviewResult:
    """Outcome of a single FSRS scheduling step."""

    card_json: dict[str, Any]
    rating: Rating
    last_review_at: datetime
    due_at: datetime
    retrievability: float


def as_utc(dt: datetime | None) -> datetime:
    """Normalize naive or offset-aware datetimes to timezone-aware UTC."""
    if dt is None:
        return datetime.now(timezone.utc)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


_as_utc = as_utc


def _load_card(card_json: dict[str, Any] | str | None, *, now: datetime | None = None) -> Card:
    if card_json is None:
        return Card(due=_as_utc(now))
    if isinstance(card_json, str):
        return Card.from_json(card_json)
    return Card.from_dict(card_json)


def new_card_json(*, now: datetime | None = None) -> dict[str, Any]:
    """Create a deterministic cold-start serialized FSRS card."""
    return Card(due=_as_utc(now)).to_dict()


def map_rating(
    *,
    is_correct: bool,
    hint_level: int = 0,
    response_ms: int | None = None,
    bloom_level: str | None = None,
    revealed: bool = False,
) -> Rating:
    """Map learner attempt behavior onto canonical `fsrs.Rating` grades."""
    if not is_correct or revealed:
        return Rating.Again
    if int(hint_level) >= 1:
        return Rating.Hard
    if response_ms is not None and int(response_ms) > SLOW_RESPONSE_MS:
        return Rating.Hard
    tier = (bloom_level or "").strip().lower()
    if (
        response_ms is not None
        and int(response_ms) <= FAST_HIGH_ORDER_MS
        and tier in HIGH_BLOOM_TIERS
    ):
        return Rating.Easy
    return Rating.Good


def review(
    card_json: dict[str, Any] | str | None,
    rating: Rating,
    *,
    now: datetime | None = None,
    response_ms: int | None = None,
    scheduler: Scheduler | None = None,
) -> FsrsReviewResult:
    """Advance an FSRS card by one deterministic review event."""
    now_utc = _as_utc(now)
    sched = scheduler or _DEFAULT_SCHEDULER
    card = _load_card(card_json, now=now_utc)
    duration = int(response_ms) if response_ms is not None and response_ms >= 0 else None
    updated, _ = sched.review_card(card, rating, review_datetime=now_utc, review_duration=duration)
    retr = float(sched.get_card_retrievability(updated, current_datetime=now_utc))
    return FsrsReviewResult(
        card_json=updated.to_dict(),
        rating=rating,
        last_review_at=_as_utc(updated.last_review),
        due_at=_as_utc(updated.due),
        retrievability=retr,
    )


def effective_mastery(
    p_mastery: float,
    card_json: dict[str, Any] | str | None,
    *,
    now: datetime | None = None,
    scheduler: Scheduler | None = None,
) -> tuple[float, float]:
    """Compute `(P_eff, retrievability)` with cold-start R=1.0 and post-review decay.

    For unreviewed cards (`last_review is None`), returns `(p_mastery, 1.0)` so
    cold-start priors (0.25 or 0.38 after >=80% watch) are not crushed to 0.20.
    After at least one review, applies ``P_eff = 0.20 + max(0, P(L) - 0.20) * R``.
    """
    p_val = float(min(1.0, max(0.0, p_mastery)))
    if card_json is None:
        return p_val, 1.0
    card = _load_card(card_json, now=now)
    if card.last_review is None:
        return p_val, 1.0
    sched = scheduler or _DEFAULT_SCHEDULER
    now_utc = _as_utc(now)
    retr = float(min(1.0, max(0.0, sched.get_card_retrievability(card, current_datetime=now_utc))))
    p_eff = DECAY_FLOOR + max(0.0, p_val - DECAY_FLOOR) * retr
    return p_eff, retr


def is_card_due(
    card_json: dict[str, Any] | str | None,
    *,
    now: datetime | None = None,
) -> bool:
    """Return True when a reviewed FSRS card has reached or passed its scheduled due time."""
    if card_json is None:
        return False
    card = _load_card(card_json, now=now)
    if card.last_review is None or card.due is None:
        return False
    return _as_utc(card.due) <= _as_utc(now)


def dump_card_json(card_json: dict[str, Any]) -> str:
    """Compact deterministic JSON encoding for MySQL persistence."""
    return json.dumps(card_json, ensure_ascii=False, separators=(",", ":"))
