"""Four-parameter BKT mastery tracker with Socratic hint-inflation correction.

Tries `pyBKT` lazily for offline EM fitting when installed and compatible; falls
back seamlessly to an exact pure-NumPy Baum-Welch EM implementation when `pyBKT`
is unavailable or incompatible with the runtime scikit-learn/numpy stack.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np

DEFAULT_P_INIT = 0.25
WATCHED_P_INIT = 0.38
WATCHED_RATIO_THRESHOLD = 0.80

DEFAULT_P_TRANSIT_QUIZ = 0.12
DEFAULT_P_TRANSIT_REMED = 0.18

DEFAULT_P_GUESS = 0.25
ANALYZE_P_GUESS = 0.20

DEFAULT_P_SLIP = 0.10
HIGH_BLOOM_P_SLIP = 0.15

HINT_GUESS_STEP = 0.22
MAX_EFFECTIVE_GUESS = 0.80

MIN_FIT_SAMPLES = 50
CLAMP_GUESS_RANGE = (0.05, 0.35)
CLAMP_SLIP_RANGE = (0.02, 0.25)
CLAMP_PROB_RANGE = (0.01, 0.99)
_STATE_EPS = 1e-6


@dataclass(frozen=True)
class BktParams:
    """Identifiable four-parameter Bayesian Knowledge Tracing configuration."""

    p_init: float = DEFAULT_P_INIT
    p_transit: float = DEFAULT_P_TRANSIT_QUIZ
    p_guess: float = DEFAULT_P_GUESS
    p_slip: float = DEFAULT_P_SLIP


@dataclass(frozen=True)
class BktUpdateResult:
    """Outcome of a single online BKT update step."""

    p_before: float
    p_posterior: float
    p_after: float
    effective_guess: float
    p_transit_used: float


@dataclass(frozen=True)
class BktFitResult:
    """Outcome of offline four-parameter EM fitting."""

    params: BktParams
    fitted: bool
    sample_count: int
    backend: Literal["pybkt", "numpy_em", "none"]


def _clamp(value: float, low: float, high: float) -> float:
    return float(min(high, max(low, value)))


def cold_start_params(
    *,
    watch_ratio: float = 0.0,
    bloom_level: str | None = None,
) -> BktParams:
    """Build cold-start BKT priors from micro-lesson watch ratio and Bloom tier."""
    tier = (bloom_level or "").strip().lower()
    p_init = WATCHED_P_INIT if float(watch_ratio) >= WATCHED_RATIO_THRESHOLD else DEFAULT_P_INIT
    p_guess = ANALYZE_P_GUESS if tier == "analyze" else DEFAULT_P_GUESS
    p_slip = HIGH_BLOOM_P_SLIP if tier in ("apply", "analyze") else DEFAULT_P_SLIP
    return BktParams(
        p_init=p_init,
        p_transit=DEFAULT_P_TRANSIT_QUIZ,
        p_guess=p_guess,
        p_slip=p_slip,
    )


def update(
    p_mastery: float,
    *,
    is_correct: bool | None,
    params: BktParams | None = None,
    hint_level: int = 0,
    revealed: bool = False,
    event_type: str = "quiz_attempt",
    watch_ratio: float | None = None,
) -> BktUpdateResult:
    """Apply exact Bayesian online update with Socratic hint-inflation discounting.

    When a learner answers correctly with ``hint_level >= 1`` (and answer was not
    revealed), effective guess is raised to ``min(0.80, P(G) + 0.22 * hint_level)``.
    When ``revealed=True``, the observation is treated as incorrect so revealing
    the answer never inflates mastery.
    """
    raw_p = float(p_mastery)
    if not math.isfinite(raw_p):
        raise ValueError("p_mastery must be a finite number")
    cfg = params or cold_start_params()
    p_before = _clamp(raw_p, _STATE_EPS, 1.0 - _STATE_EPS)
    p_transit = DEFAULT_P_TRANSIT_REMED if event_type == "remed_watch" else _clamp(
        float(cfg.p_transit), _STATE_EPS, 1.0 - _STATE_EPS
    )
    p_guess = _clamp(float(cfg.p_guess), _STATE_EPS, 1.0 - _STATE_EPS)
    p_slip = _clamp(float(cfg.p_slip), _STATE_EPS, 1.0 - _STATE_EPS)

    if is_correct is None:
        p_obs = p_before
        effective_guess = p_guess
        p_after = p_obs + (1.0 - p_obs) * p_transit
        return BktUpdateResult(
            p_before=p_before,
            p_posterior=p_obs,
            p_after=_clamp(p_after, _STATE_EPS, 1.0 - _STATE_EPS),
            effective_guess=effective_guess,
            p_transit_used=p_transit,
        )

    eff_correct = bool(is_correct) and not bool(revealed)
    level = max(0, int(hint_level))
    if eff_correct and level >= 1:
        effective_guess = min(MAX_EFFECTIVE_GUESS, p_guess + HINT_GUESS_STEP * level)
    else:
        effective_guess = p_guess

    if eff_correct:
        num = p_before * (1.0 - p_slip)
        den = num + (1.0 - p_before) * effective_guess
    else:
        num = p_before * p_slip
        den = num + (1.0 - p_before) * (1.0 - effective_guess)

    p_obs = num / den if den > 0.0 else p_before
    p_after = p_obs + (1.0 - p_obs) * p_transit
    return BktUpdateResult(
        p_before=p_before,
        p_posterior=_clamp(p_obs, _STATE_EPS, 1.0 - _STATE_EPS),
        p_after=_clamp(p_after, _STATE_EPS, 1.0 - _STATE_EPS),
        effective_guess=float(effective_guess),
        p_transit_used=p_transit,
    )


def _clamp_fitted_params(p_init: float, p_transit: float, p_guess: float, p_slip: float) -> BktParams:
    return BktParams(
        p_init=round(_clamp(p_init, *CLAMP_PROB_RANGE), 6),
        p_transit=round(_clamp(p_transit, *CLAMP_PROB_RANGE), 6),
        p_guess=round(_clamp(p_guess, *CLAMP_GUESS_RANGE), 6),
        p_slip=round(_clamp(p_slip, *CLAMP_SLIP_RANGE), 6),
    )


def _try_fit_pybkt(sequences: Sequence[Sequence[int]]) -> BktParams | None:
    """Attempt offline EM fit with pyBKT if runtime dependencies are compatible."""
    try:
        import pandas as pd  # type: ignore[import-untyped]
        from pyBKT.models import Model  # type: ignore[import-untyped]
    except Exception:  # noqa: BLE001
        return None

    try:
        rows = [
            {"user_id": idx, "skill_name": "kp", "correct": int(bool(obs))}
            for idx, seq in enumerate(sequences)
            for obs in seq
        ]
        df = pd.DataFrame(rows)
        model = Model(seed=42, num_fits=2)
        model.fit(data=df)
        params_df = model.params()
        lookup = params_df.loc["kp"].reset_index()

        def _val(name: str, fallback: float) -> float:
            sub = lookup[lookup["param"] == name]
            if sub.empty:
                return fallback
            return float(sub["value"].iloc[0])

        return _clamp_fitted_params(
            _val("prior", DEFAULT_P_INIT),
            _val("learns", DEFAULT_P_TRANSIT_QUIZ),
            _val("guesses", DEFAULT_P_GUESS),
            _val("slips", DEFAULT_P_SLIP),
        )
    except Exception:  # noqa: BLE001
        return None


def _normalize_binary_obs(value: object) -> int:
    if isinstance(value, bool):
        return 1 if value else 0
    if isinstance(value, (int, np.integer)) and int(value) in (0, 1):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if math.isfinite(fval) and fval in (0.0, 1.0):
            return int(fval)
    raise ValueError(f"Invalid binary BKT observation: {value!r}")


def _fit_numpy_em(
    sequences: Sequence[Sequence[int]],
    initial: BktParams,
    *,
    max_iter: int = 40,
    tol: float = 1e-5,
) -> BktParams:
    """Exact scaled Baum-Welch EM for standard 2-state absorbing BKT."""
    p_l0 = _clamp(initial.p_init, *CLAMP_PROB_RANGE)
    p_t = _clamp(initial.p_transit, *CLAMP_PROB_RANGE)
    p_g = _clamp(initial.p_guess, *CLAMP_GUESS_RANGE)
    p_s = _clamp(initial.p_slip, *CLAMP_SLIP_RANGE)

    clean_seqs = [
        np.asarray([_normalize_binary_obs(v) for v in s], dtype=np.int8)
        for s in sequences
        if len(s) > 0
    ]
    if not clean_seqs:
        return initial

    prev_ll = -np.inf
    for _ in range(max_iter):
        trans = np.array([[1.0 - p_t, p_t], [0.0, 1.0]], dtype=np.float64)
        emit = np.array([[1.0 - p_g, p_g], [p_s, 1.0 - p_s]], dtype=np.float64)
        pi = np.array([1.0 - p_l0, p_l0], dtype=np.float64)

        init_num = 0.0
        t_num = 0.0
        t_den = 0.0
        g_num = 0.0
        g_den = 0.0
        s_num = 0.0
        s_den = 0.0
        total_ll = 0.0

        for obs in clean_seqs:
            length = obs.shape[0]
            alpha = np.zeros((length, 2), dtype=np.float64)
            scales = np.zeros(length, dtype=np.float64)

            alpha[0] = pi * emit[:, obs[0]]
            scales[0] = max(float(alpha[0].sum()), 1e-300)
            alpha[0] /= scales[0]
            total_ll += float(np.log(scales[0]))

            for t in range(1, length):
                alpha[t] = (alpha[t - 1] @ trans) * emit[:, obs[t]]
                scales[t] = max(float(alpha[t].sum()), 1e-300)
                alpha[t] /= scales[t]
                total_ll += float(np.log(scales[t]))

            beta = np.ones((length, 2), dtype=np.float64)
            for t in range(length - 2, -1, -1):
                beta[t] = trans @ (emit[:, obs[t + 1]] * beta[t + 1])
                beta[t] /= scales[t + 1]

            gamma = alpha * beta
            gamma_sum = np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
            gamma /= gamma_sum

            init_num += float(gamma[0, 1])
            g_den += float(gamma[:, 0].sum())
            g_num += float(gamma[obs == 1, 0].sum())
            s_den += float(gamma[:, 1].sum())
            s_num += float(gamma[obs == 0, 1].sum())

            for t in range(length - 1):
                xi_unnorm = (alpha[t][:, None] * trans) * (emit[:, obs[t + 1]] * beta[t + 1])[None, :]
                xi_sum = float(xi_unnorm.sum())
                if xi_sum > 0.0:
                    xi = xi_unnorm / xi_sum
                    t_num += float(xi[0, 1])
                    t_den += float(gamma[t, 0])

        p_l0 = _clamp(init_num / len(clean_seqs), *CLAMP_PROB_RANGE)
        p_t = _clamp(t_num / t_den if t_den > 1e-12 else p_t, *CLAMP_PROB_RANGE)
        p_g = _clamp(g_num / g_den if g_den > 1e-12 else p_g, *CLAMP_GUESS_RANGE)
        p_s = _clamp(s_num / s_den if s_den > 1e-12 else p_s, *CLAMP_SLIP_RANGE)

        if abs(total_ll - prev_ll) < tol:
            break
        prev_ll = total_ll

    return _clamp_fitted_params(p_l0, p_t, p_g, p_s)


def fit_params(
    sequences: Sequence[Sequence[int]],
    *,
    default_params: BktParams | None = None,
    min_samples: int = MIN_FIT_SAMPLES,
) -> BktFitResult:
    """Fit four-parameter BKT offline when sample count >= ``min_samples`` (50)."""
    fallback = default_params or cold_start_params()
    non_empty = [seq for seq in sequences if len(seq) > 0]
    sample_count = sum(len(seq) for seq in non_empty)
    if sample_count < min_samples:
        return BktFitResult(params=fallback, fitted=False, sample_count=sample_count, backend="none")

    pybkt_params = _try_fit_pybkt(non_empty)
    if pybkt_params is not None:
        return BktFitResult(params=pybkt_params, fitted=True, sample_count=sample_count, backend="pybkt")

    fitted = _fit_numpy_em(non_empty, fallback)
    return BktFitResult(params=fitted, fitted=True, sample_count=sample_count, backend="numpy_em")
