"""Unit tests for T13 BKT mastery tracking, FSRS decay, and MP-MRP remediation engine."""
from __future__ import annotations

import pytest


def test_bkt_cold_start_priors_and_hint_discount():
    from app.domains.review.mastery.bkt_tracker import (
        BktParams,
        cold_start_params,
        update,
    )

    base = cold_start_params(watch_ratio=0.0, bloom_level="remember")
    assert base == BktParams(p_init=0.25, p_transit=0.12, p_guess=0.25, p_slip=0.10)

    watched = cold_start_params(watch_ratio=0.80, bloom_level="remember")
    assert watched.p_init == pytest.approx(0.38)

    analyze = cold_start_params(watch_ratio=0.0, bloom_level="analyze")
    assert analyze.p_guess == pytest.approx(0.20)
    assert analyze.p_slip == pytest.approx(0.15)

    # Independent correct vs hint_level=2 correct (worked exact values):
    # p_l=0.25, p_g=0.25, p_s=0.10, p_t=0.12
    # independent: p_l_obs = 0.225 / (0.225 + 0.1875) = 0.5454545..., next = 0.6000
    # hint_level=2: p_g' = min(0.80, 0.25 + 0.44) = 0.69, p_l_obs = 0.225 / (0.225 + 0.5175) = 0.3030303..., next = 0.3866667
    res_indep = update(0.25, is_correct=True, params=base, hint_level=0)
    res_hint2 = update(0.25, is_correct=True, params=base, hint_level=2)

    assert res_indep.p_after == pytest.approx(0.6000, abs=1e-4)
    assert res_hint2.p_after == pytest.approx(0.386667, abs=1e-4)
    assert (res_hint2.p_after - res_hint2.p_before) < (res_indep.p_after - res_indep.p_before)
    assert res_hint2.effective_guess == pytest.approx(0.69)

    # Incorrect uses uninflated guess and lowers posterior before transition
    # p_l_obs = 0.025 / (0.025 + 0.5625) = 0.042553..., next = 0.042553 + 0.957447 * 0.12 = 0.157447
    res_wrong = update(0.25, is_correct=False, params=base, hint_level=2)
    assert res_wrong.effective_guess == pytest.approx(0.25)
    assert res_wrong.p_after == pytest.approx(0.157447, abs=1e-4)

    # Remedial clip watch uses P(T_remed)=0.18 transition
    res_remed = update(0.25, is_correct=True, params=base, event_type="remed_watch")
    assert res_remed.p_transit_used == pytest.approx(0.18)
    assert res_remed.p_after > res_indep.p_after


def test_bkt_fit_params_requires_50_samples_and_clamps_identifiability():
    from app.domains.review.mastery.bkt_tracker import BktParams, fit_params

    default = BktParams(p_init=0.25, p_transit=0.12, p_guess=0.25, p_slip=0.10)
    short_seqs = [[1, 1, 0, 1, 1] for _ in range(9)]  # 45 samples < 50
    short_res = fit_params(short_seqs, default_params=default)
    assert short_res.fitted is False
    assert short_res.params == default

    # Extreme all-correct sequences would push P(G)/P(S) to boundaries without clamping
    all_one_seqs = [[1] * 10 for _ in range(6)]  # 60 samples >= 50
    fit_one = fit_params(all_one_seqs, default_params=default)
    assert fit_one.fitted is True
    assert fit_one.backend in ("pybkt", "numpy_em")
    assert 0.05 <= fit_one.params.p_guess <= 0.35
    assert 0.02 <= fit_one.params.p_slip <= 0.25
    assert 0.01 <= fit_one.params.p_init <= 0.99
    assert 0.01 <= fit_one.params.p_transit <= 0.99


def test_fsrs_rating_mapping_and_cold_start_and_30d_decay():
    from datetime import datetime, timedelta, timezone

    from fsrs import Rating

    from app.domains.review.mastery.fsrs_scheduler import (
        effective_mastery,
        is_card_due,
        map_rating,
        new_card_json,
        review,
    )

    assert map_rating(is_correct=False) == Rating.Again
    assert map_rating(is_correct=True, revealed=True) == Rating.Again
    assert map_rating(is_correct=True, hint_level=1) == Rating.Hard
    assert map_rating(is_correct=True, hint_level=0, response_ms=91_000) == Rating.Hard
    assert map_rating(is_correct=True, hint_level=0, response_ms=40_000) == Rating.Good
    assert map_rating(is_correct=True, hint_level=0, response_ms=20_000, bloom_level="remember") == Rating.Good
    assert map_rating(is_correct=True, hint_level=0, response_ms=25_000, bloom_level="analyze") == Rating.Easy
    assert map_rating(is_correct=True, hint_level=0, response_ms=18_000, bloom_level="apply") == Rating.Easy

    t0 = datetime(2026, 12, 1, 8, 0, tzinfo=timezone.utc)
    fresh_json = new_card_json(now=t0)
    p_eff_cold, r_cold = effective_mastery(0.25, fresh_json, now=t0)
    assert r_cold == pytest.approx(1.0)
    assert p_eff_cold == pytest.approx(0.25)

    p_eff_watched, r_watched = effective_mastery(0.38, fresh_json, now=t0)
    assert r_watched == pytest.approx(1.0)
    assert p_eff_watched == pytest.approx(0.38)

    # First Good review at t0 -> R(0d)=1.0, not due immediately, decays below 0.75 at +30d
    step1 = review(fresh_json, Rating.Good, now=t0)
    assert step1.rating == Rating.Good
    assert step1.due_at > t0
    assert is_card_due(step1.card_json, now=t0 + timedelta(minutes=1)) is False

    p_eff_now, r_now = effective_mastery(0.90, step1.card_json, now=t0)
    assert r_now == pytest.approx(1.0, abs=1e-4)
    assert p_eff_now == pytest.approx(0.90, abs=1e-4)

    t30 = t0 + timedelta(days=30)
    p_eff_30d, r_30d = effective_mastery(0.90, step1.card_json, now=t30)
    assert 0.0 < r_30d < 0.75
    assert p_eff_30d < 0.75
    assert is_card_due(step1.card_json, now=t30) is True

    # Exact formula check for reviewed card: P_eff = 0.20 + max(0, P(L) - 0.20) * R
    assert p_eff_30d == pytest.approx(0.20 + (0.90 - 0.20) * r_30d, abs=1e-6)
    p_eff_low, _ = effective_mastery(0.10, step1.card_json, now=t30)
    assert p_eff_low == pytest.approx(0.20, abs=1e-6)


def test_remediation_prunes_mastered_frontier_and_blocks_deep_ancestors():
    from app.domains.review.mastery.remediation import compute_remediation_path

    # Chain: A0(0.20) -> A(0.90) -> B(0.30) -> C(0.40, failed)
    subgraph = {
        "series_id": 3192,
        "target_kp_code": "C",
        "source": "neo4j",
        "target": {"kp_code": "C", "name": "C", "primary_video_id": 2, "primary_start_ms": 0, "primary_end_ms": 60_000, "topo_level": 3},
        "ancestors": [
            {"kp_code": "B", "name": "B", "primary_video_id": 1, "primary_start_ms": 100_000, "primary_end_ms": 160_000, "topo_level": 2, "hop": 1},
            {"kp_code": "A", "name": "A", "primary_video_id": 1, "primary_start_ms": 10_000, "primary_end_ms": 70_000, "topo_level": 1, "hop": 2},
            {"kp_code": "A0", "name": "A0", "primary_video_id": 1, "primary_start_ms": 0, "primary_end_ms": 10_000, "topo_level": 0, "hop": 3},
        ],
        "edges": [
            {"from_kp_code": "A0", "to_kp_code": "A"},
            {"from_kp_code": "A", "to_kp_code": "B"},
            {"from_kp_code": "B", "to_kp_code": "C"},
        ],
    }
    res = compute_remediation_path(
        subgraph,
        effective_masteries={"A0": 0.20, "A": 0.90, "B": 0.30, "C": 0.40},
        lesson_orders={1: 1, 2: 2},
    )
    assert res.selected_kps == ["B", "C"]
    assert res.skipped_mastered_kps == ["A"]
    assert "A0" not in res.selected_kps
    assert [c.kp_codes for c in res.clips] == [["B"], ["C"]]
    assert res.total_duration_sec == pytest.approx(120.0)
    assert res.budget_applied is False
    assert res.compute_ms < 30.0


def test_remediation_merges_same_video_within_15s_and_never_crosses_video():
    from app.domains.review.mastery.remediation import compute_remediation_path

    # K1 [0, 30s] vid=10, K2 [45s, 75s] vid=10 (exact 15s gap -> MUST merge)
    # K3 [90.001s, 120s] vid=10 (15.001s gap -> MUST NOT merge)
    # K4 [125s, 155s] vid=11 (5s gap BUT different video_id -> MUST NOT merge)
    subgraph = {
        "series_id": 3192,
        "target_kp_code": "K4",
        "source": "mysql_fallback",
        "target": {"kp_code": "K4", "name": "K4", "primary_video_id": 11, "primary_start_ms": 125_000, "primary_end_ms": 155_000, "topo_level": 3},
        "ancestors": [
            {"kp_code": "K3", "name": "K3", "primary_video_id": 10, "primary_start_ms": 90_001, "primary_end_ms": 120_000, "topo_level": 2, "hop": 1},
            {"kp_code": "K2", "name": "K2", "primary_video_id": 10, "primary_start_ms": 45_000, "primary_end_ms": 75_000, "topo_level": 1, "hop": 2},
            {"kp_code": "K1", "name": "K1", "primary_video_id": 10, "primary_start_ms": 0, "primary_end_ms": 30_000, "topo_level": 0, "hop": 3},
        ],
        "edges": [
            {"from_kp_code": "K1", "to_kp_code": "K2"},
            {"from_kp_code": "K2", "to_kp_code": "K3"},
            {"from_kp_code": "K3", "to_kp_code": "K4"},
        ],
    }
    res = compute_remediation_path(
        subgraph,
        effective_masteries={"K1": 0.25, "K2": 0.30, "K3": 0.35, "K4": 0.20},
        lesson_orders={10: 1, 11: 2},
    )
    assert len(res.clips) == 3
    assert res.clips[0].video_id == 10
    assert res.clips[0].kp_codes == ["K1", "K2"]
    assert res.clips[0].start_ms == 0
    assert res.clips[0].end_ms == 75_000
    assert res.clips[0].merged_count == 2
    assert res.clips[1].video_id == 10
    assert res.clips[1].kp_codes == ["K3"]
    assert res.clips[2].video_id == 11
    assert res.clips[2].kp_codes == ["K4"]
    assert res.total_duration_sec == pytest.approx(75.0 + 29.999 + 30.0, abs=0.05)


def test_remediation_budget_600s_dijkstra_and_merge_overflow_guard():
    from app.domains.review.mastery.remediation import compute_remediation_path

    # Two competing roots feeding target T (120s):
    # Path 1: R1 (240s, p_eff=0.10 -> deficit=0.65) -> T (120s) = 360s, low cost
    # Path 2: R2 (540s, p_eff=0.60 -> deficit=0.15) -> T (120s) = 660s, high cost
    # Combined total = 900s > 600s -> Dijkstra must choose R1 -> T and drop R2
    subgraph = {
        "series_id": 3192,
        "target_kp_code": "T",
        "source": "neo4j",
        "target": {"kp_code": "T", "name": "T", "primary_video_id": 3, "primary_start_ms": 0, "primary_end_ms": 120_000, "topo_level": 2},
        "ancestors": [
            {"kp_code": "R1", "name": "R1", "primary_video_id": 1, "primary_start_ms": 0, "primary_end_ms": 240_000, "topo_level": 0, "hop": 1},
            {"kp_code": "R2", "name": "R2", "primary_video_id": 2, "primary_start_ms": 0, "primary_end_ms": 540_000, "topo_level": 0, "hop": 1},
        ],
        "edges": [
            {"from_kp_code": "R1", "to_kp_code": "T"},
            {"from_kp_code": "R2", "to_kp_code": "T"},
        ],
    }
    res = compute_remediation_path(
        subgraph,
        effective_masteries={"R1": 0.10, "R2": 0.60, "T": 0.25},
        lesson_orders={1: 1, 2: 2, 3: 3},
    )
    assert res.budget_applied is True
    assert res.selected_kps == ["R1", "T"]
    assert res.dropped_budget_kps == ["R2"]
    assert res.total_duration_sec <= 600.0
    assert res.compute_ms < 30.0

    # Merge-overflow guard: raw sum 300s + 296s = 596s <= 600s,
    # BUT gap is 14s on same video -> merged [0, 610s] = 610s > 600s!
    overflow_sub = {
        "series_id": 3192,
        "target_kp_code": "B",
        "source": "neo4j",
        "target": {"kp_code": "B", "name": "B", "primary_video_id": 5, "primary_start_ms": 314_000, "primary_end_ms": 610_000, "topo_level": 1},
        "ancestors": [
            {"kp_code": "A", "name": "A", "primary_video_id": 5, "primary_start_ms": 0, "primary_end_ms": 300_000, "topo_level": 0, "hop": 1},
        ],
        "edges": [{"from_kp_code": "A", "to_kp_code": "B"}],
    }
    overflow_res = compute_remediation_path(
        overflow_sub,
        effective_masteries={"A": 0.20, "B": 0.20},
        lesson_orders={5: 1},
    )
    assert overflow_res.total_duration_sec <= 600.0
    assert overflow_res.budget_applied is True
    assert overflow_res.selected_kps == ["B"]
    assert overflow_res.dropped_budget_kps == ["A"]


def test_interrogate_regressions_bkt_and_remediation():
    from app.domains.review.mastery.bkt_tracker import BktParams, fit_params, update
    from app.domains.review.mastery.remediation import compute_remediation_path

    base = BktParams(p_init=0.25, p_transit=0.12, p_guess=0.25, p_slip=0.10)

    # Finding #1: revealed=True with is_correct=True must not grant independent mastery boost
    res_rev = update(0.25, is_correct=True, params=base, hint_level=0, revealed=True)
    res_wrong = update(0.25, is_correct=False, params=base, hint_level=0)
    assert res_rev.p_after == pytest.approx(res_wrong.p_after, abs=1e-6)
    assert res_rev.p_after < 0.25

    # Finding #3: watch-only remed_watch must not re-floor a failed learner (0.10) back to 0.38
    res_watch = update(0.10, is_correct=None, params=base, event_type="remed_watch", watch_ratio=0.90)
    assert res_watch.p_after == pytest.approx(0.10 + 0.90 * 0.18, abs=1e-6)

    # Finding #4: NaN/Inf/-1 rejected instead of coerced
    with pytest.raises(ValueError):
        update(float("nan"), is_correct=True, params=base)
    with pytest.raises(ValueError):
        fit_params([[float("nan")] * 50], default_params=base)
    with pytest.raises(ValueError):
        fit_params([[-1] * 50], default_params=base)

    # Finding #2: non-contiguous A(v1) -> B(v2) -> C(v1) must NOT merge A & C ahead of B
    nc_sub = {
        "series_id": 3192,
        "target_kp_code": "C",
        "source": "neo4j",
        "target": {"kp_code": "C", "name": "C", "primary_video_id": 1, "primary_start_ms": 20_000, "primary_end_ms": 30_000, "topo_level": 2},
        "ancestors": [
            {"kp_code": "B", "name": "B", "primary_video_id": 2, "primary_start_ms": 0, "primary_end_ms": 10_000, "topo_level": 1, "hop": 1},
            {"kp_code": "A", "name": "A", "primary_video_id": 1, "primary_start_ms": 0, "primary_end_ms": 10_000, "topo_level": 0, "hop": 2},
        ],
        "edges": [
            {"from_kp_code": "A", "to_kp_code": "B"},
            {"from_kp_code": "B", "to_kp_code": "C"},
        ],
    }
    nc_res = compute_remediation_path(
        nc_sub,
        effective_masteries={"A": 0.2, "B": 0.2, "C": 0.2},
        lesson_orders={1: 1, 2: 2},
    )
    assert [c.kp_codes for c in nc_res.clips] == [["A"], ["B"], ["C"]]
    assert nc_res.total_duration_sec == pytest.approx(30.0)

    # Finding #6a: sum(clip.duration_sec) must stay <= 600.0 even with 200 sub-10ms clips
    round_sub = {
        "series_id": 3192,
        "target_kp_code": "T",
        "source": "neo4j",
        "target": {"kp_code": "T", "name": "T", "primary_video_id": 999, "primary_start_ms": 0, "primary_end_ms": 598_800, "topo_level": 1},
        "ancestors": [
            {"kp_code": f"P{i:03d}", "name": f"P{i}", "primary_video_id": i + 1, "primary_start_ms": 0, "primary_end_ms": 6, "topo_level": 0, "hop": 1}
            for i in range(200)
        ],
        "edges": [{"from_kp_code": f"P{i:03d}", "to_kp_code": "T"} for i in range(200)],
    }
    round_res = compute_remediation_path(
        round_sub,
        effective_masteries={"T": 0.2, **{f"P{i:03d}": 0.2 for i in range(200)}},
    )
    assert sum(c.duration_sec for c in round_res.clips) <= 600.0
    assert round_res.total_duration_sec <= 600.0

    # Finding #6b: budget fallback must keep connected suffix ending at target (never skip middle B)
    chain_sub = {
        "series_id": 3192,
        "target_kp_code": "T",
        "source": "neo4j",
        "target": {"kp_code": "T", "name": "T", "primary_video_id": 3, "primary_start_ms": 0, "primary_end_ms": 50_000, "topo_level": 2},
        "ancestors": [
            {"kp_code": "B", "name": "B", "primary_video_id": 2, "primary_start_ms": 0, "primary_end_ms": 560_000, "topo_level": 1, "hop": 1},
            {"kp_code": "A", "name": "A", "primary_video_id": 1, "primary_start_ms": 0, "primary_end_ms": 100_000, "topo_level": 0, "hop": 2},
        ],
        "edges": [
            {"from_kp_code": "A", "to_kp_code": "B"},
            {"from_kp_code": "B", "to_kp_code": "T"},
        ],
    }
    chain_res = compute_remediation_path(
        chain_sub,
        effective_masteries={"A": 0.2, "B": 0.2, "T": 0.2},
        lesson_orders={1: 1, 2: 2, 3: 3},
    )
    assert chain_res.selected_kps == ["T"]
    assert chain_res.dropped_budget_kps == ["A", "B"]



