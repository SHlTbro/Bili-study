"""Unit tests for T09 two-stage Blind Solver, three-dimensional Critic, and bounded slot state machine."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.domains.video_learning.bloom_schemas import (
    BloomLevel,
    CriticVerdict,
)


class TestCriticVerdictHardPassedSlice1:
    @pytest.mark.parametrize(
        "faithfulness,uniqueness,bloom_alignment,predicted_bloom,target_bloom,model_claimed_pass,expected",
        [
            (4, 4, 4, BloomLevel.APPLY, BloomLevel.APPLY, None, True),
            (5, 5, 3, BloomLevel.APPLY, BloomLevel.APPLY, True, False),
            (5, 5, 5, BloomLevel.UNDERSTAND, BloomLevel.APPLY, True, False),
            (5, 3, 5, BloomLevel.ANALYZE, BloomLevel.ANALYZE, True, False),
            (3, 5, 5, BloomLevel.REMEMBER, BloomLevel.REMEMBER, False, False),
            (5, 4, 4, BloomLevel.ANALYZE, BloomLevel.ANALYZE, False, True),
        ],
    )
    def test_hard_passed_server_computes_thresholds_and_ignores_model_claim(
        self,
        faithfulness: int,
        uniqueness: int,
        bloom_alignment: int,
        predicted_bloom: BloomLevel,
        target_bloom: BloomLevel,
        model_claimed_pass: bool | None,
        expected: bool,
    ) -> None:
        verdict = CriticVerdict(
            faithfulness=faithfulness,
            uniqueness=uniqueness,
            bloom_alignment=bloom_alignment,
            predicted_bloom=predicted_bloom,
            fix_instructions=[],
            model_claimed_pass=model_claimed_pass,
        )
        assert verdict.hard_passed(target_bloom) is expected

    @pytest.mark.parametrize(
        "field_name,bad_value",
        [
            ("faithfulness", 0),
            ("faithfulness", 6),
            ("uniqueness", 0),
            ("uniqueness", 6),
            ("bloom_alignment", 0),
            ("bloom_alignment", 6),
        ],
    )
    def test_critic_scores_out_of_1_to_5_raise_validation_error(
        self,
        field_name: str,
        bad_value: int,
    ) -> None:
        payload = {
            "faithfulness": 4,
            "uniqueness": 4,
            "bloom_alignment": 4,
            "predicted_bloom": BloomLevel.APPLY,
            "fix_instructions": [],
        }
        payload[field_name] = bad_value
        with pytest.raises(ValidationError):
            CriticVerdict.model_validate(payload)
