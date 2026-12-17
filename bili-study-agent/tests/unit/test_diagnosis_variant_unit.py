"""Unit tests for O(1) misconception resolution, Jaccard deduplication, and variant verification."""
from __future__ import annotations

import asyncio
import random

import pytest

from app.domains.video_learning.bloom_schemas import (
    BloomLevel,
    DisplayedOption,
    MisconceptionType,
    SolverAnswer,
    SolverRequest,
    SourceWindow,
)
from app.domains.video_learning.diagnosis import (
    VARIANT_MAX_JACCARD,
    VariantDraft,
    VariantGenerationRequest,
    compute_stem_jaccard,
    generate_verified_variant,
    resolve_distractor_misconception,
)


def _sample_window() -> SourceWindow:
    return SourceWindow(
        id=0,
        node_id="node_1",
        chapter_title="HTTP 状态码与缓存机制",
        evidence_segment_ids=[0, 1],
        start_seconds=12.0,
        end_seconds=36.0,
        text="HTTP 304 表示协商缓存命中，客户端可直接使用本地缓存；只有满足强缓存或协商条件时才不会返回完整实体。",
    )


class _StubVariantGenerator:
    def __init__(self, draft: VariantDraft | None = None, *, delay: float = 0.0, exc: Exception | None = None):
        self._draft = draft
        self._delay = delay
        self._exc = exc
        self.calls = 0

    async def generate(self, req: VariantGenerationRequest) -> VariantDraft:
        self.calls += 1
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        if self._exc is not None:
            raise self._exc
        assert self._draft is not None
        return self._draft


class _StubSolver:
    def __init__(self, target_correct_content: str, *, confident: bool = True, wrong: bool = False):
        self._target_content = target_correct_content
        self._confident = confident
        self._wrong = wrong
        self.calls = 0

    async def solve(self, req: SolverRequest) -> SolverAnswer:
        self.calls += 1
        chosen = next(opt.label for opt in req.options if (opt.content != self._target_content) == self._wrong)
        return SolverAnswer(
            predicted_label=chosen,
            confidence=0.92 if self._confident else 0.40,
            cue="基于给定视频字幕片段推导",
        )


def _make_variant_draft(stem: str, correct_content: str = "仅当服务端校验资源未变更时返回 304 并复用本地缓存") -> VariantDraft:
    return VariantDraft(
        stem=stem,
        options=[
            DisplayedOption(label="A", content=correct_content),
            DisplayedOption(label="B", content="只要浏览器发起请求就必然返回 304 响应"),
            DisplayedOption(label="C", content="客户端无需发送任何校验头即可触发协商缓存"),
            DisplayedOption(label="D", content="服务端每次收到请求都会重新传输完整资源体"),
        ],
        answer="A",
        analysis="协商缓存需要校验 ETag 或 Last-Modified，未变更时才返回 304。",
    )


def test_compute_stem_jaccard_catches_paraphrase_and_punctuation_variants():
    base = "关于 HTTP 304 协商缓存的触发条件，以下哪项描述最准确？"
    exact = "关于 HTTP 304 协商缓存的触发条件，以下哪项描述最准确？"
    punct_tweaked = "关于HTTP 304协商缓存的触发条件 以下哪项描述最准确"
    fullwidth_tweaked = "关于 ＨＴＴＰ ３０４ 协商缓存的触发条件，以下哪项描述最准确？"
    near_copy = "关于 HTTP 304 协商缓存的触发条件，下列说法最准确的是？"
    distinct = "当浏览器携带 ETag 向源站发起校验并得到资源未修改响应时，系统应如何处理本地副本？"

    assert compute_stem_jaccard(base, exact) == pytest.approx(1.0)
    assert compute_stem_jaccard(base, punct_tweaked) >= VARIANT_MAX_JACCARD
    assert compute_stem_jaccard(base, fullwidth_tweaked) == pytest.approx(1.0)
    assert compute_stem_jaccard(base, near_copy) >= VARIANT_MAX_JACCARD
    assert compute_stem_jaccard(base, distinct) < VARIANT_MAX_JACCARD
    assert compute_stem_jaccard("", distinct) == 0.0


def test_resolve_distractor_misconception_o1_lookup_for_each_option():
    distractor_map = {
        "B": {
            "misconception_type": "condition_omission",
            "misconception_label": "忽略协商校验条件",
            "remediation_hint": "注意 304 必须经过 ETag 或 Last-Modified 校验。",
        },
        "C": {
            "misconception_type": "causal_reversal",
            "misconception_label": "因果顺序颠倒",
            "remediation_hint": "先校验是否过期，再决定是否复用本地缓存。",
        },
        "D": {
            "misconception_type": "overgeneralization",
            "misconception_label": "绝对化传输行为",
            "remediation_hint": "304 仅返回响应头而不重复传输资源体。",
        },
    }

    ok, m_type, m_label, hint = resolve_distractor_misconception(distractor_map, "A", "A")
    assert ok is True
    assert (m_type, m_label, hint) == (None, None, None)

    ok_b, type_b, label_b, hint_b = resolve_distractor_misconception(distractor_map, "B", "A")
    assert ok_b is False
    assert type_b == MisconceptionType.CONDITION_OMISSION
    assert label_b == "忽略协商校验条件"
    assert "ETag" in hint_b

    ok_c, type_c, _, _ = resolve_distractor_misconception(distractor_map, "C", "A")
    assert ok_c is False
    assert type_c == MisconceptionType.CAUSAL_REVERSAL

    ok_d, type_d, _, _ = resolve_distractor_misconception(distractor_map, "D", "A")
    assert ok_d is False
    assert type_d == MisconceptionType.OVERGENERALIZATION

    ok_missing, type_m, label_m, hint_m = resolve_distractor_misconception({}, "B", "A")
    assert ok_missing is False
    assert type_m is None and label_m is None and hint_m is None


@pytest.mark.asyncio
async def test_generate_verified_variant_accepts_distinct_solver_verified_draft():
    base_stem = "关于 HTTP 304 协商缓存的触发条件，以下哪项描述最准确？"
    draft = _make_variant_draft(
        "小张调试接口时发现浏览器收到了 304 响应头却仍渲染出页面，这一现象说明服务端与客户端完成了什么交互？"
    )
    gen = _StubVariantGenerator(draft)
    solver = _StubSolver(draft.options[0].content)

    outcome = await generate_verified_variant(
        base_stem=base_stem,
        bloom_level=BloomLevel.UNDERSTAND,
        target_misconception=MisconceptionType.CONDITION_OMISSION,
        misconception_label="忽略协商校验条件",
        window=_sample_window(),
        generator=gen,
        solver=solver,
        rng=random.Random(42),
        timeout_sec=2.0,
    )

    assert outcome.accepted is True
    assert outcome.draft is not None
    assert outcome.jaccard_similarity is not None
    assert outcome.jaccard_similarity < VARIANT_MAX_JACCARD
    assert outcome.reject_reason is None
    assert gen.calls == 1
    assert solver.calls == 1


@pytest.mark.asyncio
async def test_generate_verified_variant_rejects_high_jaccard_solver_fail_and_timeout():
    base_stem = "关于 HTTP 304 协商缓存的触发条件，以下哪项描述最准确？"
    copy_draft = _make_variant_draft("关于 HTTP 304 协商缓存的触发条件，以下哪个选项最准确？")

    jaccard_out = await generate_verified_variant(
        base_stem=base_stem,
        bloom_level=BloomLevel.UNDERSTAND,
        target_misconception=MisconceptionType.CONDITION_OMISSION,
        misconception_label="忽略协商校验条件",
        window=_sample_window(),
        generator=_StubVariantGenerator(copy_draft),
        solver=_StubSolver(copy_draft.options[0].content),
        rng=random.Random(42),
        timeout_sec=2.0,
    )
    assert jaccard_out.accepted is False
    assert jaccard_out.reject_reason == "jaccard_too_high"
    assert jaccard_out.jaccard_similarity >= VARIANT_MAX_JACCARD

    fresh_draft = _make_variant_draft(
        "若客户端带着旧版摘要请求静态脚本而源站返回 304 状态码，此时网络传输了哪些关键内容？"
    )
    solver_fail_out = await generate_verified_variant(
        base_stem=base_stem,
        bloom_level=BloomLevel.UNDERSTAND,
        target_misconception=MisconceptionType.CONDITION_OMISSION,
        misconception_label="忽略协商校验条件",
        window=_sample_window(),
        generator=_StubVariantGenerator(fresh_draft),
        solver=_StubSolver(fresh_draft.options[0].content, wrong=True),
        rng=random.Random(42),
        timeout_sec=2.0,
    )
    assert solver_fail_out.accepted is False
    assert solver_fail_out.reject_reason == "blind_solver_failed"

    timeout_out = await generate_verified_variant(
        base_stem=base_stem,
        bloom_level=BloomLevel.UNDERSTAND,
        target_misconception=MisconceptionType.CONDITION_OMISSION,
        misconception_label="忽略协商校验条件",
        window=_sample_window(),
        generator=_StubVariantGenerator(fresh_draft, delay=0.5),
        solver=_StubSolver(fresh_draft.options[0].content),
        rng=random.Random(42),
        timeout_sec=0.05,
    )
    assert timeout_out.accepted is False
    assert timeout_out.reject_reason == "timeout"
