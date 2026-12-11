"""Unit tests for T09 two-stage Blind Solver, three-dimensional Critic, and bounded slot state machine."""
from __future__ import annotations

import random

import pytest
from pydantic import ValidationError

from app.domains.video_learning.artifacts import (
    Chapter,
    EduVideoSource,
    MindMap,
    MindMapNode,
    Segment,
    StructuredSummary,
    Transcript,
    VideoArtifact,
)
from app.domains.video_learning.bloom_schemas import (
    AttemptDecision,
    BloomLevel,
    CriticVerdict,
    DraftBloomQuestion,
    GroundedBloomQuestion,
    MisconceptionType,
    SolverAnswer,
    SolverRequest,
    SolverStage,
    SourceWindow,
)
from app.domains.video_learning.exercise_pipeline import (
    BloomSlot,
    GenerationRequest,
    extract_source_windows,
    verify_question_slot,
)


def _make_artifact(*, single_window: bool = False) -> VideoArtifact:
    if single_window:
        segments = [
            Segment(start=0.0, end=20.0, text="第一章讲解梯度下降的核心步骤：计算损失对参数的偏导数并沿负梯度方向更新。"),
        ]
        chapters = [Chapter(title="梯度下降核心", start=0.0, summary="偏导数与参数更新")]
    else:
        segments = [
            Segment(start=0.0, end=18.0, text="第一章讲解前向传播过程，将输入特征与权重相乘并加上偏置项。"),
            Segment(start=40.0, end=65.0, text="第二章讲解反向传播过程，利用链式法则将输出层误差逐层回传。"),
        ]
        chapters = [
            Chapter(title="前向传播", start=0.0, summary="线性变换"),
            Chapter(title="反向传播", start=40.0, summary="链式法则"),
        ]

    children = [
        MindMapNode(
            id=f"ch_{idx}",
            label=ch.title,
            type="chapter",
            summary=ch.summary,
            children=[],
            time_anchor=ch.start,
            source_chapter_titles=[ch.title],
            source_chapter_starts=[ch.start],
        )
        for idx, ch in enumerate(chapters)
    ]
    root = MindMapNode(
        id="root",
        label="深度学习基础",
        type="root",
        summary="课程概览",
        children=children,
        time_anchor=None,
        source_chapter_titles=[],
        source_chapter_starts=[],
    )
    return VideoArtifact.model_construct(
        schema_version=4,
        quality="asr_compiled",
        source=EduVideoSource(
            platform="edu",
            source_kind="existing_video",
            session_id=101,
            video_id=202,
            asset_id=303,
            media_sha256="a" * 64,
            url="edu://video/202",
            title="深度学习基础",
            duration=120.0,
        ),
        transcript=Transcript(full_text="\n".join(s.text for s in segments), segments=segments),
        chapters=chapters,
        summary=StructuredSummary(
            title="深度学习基础",
            overview="讲解前向传播与反向传播。",
            key_points=["前向传播", "反向传播"],
        ),
        knowledge_note="课程笔记",
        mindmap=MindMap(version=1, title="深度学习基础", root="root", nodes=[root]),
        compiler=None,
        content_sha256="b" * 64,
        artifact_sha256="c" * 64,
    )


def _make_draft(
    *,
    bloom_level: BloomLevel = BloomLevel.REMEMBER,
    window_id: int = 0,
    answer: str = "B",
    stem: str = "关于反向传播与链式法则，以下哪项描述符合课程讲解？",
    correct_text: str = "利用链式法则将输出层误差逐层回传",
    distractor_texts: tuple[str, str, str] = (
        "跳过求导过程直接随机更新参数",
        "仅在测试阶段调整卷积核权重",
        "将损失函数固定为零以加快训练",
    ),
) -> DraftBloomQuestion:
    misconceptions = [
        (
            MisconceptionType.PROCEDURAL_SLIP,
            "误认为无需链式求导即可更新参数",
            "回顾反向传播如何通过链式法则计算每一层的偏导数。",
        ),
        (
            MisconceptionType.CONDITION_OMISSION,
            "混淆训练与测试阶段的参数更新条件",
            "区分训练阶段需要反向更新权重，测试阶段仅做前向推理。",
        ),
        (
            MisconceptionType.CONCEPT_CONFUSION,
            "混淆损失优化目标与零值约束",
            "损失函数用于衡量预测误差，需通过最小化而非置零来优化。",
        ),
    ]
    options: list[dict] = []
    d_idx = 0
    for lbl in ("A", "B", "C", "D"):
        if lbl == answer:
            options.append({"label": lbl, "content": correct_text})
        else:
            mt, ml, rh = misconceptions[d_idx]
            options.append(
                {
                    "label": lbl,
                    "content": distractor_texts[d_idx],
                    "misconception_type": mt,
                    "misconception_label": ml,
                    "remediation_hint": rh,
                }
            )
            d_idx += 1
    return DraftBloomQuestion.model_validate(
        {
            "bloom_level": bloom_level,
            "stem": stem,
            "options": options,
            "answer": answer,
            "analysis": "根据课程视频讲解，正确选项准确反映了核心机制，其余选项存在典型误解。",
            "source_window_id": window_id,
        }
    )


class _FixedGenerator:
    def __init__(self, *, bloom_level: BloomLevel, answer: str = "B", correct_text: str = "利用链式法则将输出层误差逐层回传") -> None:
        self.bloom_level = bloom_level
        self.answer = answer
        self.correct_text = correct_text
        self.requests: list[GenerationRequest] = []

    async def generate(self, req: GenerationRequest) -> DraftBloomQuestion:
        self.requests.append(req)
        return _make_draft(
            bloom_level=self.bloom_level,
            window_id=req.window.id,
            answer=self.answer,
            correct_text=self.correct_text,
        )


class _AlwaysPassCritic:
    def __init__(self, target_bloom: BloomLevel) -> None:
        self.target_bloom = target_bloom

    async def critique(self, question: GroundedBloomQuestion, window: SourceWindow) -> CriticVerdict:
        return CriticVerdict(
            faithfulness=5,
            uniqueness=5,
            bloom_alignment=5,
            predicted_bloom=self.target_bloom,
            fix_instructions=[],
            model_claimed_pass=True,
        )


class _SmartSolver:
    def __init__(self, correct_text: str, *, confidence: float = 0.9) -> None:
        self.correct_text = correct_text
        self.confidence = confidence
        self.requests: list[SolverRequest] = []

    async def solve(self, req: SolverRequest) -> SolverAnswer:
        self.requests.append(req)
        for opt in req.options:
            if opt.content == self.correct_text:
                return SolverAnswer(predicted_label=opt.label, confidence=self.confidence, cue="依据材料直接匹配")
        return SolverAnswer(predicted_label="A", confidence=0.2, cue="未命中")


class _FixedBSolver:
    def __init__(self, *, confidence: float = 0.9) -> None:
        self.confidence = confidence
        self.requests: list[SolverRequest] = []

    async def solve(self, req: SolverRequest) -> SolverAnswer:
        self.requests.append(req)
        return SolverAnswer(predicted_label="B", confidence=self.confidence, cue="盲选显示位B")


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


class TestBlindSolverPermutationSlice2:
    @pytest.mark.asyncio
    async def test_smart_solver_passes_across_20_permutation_seeds_for_answer_b(self) -> None:
        artifact = _make_artifact(single_window=False)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=0, bloom_level=BloomLevel.REMEMBER, suggested_window_id=0)
        correct_text = "利用链式法则将输出层误差逐层回传"

        for seed in range(20):
            generator = _FixedGenerator(bloom_level=BloomLevel.REMEMBER, answer="B", correct_text=correct_text)
            solver = _SmartSolver(correct_text, confidence=0.9)
            critic = _AlwaysPassCritic(BloomLevel.REMEMBER)
            outcome = await verify_question_slot(
                slot,
                windows=windows,
                artifact=artifact,
                generator=generator,
                solver=solver,
                critic=critic,
                rng=random.Random(seed),
            )
            assert outcome.status == "accepted"
            assert outcome.question is not None
            assert outcome.question.answer == "B"
            assert len(outcome.attempts) == 1
            assert outcome.attempts[0].attempt_no == 1
            assert outcome.attempts[0].decision == AttemptDecision.ACCEPTED
            verdict = outcome.attempts[0].solver_verdicts[0]
            assert verdict.stage == SolverStage.PERMUTED
            assert verdict.passed is True
            assert verdict.predicted_original == "B"

    @pytest.mark.asyncio
    async def test_fixed_b_solver_only_passes_when_displayed_b_matches_correct_content(self) -> None:
        artifact = _make_artifact(single_window=True)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=0, bloom_level=BloomLevel.REMEMBER, suggested_window_id=0)
        correct_text = "利用链式法则将输出层误差逐层回传"

        pass_count = 0
        for seed in range(20):
            generator = _FixedGenerator(bloom_level=BloomLevel.REMEMBER, answer="B", correct_text=correct_text)
            solver = _FixedBSolver(confidence=0.9)
            critic = _AlwaysPassCritic(BloomLevel.REMEMBER)
            outcome = await verify_question_slot(
                slot,
                windows=windows,
                artifact=artifact,
                generator=generator,
                solver=solver,
                critic=critic,
                rng=random.Random(seed),
            )
            first_req = solver.requests[0]
            displayed_b_content = next(opt.content for opt in first_req.options if opt.label == "B")
            expected_stage1_pass = displayed_b_content == correct_text
            verdict = outcome.attempts[0].solver_verdicts[0]
            assert verdict.passed is expected_stage1_pass
            if verdict.passed:
                pass_count += 1

        assert pass_count < 20

    @pytest.mark.asyncio
    async def test_smart_solver_below_confidence_threshold_fails_and_eliminates_on_single_window(self) -> None:
        artifact = _make_artifact(single_window=True)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=0, bloom_level=BloomLevel.REMEMBER, suggested_window_id=0)
        correct_text = "利用链式法则将输出层误差逐层回传"

        generator = _FixedGenerator(bloom_level=BloomLevel.REMEMBER, answer="B", correct_text=correct_text)
        solver = _SmartSolver(correct_text, confidence=0.74)
        critic = _AlwaysPassCritic(BloomLevel.REMEMBER)
        outcome = await verify_question_slot(
            slot,
            windows=windows,
            artifact=artifact,
            generator=generator,
            solver=solver,
            critic=critic,
            rng=random.Random(42),
        )
        assert outcome.status == "eliminated"
        assert outcome.question is None
        assert len(outcome.attempts) == 3
        assert [a.reject_stage for a in outcome.attempts] == [
            SolverStage.PERMUTED.value,
            SolverStage.PERMUTED.value,
            SolverStage.PERMUTED.value,
        ]
        assert outcome.attempts[-1].decision == AttemptDecision.REJECTED


class TestBlindSolverShortcutSlice3:
    @pytest.mark.asyncio
    async def test_apply_question_with_lexical_leak_is_caught_by_shortcut_check_and_repaired(
        self,
    ) -> None:
        artifact = _make_artifact(single_window=False)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=2, bloom_level=BloomLevel.APPLY, suggested_window_id=0)

        leaky_keyword = "超参数退火核"
        leaky_correct = f"使用{leaky_keyword}策略调整步长"
        clean_correct = "根据当前梯度幅度动态缩放更新步长"

        class _RepairingGenerator:
            def __init__(self) -> None:
                self.requests: list[GenerationRequest] = []

            async def generate(self, req: GenerationRequest) -> DraftBloomQuestion:
                self.requests.append(req)
                if req.previous is None:
                    return _make_draft(
                        bloom_level=BloomLevel.APPLY,
                        window_id=req.window.id,
                        answer="C",
                        stem=f"在工程实践中，若需实施{leaky_keyword}来避免震荡，应采用何种做法？",
                        correct_text=leaky_correct,
                    )
                return _make_draft(
                    bloom_level=BloomLevel.APPLY,
                    window_id=req.window.id,
                    answer="C",
                    stem="当深层网络在训练后期出现损失震荡时，以下哪项调参做法最有效？",
                    correct_text=clean_correct,
                )

        class _ShortcutAwareSolver:
            def __init__(self) -> None:
                self.requests: list[SolverRequest] = []

            async def solve(self, req: SolverRequest) -> SolverAnswer:
                self.requests.append(req)
                if req.material is not None:
                    for opt in req.options:
                        if opt.content in (leaky_correct, clean_correct):
                            return SolverAnswer(
                                predicted_label=opt.label,
                                confidence=0.9,
                                cue="依据材料作答",
                            )
                    return SolverAnswer(predicted_label="A", confidence=0.2, cue="未命中")

                for opt in req.options:
                    if leaky_keyword in req.stem and leaky_keyword in opt.content:
                        return SolverAnswer(
                            predicted_label=opt.label,
                            confidence=0.9,
                            cue="题干关键词与选项重合",
                        )
                return SolverAnswer(predicted_label="A", confidence=0.35, cue="无明显语法线索")

        generator = _RepairingGenerator()
        solver = _ShortcutAwareSolver()
        critic = _AlwaysPassCritic(BloomLevel.APPLY)

        outcome = await verify_question_slot(
            slot,
            windows=windows,
            artifact=artifact,
            generator=generator,
            solver=solver,
            critic=critic,
            rng=random.Random(7),
        )
        assert outcome.status == "accepted"
        assert len(outcome.attempts) == 2

        first = outcome.attempts[0]
        assert first.decision == AttemptDecision.REPAIRED
        assert first.reject_stage == SolverStage.SHORTCUT.value
        assert any("shortcut_leak" in r and "题干关键词与选项重合" in r for r in first.failure_reasons)

        second_req = generator.requests[1]
        assert second_req.previous is not None
        assert any("shortcut_leak" in r and "题干关键词与选项重合" in r for r in second_req.feedback)
        assert outcome.attempts[1].decision == AttemptDecision.ACCEPTED

    @pytest.mark.asyncio
    async def test_remember_question_skips_stage2_shortcut_check(self) -> None:
        artifact = _make_artifact(single_window=False)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=0, bloom_level=BloomLevel.REMEMBER, suggested_window_id=0)
        correct_text = "利用链式法则将输出层误差逐层回传"

        generator = _FixedGenerator(bloom_level=BloomLevel.REMEMBER, answer="B", correct_text=correct_text)
        solver = _SmartSolver(correct_text, confidence=0.9)
        critic = _AlwaysPassCritic(BloomLevel.REMEMBER)

        outcome = await verify_question_slot(
            slot,
            windows=windows,
            artifact=artifact,
            generator=generator,
            solver=solver,
            critic=critic,
            rng=random.Random(1),
        )
        assert outcome.status == "accepted"
        assert len(solver.requests) == 1
        assert solver.requests[0].material is not None


class TestBoundedVerificationLoopSlice4:
    @pytest.mark.asyncio
    async def test_two_repairs_plus_one_window_switch_then_eliminated_after_4_attempts(self) -> None:
        artifact = _make_artifact(single_window=False)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=3, bloom_level=BloomLevel.ANALYZE, suggested_window_id=0)
        correct_text = "利用链式法则将输出层误差逐层回传"

        class _AlwaysFailCritic:
            async def critique(
                self,
                question: GroundedBloomQuestion,
                window: SourceWindow,
            ) -> CriticVerdict:
                return CriticVerdict(
                    faithfulness=3,
                    uniqueness=5,
                    bloom_alignment=5,
                    predicted_bloom=BloomLevel.ANALYZE,
                    fix_instructions=["请收窄干扰项D"],
                    model_claimed_pass=True,
                )

        class _NeutralShortcutSolver:
            async def solve(self, req: SolverRequest) -> SolverAnswer:
                if req.material is not None:
                    for opt in req.options:
                        if opt.content == correct_text:
                            return SolverAnswer(predicted_label=opt.label, confidence=0.9, cue="材料匹配")
                return SolverAnswer(predicted_label="A", confidence=0.25, cue="无材料")

        generator = _FixedGenerator(bloom_level=BloomLevel.ANALYZE, answer="B", correct_text=correct_text)
        outcome = await verify_question_slot(
            slot,
            windows=windows,
            artifact=artifact,
            generator=generator,
            solver=_NeutralShortcutSolver(),
            critic=_AlwaysFailCritic(),
            rng=random.Random(99),
        )

        assert outcome.status == "eliminated"
        assert outcome.question is None
        assert len(outcome.attempts) == 4
        assert len(generator.requests) == 4
        assert [a.attempt_no for a in outcome.attempts] == [1, 2, 3, 4]
        assert [a.decision for a in outcome.attempts] == [
            AttemptDecision.REPAIRED,
            AttemptDecision.REPAIRED,
            AttemptDecision.REPAIRED,
            AttemptDecision.REJECTED,
        ]
        assert [a.action.value for a in outcome.attempts] == [
            "initial",
            "repair",
            "repair",
            "window_switch",
        ]
        assert outcome.attempts[3].source_window_id != outcome.attempts[0].source_window_id
        assert "请收窄干扰项D" in generator.requests[1].feedback
        assert generator.requests[3].previous is None
        assert generator.requests[3].feedback == ()

    @pytest.mark.asyncio
    async def test_single_window_eliminates_after_3_attempts_without_switch(self) -> None:
        artifact = _make_artifact(single_window=True)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=0, bloom_level=BloomLevel.UNDERSTAND, suggested_window_id=0)
        correct_text = "利用链式法则将输出层误差逐层回传"

        class _LowFaithCritic:
            async def critique(
                self,
                question: GroundedBloomQuestion,
                window: SourceWindow,
            ) -> CriticVerdict:
                return CriticVerdict(
                    faithfulness=2,
                    uniqueness=5,
                    bloom_alignment=5,
                    predicted_bloom=BloomLevel.UNDERSTAND,
                    fix_instructions=["补充窗口原文依据"],
                )

        generator = _FixedGenerator(bloom_level=BloomLevel.UNDERSTAND, answer="B", correct_text=correct_text)
        outcome = await verify_question_slot(
            slot,
            windows=windows,
            artifact=artifact,
            generator=generator,
            solver=_SmartSolver(correct_text, confidence=0.9),
            critic=_LowFaithCritic(),
            rng=random.Random(12),
        )
        assert outcome.status == "eliminated"
        assert len(outcome.attempts) == 3
        assert [a.decision for a in outcome.attempts] == [
            AttemptDecision.REPAIRED,
            AttemptDecision.REPAIRED,
            AttemptDecision.REJECTED,
        ]

    @pytest.mark.asyncio
    async def test_generator_exceptions_count_against_bounded_budget_and_terminate(self) -> None:
        artifact = _make_artifact(single_window=False)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=0, bloom_level=BloomLevel.REMEMBER, suggested_window_id=0)

        class _ExplodingGenerator:
            def __init__(self) -> None:
                self.calls = 0

            async def generate(self, req: GenerationRequest) -> DraftBloomQuestion:
                self.calls += 1
                raise RuntimeError("upstream LLM timeout")

        generator = _ExplodingGenerator()
        outcome = await verify_question_slot(
            slot,
            windows=windows,
            artifact=artifact,
            generator=generator,
            solver=_SmartSolver("unused"),
            critic=_AlwaysPassCritic(BloomLevel.REMEMBER),
            rng=random.Random(3),
        )
        assert outcome.status == "eliminated"
        assert generator.calls == 4
        assert len(outcome.attempts) == 4
        assert all(a.reject_stage == "generation" for a in outcome.attempts)
        assert outcome.attempts[-1].decision == AttemptDecision.REJECTED

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_label", ["a", "E"])
    async def test_invalid_solver_predicted_label_is_contained_as_bounded_failure(
        self,
        bad_label: str,
    ) -> None:
        artifact = _make_artifact(single_window=True)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=0, bloom_level=BloomLevel.REMEMBER, suggested_window_id=0)
        correct_text = "利用链式法则将输出层误差逐层回传"

        class _MalformedSolver:
            async def solve(self, req: SolverRequest) -> SolverAnswer:
                return SolverAnswer.model_construct(
                    predicted_label=bad_label,
                    confidence=0.9,
                    cue="malformed label",
                )

        generator = _FixedGenerator(bloom_level=BloomLevel.REMEMBER, answer="B", correct_text=correct_text)
        outcome = await verify_question_slot(
            slot,
            windows=windows,
            artifact=artifact,
            generator=generator,
            solver=_MalformedSolver(),
            critic=_AlwaysPassCritic(BloomLevel.REMEMBER),
            rng=random.Random(5),
        )
        assert outcome.status == "eliminated"
        assert len(outcome.attempts) == 3
        assert all(a.reject_stage == SolverStage.PERMUTED.value for a in outcome.attempts)
        assert outcome.attempts[-1].decision == AttemptDecision.REJECTED

    @pytest.mark.asyncio
    async def test_critic_exception_is_contained_within_bounded_budget(self) -> None:
        artifact = _make_artifact(single_window=True)
        windows = extract_source_windows(artifact)
        slot = BloomSlot(slot_index=0, bloom_level=BloomLevel.REMEMBER, suggested_window_id=0)
        correct_text = "利用链式法则将输出层误差逐层回传"

        class _ExplodingCritic:
            async def critique(
                self,
                question: GroundedBloomQuestion,
                window: SourceWindow,
            ) -> CriticVerdict:
                raise RuntimeError("critic upstream timeout")

        generator = _FixedGenerator(bloom_level=BloomLevel.REMEMBER, answer="B", correct_text=correct_text)
        outcome = await verify_question_slot(
            slot,
            windows=windows,
            artifact=artifact,
            generator=generator,
            solver=_SmartSolver(correct_text, confidence=0.9),
            critic=_ExplodingCritic(),
            rng=random.Random(6),
        )
        assert outcome.status == "eliminated"
        assert len(outcome.attempts) == 3
        assert all(a.reject_stage == "critic" for a in outcome.attempts)
        assert any("error:RuntimeError" in r for r in outcome.attempts[0].failure_reasons)
