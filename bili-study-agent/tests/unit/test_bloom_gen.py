"""Unit tests for Bloom 4-tier exercise schemas, grounding, slot planning, and PydanticAI pipeline (T08)."""
from __future__ import annotations

from pathlib import Path
import pytest
from pydantic import ValidationError
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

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
    BloomGenerationResult,
    BloomLevel,
    BloomOption,
    DraftBloomBatch,
    DraftBloomQuestion,
    GroundedBloomQuestion,
    MisconceptionType,
    SourceWindow,
    VerificationOutcome,
)
from app.domains.video_learning.exercise_pipeline import (
    BloomSlot,
    extract_source_windows,
    generate_bloom_drafts,
    ground_draft_question,
    plan_bloom_slots,
)


def _valid_options(
    *,
    answer: str = "A",
    correct_text: str = "反向传播通过链式法则计算梯度",
    distractor_texts: tuple[str, str, str] = (
        "前向传播直接更新所有权重参数",
        "梯度下降通过随机采样跳过求导",
        "损失函数只在测试集上计算梯度",
    ),
) -> list[dict]:
    labels = ["A", "B", "C", "D"]
    misconceptions = [
        (
            MisconceptionType.CONCEPT_CONFUSION,
            "混淆前向传播与参数更新阶段",
            "回顾前向传播只负责计算输出与损失，参数更新在梯度计算之后。",
        ),
        (
            MisconceptionType.PROCEDURAL_SLIP,
            "误认为梯度下降不依赖求导过程",
            "检查梯度下降更新公式，确认每一步都需要损失对参数的偏导数。",
        ),
        (
            MisconceptionType.CONDITION_OMISSION,
            "忽略训练集与测试集的职责边界",
            "区分训练阶段反向传播更新参数与测试阶段仅做前向推理的条件。",
        ),
    ]
    opts: list[dict] = []
    d_idx = 0
    for label in labels:
        if label == answer:
            opts.append({"label": label, "content": correct_text})
        else:
            m_type, m_label, m_hint = misconceptions[d_idx]
            opts.append(
                {
                    "label": label,
                    "content": distractor_texts[d_idx],
                    "misconception_type": m_type,
                    "misconception_label": m_label,
                    "remediation_hint": m_hint,
                }
            )
            d_idx += 1
    return opts


def _valid_draft_payload(**overrides) -> dict:
    payload = {
        "bloom_level": BloomLevel.UNDERSTAND,
        "stem": "在神经网络训练过程中，反向传播算法的核心作用是什么？",
        "options": _valid_options(),
        "answer": "A",
        "analysis": "反向传播利用链式法则将输出层损失逐层回传，高效计算各层权重梯度。",
        "source_window_id": 0,
    }
    payload.update(overrides)
    return payload


class TestBloomSchemasSlice1:
    def test_enums_expose_canonical_bloom_levels_and_misconception_types(self):
        assert {lvl.value for lvl in BloomLevel} == {
            "remember",
            "understand",
            "apply",
            "analyze",
        }
        assert {mt.value for mt in MisconceptionType} == {
            "concept_confusion",
            "condition_omission",
            "causal_reversal",
            "overgeneralization",
            "procedural_slip",
        }

    def test_valid_draft_bloom_question_passes(self):
        draft = DraftBloomQuestion.model_validate(_valid_draft_payload())
        assert draft.bloom_level == BloomLevel.UNDERSTAND
        assert draft.answer == "A"
        assert draft.source_window_id == 0
        correct = next(opt for opt in draft.options if opt.label == draft.answer)
        assert correct.misconception_type is None
        assert correct.misconception_label is None
        assert correct.remediation_hint is None

    @pytest.mark.parametrize(
        "bad_field,bad_value",
        [
            ("misconception_type", MisconceptionType.CONCEPT_CONFUSION),
            ("misconception_label", "错误携带误解标签"),
            ("remediation_hint", "错误携带补救提示"),
        ],
    )
    def test_correct_option_carrying_misconception_field_raises(self, bad_field, bad_value):
        options = _valid_options(answer="A")
        options[0][bad_field] = bad_value
        with pytest.raises(ValidationError):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options))

    @pytest.mark.parametrize(
        "missing_field",
        ["misconception_type", "misconception_label", "remediation_hint"],
    )
    def test_distractor_missing_misconception_field_raises(self, missing_field):
        options = _valid_options(answer="A")
        del options[1][missing_field]
        with pytest.raises(ValidationError):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options))

    def test_distractor_blank_label_or_hint_raises(self):
        options = _valid_options(answer="A")
        options[2]["misconception_label"] = "   "
        with pytest.raises(ValidationError):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options))

    @pytest.mark.parametrize(
        "forbidden_key,forbidden_val",
        [
            ("start_seconds", 12.5),
            ("end_seconds", 45.0),
            ("evidence_quote", "伪造的逐字引文"),
            ("node_id", "node_1"),
            ("evidence_segment_ids", [0, 1]),
        ],
    )
    def test_model_forbids_server_owned_timestamp_and_quote_fields(
        self, forbidden_key, forbidden_val
    ):
        payload = _valid_draft_payload(**{forbidden_key: forbidden_val})
        with pytest.raises(ValidationError):
            DraftBloomQuestion.model_validate(payload)

    @pytest.mark.parametrize("bad_window_id", [-1, True, 1.5, "0"])
    def test_invalid_source_window_id_type_or_negative_raises(self, bad_window_id):
        with pytest.raises(ValidationError):
            DraftBloomQuestion.model_validate(
                _valid_draft_payload(source_window_id=bad_window_id)
            )

    def test_duplicate_option_contents_raises(self):
        options = _valid_options(
            distractor_texts=(
                "反向传播通过链式法则计算梯度",
                "梯度下降通过随机采样跳过求导",
                "损失函数只在测试集上计算梯度",
            )
        )
        with pytest.raises(ValidationError):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options))


class TestSurfaceCueLengthGuardSlice2:
    def test_correct_option_exceeding_2_8x_shortest_option_raises(self):
        # 最短选项长度 = 5，2.8 * 5 = 14.0；正确选项长度 = 15 (> 14.0) 应被拒绝
        options = _valid_options(
            answer="A",
            correct_text="一二三四五六七八九十一二三四五",
            distractor_texts=("一二三四五", "六七八九十甲乙", "丙丁戊己庚辛"),
        )
        with pytest.raises(ValidationError, match="2.8"):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options))

    def test_correct_option_at_exact_2_8x_boundary_passes(self):
        # 最短选项长度 = 5，2.8 * 5 = 14.0；正确选项长度 = 14 (== 14.0) 应允许通过
        options = _valid_options(
            answer="A",
            correct_text="一二三四五六七八九十一二三四",
            distractor_texts=("一二三四五", "六七八九十甲乙", "丙丁戊己庚辛"),
        )
        draft = DraftBloomQuestion.model_validate(_valid_draft_payload(options=options))
        assert draft.answer == "A"

    def test_length_ratio_uses_stripped_content_not_whitespace_padding(self):
        # 干扰项加空格填充到很长但 strip 后只有 5 字，不能绕过 2.8x 校验
        options = _valid_options(
            answer="A",
            correct_text="一二三四五六七八九十一二三四五",
            distractor_texts=(
                "   一二三四五   ",
                "六七八九十甲乙丙丁",
                "戊己庚辛壬癸甲乙丙",
            ),
        )
        with pytest.raises(ValidationError, match="2.8"):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options))


def _make_sample_artifact() -> VideoArtifact:
    segments = [
        Segment(start=0.0, end=15.0, text="第一段讲解神经网络的前向传播过程，输入乘以权重并加上偏置。"),
        Segment(start=15.0, end=32.0, text="随后通过激活函数引入非线性表达能力，得到预测输出。"),
        Segment(start=60.0, end=82.0, text="第二章介绍反向传播，利用链式法则从输出层逐层回传损失梯度。"),
        Segment(start=82.0, end=105.0, text="若省略学习率调度或梯度裁剪，深层网络容易出现梯度爆炸。"),
        Segment(start=120.0, end=148.0, text="第三章演示在卷积层后接入批归一化以稳定分布并加速收敛。"),
        Segment(start=180.0, end=210.0, text="第四章对比过拟合与欠拟合现象，分析正则化与数据增强的权衡。"),
    ]
    chapters = [
        Chapter(title="前向传播基础", start=0.0, summary="线性变换与激活函数"),
        Chapter(title="反向传播与梯度", start=60.0, summary="链式法则与梯度稳定性"),
        Chapter(title="批归一化实践", start=120.0, summary="分布稳定与收敛加速"),
        Chapter(title="泛化与正则化分析", start=180.0, summary="过拟合与欠拟合权衡"),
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
        label="深度学习核心原理",
        type="root",
        summary="课程总览",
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
            title="深度学习核心原理",
            duration=240.0,
        ),
        transcript=Transcript(
            full_text="\n".join(s.text for s in segments),
            segments=segments,
        ),
        chapters=chapters,
        summary=StructuredSummary(
            title="深度学习核心原理",
            overview="系统讲解前向传播、反向传播、批归一化与正则化。",
            key_points=["前向传播", "反向传播", "批归一化", "正则化"],
        ),
        knowledge_note="完整课程笔记内容",
        mindmap=MindMap(version=1, title="深度学习核心原理", root="root", nodes=[root]),
        compiler=None,
        content_sha256="b" * 64,
        artifact_sha256="c" * 64,
    )


class TestDeterministicGroundingSlice3:
    def test_extract_source_windows_matches_chapter_boundaries(self):
        artifact = _make_sample_artifact()
        windows = extract_source_windows(artifact)
        assert len(windows) == 4
        assert all(isinstance(w, SourceWindow) for w in windows)
        assert [w.id for w in windows] == [0, 1, 2, 3]
        assert windows[0].node_id == "ch_0"
        assert windows[0].evidence_segment_ids == [0, 1]
        assert windows[0].start_seconds == 0.0
        assert windows[0].end_seconds == 32.0
        assert windows[0].start_ms == 0
        assert windows[0].end_ms == 32000
        assert windows[1].node_id == "ch_1"
        assert windows[1].start_seconds == 60.0
        assert windows[1].end_seconds == 105.0

    def test_ground_draft_question_deterministically_fills_timestamps_and_verbatim_quote(self):
        artifact = _make_sample_artifact()
        windows = extract_source_windows(artifact)
        draft = DraftBloomQuestion.model_validate(_valid_draft_payload(source_window_id=1))

        grounded = ground_draft_question(draft, windows, artifact)
        assert isinstance(grounded, GroundedBloomQuestion)
        assert grounded.source_window_id == 1
        assert grounded.node_id == "ch_1"
        assert grounded.evidence_segment_ids == [2, 3]
        assert grounded.start_seconds == 60.0
        assert grounded.end_seconds == 105.0
        assert grounded.start_ms == 60000
        assert grounded.end_ms == 105000
        expected_quote = "\n".join(
            artifact.transcript.segments[i].text for i in (2, 3)
        )
        assert grounded.evidence_quote == expected_quote

    def test_ground_draft_question_rejects_out_of_range_window_id_with_validation_error(self):
        artifact = _make_sample_artifact()
        windows = extract_source_windows(artifact)
        draft = DraftBloomQuestion.model_validate(_valid_draft_payload(source_window_id=99))

        with pytest.raises(ValidationError, match="source_window_id"):
            ground_draft_question(draft, windows, artifact)


class TestBloomSlotPlanningSlice4:
    def test_plan_bloom_slots_four_questions_covers_all_four_tiers(self):
        artifact = _make_sample_artifact()
        windows = extract_source_windows(artifact)
        slots = plan_bloom_slots(windows, total_count=4)
        assert len(slots) == 4
        assert all(isinstance(s, BloomSlot) for s in slots)
        assert {s.bloom_level for s in slots} == {
            BloomLevel.REMEMBER,
            BloomLevel.UNDERSTAND,
            BloomLevel.APPLY,
            BloomLevel.ANALYZE,
        }
        assert [s.suggested_window_id for s in slots] == [0, 1, 2, 3]

    def test_plan_bloom_slots_twenty_questions_matches_25_30_25_20_ratio(self):
        artifact = _make_sample_artifact()
        windows = extract_source_windows(artifact)
        slots = plan_bloom_slots(windows, total_count=20)
        counts = {
            lvl: sum(1 for s in slots if s.bloom_level == lvl)
            for lvl in BloomLevel
        }
        assert counts == {
            BloomLevel.REMEMBER: 5,
            BloomLevel.UNDERSTAND: 6,
            BloomLevel.APPLY: 5,
            BloomLevel.ANALYZE: 4,
        }
        assert all(0 <= s.suggested_window_id < len(windows) for s in slots)

    def test_plan_bloom_slots_rejects_empty_windows_or_non_positive_count(self):
        artifact = _make_sample_artifact()
        windows = extract_source_windows(artifact)
        with pytest.raises(ValueError):
            plan_bloom_slots([], total_count=4)
        with pytest.raises(ValueError):
            plan_bloom_slots(windows, total_count=0)


def _four_tier_batch_payload() -> dict:
    return {
        "questions": [
            _valid_draft_payload(
                bloom_level=BloomLevel.REMEMBER.value,
                stem="前向传播阶段输入特征需要经过哪两步基本线性运算？",
                source_window_id=0,
            ),
            _valid_draft_payload(
                bloom_level=BloomLevel.UNDERSTAND.value,
                stem="为什么反向传播中必须依托链式法则逐层计算梯度？",
                source_window_id=1,
            ),
            _valid_draft_payload(
                bloom_level=BloomLevel.APPLY.value,
                stem="在卷积层后接入批归一化时，该操作最直接改善什么训练问题？",
                source_window_id=2,
            ),
            _valid_draft_payload(
                bloom_level=BloomLevel.ANALYZE.value,
                stem="对比过拟合与欠拟合时，同时增加正则化与数据增强的权衡核心是什么？",
                source_window_id=3,
            ),
        ]
    }


class TestGenerateBloomDraftsSlice5:
    @pytest.mark.asyncio
    async def test_generate_bloom_drafts_end_to_end_with_function_model(self):
        artifact = _make_sample_artifact()

        def _fake_model(messages, info: AgentInfo) -> ModelResponse:
            tool_name = info.output_tools[0].name
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args=_four_tier_batch_payload())]
            )

        result = await generate_bloom_drafts(
            artifact,
            model=FunctionModel(_fake_model),
            count=4,
        )
        assert isinstance(result, BloomGenerationResult)
        assert len(result.questions) == 4
        assert result.rejected == []
        assert result.window_count == 4
        assert {q.bloom_level for q in result.questions} == {
            BloomLevel.REMEMBER,
            BloomLevel.UNDERSTAND,
            BloomLevel.APPLY,
            BloomLevel.ANALYZE,
        }
        # 验证服务端 100% 确定性回填时间与逐字引文
        windows = extract_source_windows(artifact)
        for q in result.questions:
            win = windows[q.source_window_id]
            assert q.node_id == win.node_id
            assert q.start_seconds == win.start_seconds
            assert q.end_seconds == win.end_seconds
            assert q.evidence_quote == win.text

    @pytest.mark.asyncio
    async def test_generate_bloom_drafts_retries_and_recovers_from_invalid_window_id(self):
        artifact = _make_sample_artifact()
        calls = {"n": 0}

        def _flaky_model(messages, info: AgentInfo) -> ModelResponse:
            calls["n"] += 1
            tool_name = info.output_tools[0].name
            payload = _four_tier_batch_payload()
            if calls["n"] == 1:
                # 首次返回越界 window_id，触发 output_validator 的 ModelRetry
                payload["questions"][0]["source_window_id"] = 999
            return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=payload)])

        result = await generate_bloom_drafts(
            artifact,
            model=FunctionModel(_flaky_model),
            count=4,
            retries=2,
        )
        assert calls["n"] == 2
        assert len(result.questions) == 4
        assert all(0 <= q.source_window_id < 4 for q in result.questions)

    @pytest.mark.asyncio
    async def test_generate_bloom_drafts_raises_when_model_persists_out_of_range_window(self):
        artifact = _make_sample_artifact()

        def _bad_model(messages, info: AgentInfo) -> ModelResponse:
            tool_name = info.output_tools[0].name
            payload = _four_tier_batch_payload()
            payload["questions"][0]["source_window_id"] = 42
            return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=payload)])

        with pytest.raises(UnexpectedModelBehavior):
            await generate_bloom_drafts(
                artifact,
                model=FunctionModel(_bad_model),
                count=4,
                retries=1,
            )

    @pytest.mark.asyncio
    async def test_generate_bloom_drafts_supports_t09_verifier_seam(self):
        artifact = _make_sample_artifact()

        def _fake_model(messages, info: AgentInfo) -> ModelResponse:
            tool_name = info.output_tools[0].name
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args=_four_tier_batch_payload())]
            )

        class _StubT09Verifier:
            async def verify(
                self, question: GroundedBloomQuestion, art: VideoArtifact
            ) -> VerificationOutcome:
                if question.bloom_level == BloomLevel.ANALYZE:
                    return VerificationOutcome(
                        passed=False,
                        stage="blind_solver",
                        reason="context_free_shortcut_detected",
                        scores={"alignment": 0.4},
                    )
                return VerificationOutcome(
                    passed=True,
                    stage="critic",
                    scores={"alignment": 0.95},
                )

        result = await generate_bloom_drafts(
            artifact,
            model=FunctionModel(_fake_model),
            count=4,
            verifier=_StubT09Verifier(),
        )
        assert len(result.questions) == 3
        assert len(result.rejected) == 1
        assert result.rejected[0]["stage"] == "blind_solver"
        assert result.rejected[0]["reason"] == "context_free_shortcut_detected"


class TestBloomMigrationDDLSlice6:
    def test_migration_sql_defines_four_additive_idempotent_tables(self):
        sql_path = (
            Path(__file__).resolve().parents[3]
            / "deploy"
            / "migrations"
            / "001_bloom_meta.sql"
        )
        assert sql_path.exists(), f"Missing migration file: {sql_path}"
        sql = sql_path.read_text(encoding="utf-8")
        sql_upper = sql.upper()
        assert "ALTER TABLE" not in sql_upper
        for table_name in (
            "question_bloom_meta",
            "quiz_attempt_diagnosis",
            "variant_question_pool",
            "exercise_generation_audit",
        ):
            assert f"CREATE TABLE IF NOT EXISTS `{table_name}`" in sql
        assert "utf8mb4_0900_ai_ci" in sql


class TestAdversarialHardening:
    def test_internal_spaces_and_zero_width_cannot_bypass_length_guard(self):
        options_spaces = _valid_options(
            answer="A",
            correct_text="一二三四五六七八九十一二三四五",
            distractor_texts=("一    二    三    四    五", "六七八九十甲乙", "丙丁戊己庚辛"),
        )
        with pytest.raises(ValidationError, match="2.8"):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options_spaces))

        options_zwsp = _valid_options(
            answer="A",
            correct_text="一二三四五六七八九十一二三四五",
            distractor_texts=("一二三四五" + "\u200b" * 10, "六七八九十甲乙", "丙丁戊己庚辛"),
        )
        with pytest.raises(ValidationError, match="2.8"):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options_zwsp))

    def test_zero_width_misconception_label_and_option_extra_fields_are_blocked(self):
        options = _valid_options(answer="A")
        options[1]["misconception_label"] = "\u200b\u200b"
        with pytest.raises(ValidationError):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options))

        options_extra = _valid_options(answer="A")
        options_extra[0]["start_seconds"] = 1.0
        with pytest.raises(ValidationError):
            DraftBloomQuestion.model_validate(_valid_draft_payload(options=options_extra))

    @pytest.mark.asyncio
    async def test_generate_bloom_drafts_enforces_exact_tier_counts_and_batch_limit(self):
        artifact = _make_sample_artifact()

        with pytest.raises(ValueError, match="20"):
            await generate_bloom_drafts(artifact, count=21)

        # count=8 规划配额为 remember=2, understand=2, apply=2, analyze=2
        # 恶意模型返回 remember=5 + 其余各1（覆盖4层但配额严重偏斜），应被拒绝
        def _skewed_model(messages, info: AgentInfo) -> ModelResponse:
            tool_name = info.output_tools[0].name
            levels = [
                BloomLevel.REMEMBER.value,
                BloomLevel.REMEMBER.value,
                BloomLevel.REMEMBER.value,
                BloomLevel.REMEMBER.value,
                BloomLevel.REMEMBER.value,
                BloomLevel.UNDERSTAND.value,
                BloomLevel.APPLY.value,
                BloomLevel.ANALYZE.value,
            ]
            payload = {
                "questions": [
                    _valid_draft_payload(
                        bloom_level=lvl,
                        stem=f"第 {idx + 1} 道不同题干内容用于测试配额校验？",
                        source_window_id=idx % 4,
                    )
                    for idx, lvl in enumerate(levels)
                ]
            }
            return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=payload)])

        with pytest.raises(UnexpectedModelBehavior):
            await generate_bloom_drafts(
                artifact,
                model=FunctionModel(_skewed_model),
                count=8,
                retries=1,
            )
