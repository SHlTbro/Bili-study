"""O(1) misconception diagnosis, variant question pool, and learner practice services (T10)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import random
import re
import time
from typing import Any, Literal, Protocol, runtime_checkable
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_ai import Agent

from app.common.exceptions import AppException
from app.core.providers import ModelTier, build_pydantic_ai_model
from app.database import transaction
from .bloom_schemas import (
    BloomLevel,
    DisplayedOption,
    MAX_CORRECT_TO_SHORTEST_RATIO,
    MisconceptionType,
    SOLVER_CONFIDENCE_MIN,
    SolverAnswer,
    SolverRequest,
    SourceWindow,
    _MAX_RATIO_SCALED,
    _RATIO_SCALE,
    _visible_compact_text,
)
from .exercise_pipeline import BlindSolver, PydanticAiBlindSolver

try:
    import jieba  # type: ignore[import-untyped]

    jieba.setLogLevel(logging.WARNING)
except ImportError:  # pragma: no cover
    jieba = None

_logger = logging.getLogger(__name__)

VARIANT_MAX_JACCARD = 0.45
VARIANT_GEN_TIMEOUT_SEC = 35.0
_TOKEN_KEEP_RE = re.compile(r"[\u4e00-\u9fff]+|[a-z0-9]+")


# =====================================================================
# Pure domain helpers (O(1) lookup & Jaccard deduplication)
# =====================================================================


def _normalize_for_jaccard(text: str) -> str:
    """Keep CJK characters and ASCII alphanumerics NFKC-normalized and lowercased without punctuation/spaces."""
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    return "".join(_TOKEN_KEEP_RE.findall(normalized))


def _word_tokens(text: str) -> set[str]:
    cleaned = _normalize_for_jaccard(text)
    if not cleaned:
        return set()
    if jieba is not None:
        return {tok for tok in jieba.cut(cleaned) if tok}
    return {tok for tok in _TOKEN_KEEP_RE.findall(cleaned) if tok}


def _char_bigrams(text: str) -> set[str]:
    cleaned = _normalize_for_jaccard(text)
    if not cleaned:
        return set()
    if len(cleaned) == 1:
        return {cleaned}
    return {cleaned[i : i + 2] for i in range(len(cleaned) - 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_stem_jaccard(stem_a: str, stem_b: str) -> float:
    """Compute max(word-level, char-2gram) Jaccard similarity to block near-copy variants."""
    norm_a = _normalize_for_jaccard(stem_a)
    norm_b = _normalize_for_jaccard(stem_b)
    if not norm_a or not norm_b:
        return 0.0
    if norm_a == norm_b:
        return 1.0
    word_sim = _jaccard(_word_tokens(stem_a), _word_tokens(stem_b))
    bigram_sim = _jaccard(_char_bigrams(stem_a), _char_bigrams(stem_b))
    return max(word_sim, bigram_sim)


def resolve_distractor_misconception(
    distractor_map: dict[str, Any] | None,
    selected_option: str,
    answer_option: str,
) -> tuple[bool, MisconceptionType | None, str | None, str | None]:
    """O(1) dict lookup returning (is_correct, misconception_type, label, hint)."""
    sel = (selected_option or "").strip().upper()
    ans = (answer_option or "").strip().upper()
    if sel == ans:
        return True, None, None, None

    entry = (distractor_map or {}).get(sel)
    if not isinstance(entry, dict):
        return False, None, None, None

    raw_type = entry.get("misconception_type")
    m_type: MisconceptionType | None = None
    if raw_type is not None:
        try:
            m_type = MisconceptionType(str(raw_type))
        except ValueError:
            m_type = None

    raw_label = entry.get("misconception_label")
    raw_hint = entry.get("remediation_hint")
    label = str(raw_label).strip() if raw_label else None
    hint = str(raw_hint).strip() if raw_hint else None
    return False, m_type, label, hint


# =====================================================================
# Schemas & Boundary Protocols
# =====================================================================


class BloomQuestionOption(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(pattern=r"^[ABCD]$")
    content: str = Field(min_length=1, max_length=250)


class VideoJumpAnchor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    video_id: int = Field(gt=0)
    session_id: int | None = None
    series_id: int | None = None
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    start_seconds: float = Field(ge=0.0)
    evidence_quote: str


class BloomQuestionItem(BaseModel):
    """Learner-facing V2 question payload; never exposes answer, analysis, or misconceptions."""

    model_config = ConfigDict(extra="forbid")

    question_id: int = Field(gt=0)
    video_id: int = Field(gt=0)
    session_id: int | None = None
    series_id: int | None = None
    bloom_level: BloomLevel
    stem: str
    options: list[BloomQuestionOption] = Field(min_length=4, max_length=4)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    start_seconds: float = Field(ge=0.0)
    review_status: str


class BloomQuestionListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[BloomQuestionItem]
    total: int = Field(ge=0)
    page: int = Field(ge=1)
    page_size: int = Field(ge=1)


class BloomAttemptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: int = Field(gt=0)
    selected_option: Literal["A", "B", "C", "D"]


class BloomAttemptDiagnosisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diagnosis_id: int = Field(gt=0)
    question_id: int = Field(gt=0)
    selected_option: Literal["A", "B", "C", "D"]
    is_correct: bool
    correct_option: Literal["A", "B", "C", "D"]
    analysis_text: str
    misconception_type: MisconceptionType | None = None
    misconception_label: str | None = None
    remediation_hint: str | None = None
    video_jump: VideoJumpAnchor
    remediation_path: list[dict[str, Any]] | None = None
    added_to_wrong_book: bool = False
    latency_ms: float = Field(ge=0.0)


class VariantDraft(BaseModel):
    """Structured LLM output for a single isomorphic variant question."""

    model_config = ConfigDict(extra="forbid")

    stem: str = Field(min_length=8, max_length=800)
    options: list[DisplayedOption] = Field(min_length=4, max_length=4)
    answer: Literal["A", "B", "C", "D"]
    analysis: str = Field(min_length=8, max_length=1000)

    @model_validator(mode="after")
    def _validate_invariants(self) -> "VariantDraft":
        if not _visible_compact_text(self.stem):
            raise ValueError("Variant stem must not be blank")
        if not _visible_compact_text(self.analysis):
            raise ValueError("Variant analysis must not be blank")

        labels = {opt.label for opt in self.options}
        contents = {_visible_compact_text(opt.content) for opt in self.options}
        if labels != {"A", "B", "C", "D"} or len(contents) != 4:
            raise ValueError("Four distinct A/B/C/D options are required")

        lengths = {opt.label: len(_visible_compact_text(opt.content)) for opt in self.options}
        shortest = min(lengths.values())
        correct_len = lengths[self.answer]
        if correct_len * _RATIO_SCALE > shortest * _MAX_RATIO_SCALED:
            raise ValueError(
                f"Correct option length ({correct_len}) exceeds {MAX_CORRECT_TO_SHORTEST_RATIO}x shortest ({shortest})"
            )
        return self


@dataclass(frozen=True)
class VariantGenerationRequest:
    base_stem: str
    bloom_level: BloomLevel
    target_misconception: MisconceptionType
    misconception_label: str | None
    window: SourceWindow


@dataclass(frozen=True)
class VariantVerificationResult:
    accepted: bool
    draft: VariantDraft | None = None
    jaccard_similarity: float | None = None
    reject_reason: str | None = None


@runtime_checkable
class VariantGenerator(Protocol):
    """LLM boundary for generating a fresh isomorphic variant question."""

    async def generate(self, req: VariantGenerationRequest) -> VariantDraft: ...


class VariantQuestionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    variant_id: int = Field(gt=0)
    base_question_id: int = Field(gt=0)
    target_misconception_type: MisconceptionType
    bloom_level: BloomLevel
    stem: str
    options: list[BloomQuestionOption] = Field(min_length=4, max_length=4)
    video_jump: VideoJumpAnchor


class BackupQuestionPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_id: int = Field(gt=0)
    custom_code: str | None = None
    is_v2: bool = False
    bloom_level: BloomLevel | None = None
    stem: str
    options: list[BloomQuestionOption] = Field(min_length=4, max_length=4)
    video_jump: VideoJumpAnchor | None = None


class VariantResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    diagnosis_id: int = Field(gt=0)
    from_pool: bool
    fallback: bool = False
    fallback_reason: str | None = None
    jaccard_similarity: float | None = None
    latency_ms: float = Field(ge=0.0)
    variant: VariantQuestionPayload | None = None
    backup_question: BackupQuestionPayload | None = None


class VariantAttemptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selected_option: Literal["A", "B", "C", "D"]
    diagnosis_id: int | None = Field(default=None, gt=0)


class VariantAttemptResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt_id: int = Field(gt=0)
    variant_id: int = Field(gt=0)
    selected_option: Literal["A", "B", "C", "D"]
    is_correct: bool
    correct_option: Literal["A", "B", "C", "D"]
    analysis_text: str


@dataclass
class VariantAgents:
    generator: VariantGenerator
    solver: BlindSolver
    timeout_sec: float = VARIANT_GEN_TIMEOUT_SEC


class PydanticAiVariantGenerator:
    """PydanticAI adapter generating isomorphic variant drafts on ModelTier.STRONG."""

    _SYSTEM_PROMPT = (
        "你是严谨的高校课程命题专家，需围绕学生刚才暴露出的具体知识误解，结合原视频字幕片段生成一道同构变式单选题。"
        "要求：\n"
        "1. 保持相同布鲁姆认知层级与核心考察机制，但必须更换具体场景、数据或提问角度，严禁复读或微调原题干。\n"
        "2. 必须包含一个直击目标误解类型的典型干扰项，四项 A/B/C/D 选项长度均衡（正确选项不超过最短项的 2.8 倍）。\n"
        "3. 仅依据提供的视频字幕材料出题，不得编造超出材料的概念。"
    )

    def __init__(self, model: Any | None = None, *, retries: int = 1) -> None:
        self._model = model
        self.retries = retries

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = build_pydantic_ai_model(ModelTier.STRONG)
        return self._model

    async def generate(self, req: VariantGenerationRequest) -> VariantDraft:
        agent: Agent[None, VariantDraft] = Agent(
            model=self._get_model(),
            output_type=VariantDraft,
            system_prompt=self._SYSTEM_PROMPT,
            retries=self.retries,
        )
        payload = {
            "bloom_level": req.bloom_level.value,
            "target_misconception_type": req.target_misconception.value,
            "target_misconception_label": req.misconception_label or req.target_misconception.value,
            "original_stem_to_avoid_copying": req.base_stem,
            "source_material": req.window.text,
            "chapter_title": req.window.chapter_title,
        }
        prompt = (
            "请基于以下材料与学生错因，生成 1 道全新的同构变式单选题（不可复用原题干句式）：\n"
            f"{json.dumps(payload, ensure_ascii=False)}"
        )
        result = await agent.run(prompt)
        return result.output


class _LazyBlindSolver:
    """Defer LLM client construction until an actual pool miss triggers solver verification."""

    def __init__(self) -> None:
        self._inner: PydanticAiBlindSolver | None = None

    async def solve(self, req: SolverRequest) -> SolverAnswer:
        if self._inner is None:
            self._inner = PydanticAiBlindSolver()
        return await self._inner.solve(req)


def get_variant_agents() -> VariantAgents:
    """Default dependency factory for variant generation and single-pass Blind Solver."""
    return VariantAgents(
        generator=PydanticAiVariantGenerator(),
        solver=_LazyBlindSolver(),
        timeout_sec=VARIANT_GEN_TIMEOUT_SEC,
    )


async def _check_variant_with_solver(
    draft: VariantDraft,
    *,
    material: str,
    solver: BlindSolver,
    rng: random.Random,
) -> bool:
    order = list("ABCD")
    rng.shuffle(order)
    opt_by_label = {opt.label: opt.content for opt in draft.options}
    displayed = [
        DisplayedOption(label=disp_lbl, content=opt_by_label[orig_lbl])
        for disp_lbl, orig_lbl in zip("ABCD", order)
    ]
    req = SolverRequest(stem=draft.stem, options=displayed, material=material)
    ans = await solver.solve(req)
    if not isinstance(ans, SolverAnswer):
        ans = SolverAnswer.model_validate(ans)
    if ans.predicted_label not in ("A", "B", "C", "D"):
        return False
    predicted_original = order["ABCD".index(ans.predicted_label)]
    return predicted_original == draft.answer and float(ans.confidence) >= SOLVER_CONFIDENCE_MIN


async def generate_verified_variant(
    *,
    base_stem: str,
    bloom_level: BloomLevel,
    target_misconception: MisconceptionType,
    misconception_label: str | None,
    window: SourceWindow,
    generator: VariantGenerator,
    solver: BlindSolver,
    rng: random.Random,
    timeout_sec: float = VARIANT_GEN_TIMEOUT_SEC,
) -> VariantVerificationResult:
    """Generate one variant draft, enforce Jaccard < 0.45, and run 1-round Blind Solver check."""
    started = time.monotonic()
    try:
        draft = await asyncio.wait_for(
            generator.generate(
                VariantGenerationRequest(
                    base_stem=base_stem,
                    bloom_level=bloom_level,
                    target_misconception=target_misconception,
                    misconception_label=misconception_label,
                    window=window,
                )
            ),
            timeout=timeout_sec,
        )
        if not isinstance(draft, VariantDraft):
            draft = VariantDraft.model_validate(draft)
    except asyncio.TimeoutError:
        return VariantVerificationResult(accepted=False, reject_reason="timeout")
    except Exception as exc:
        _logger.warning("Variant generation failed: %s: %s", type(exc).__name__, exc)
        return VariantVerificationResult(accepted=False, reject_reason="generation_error")

    sim = compute_stem_jaccard(base_stem, draft.stem)
    if sim >= VARIANT_MAX_JACCARD:
        return VariantVerificationResult(
            accepted=False,
            draft=None,
            jaccard_similarity=round(sim, 4),
            reject_reason="jaccard_too_high",
        )

    elapsed = time.monotonic() - started
    remaining = max(0.05, timeout_sec - elapsed)
    try:
        passed = await asyncio.wait_for(
            _check_variant_with_solver(draft, material=window.text, solver=solver, rng=rng),
            timeout=remaining,
        )
    except asyncio.TimeoutError:
        return VariantVerificationResult(
            accepted=False,
            jaccard_similarity=round(sim, 4),
            reject_reason="timeout",
        )
    except Exception as exc:
        _logger.warning("Variant blind solver failed: %s: %s", type(exc).__name__, exc)
        return VariantVerificationResult(
            accepted=False,
            jaccard_similarity=round(sim, 4),
            reject_reason="blind_solver_error",
        )

    if not passed:
        return VariantVerificationResult(
            accepted=False,
            jaccard_similarity=round(sim, 4),
            reject_reason="blind_solver_failed",
        )

    return VariantVerificationResult(
        accepted=True,
        draft=draft,
        jaccard_similarity=round(sim, 4),
        reject_reason=None,
    )


# =====================================================================
# Database-backed O(1) Diagnosis & Published V2 Question Queries
# =====================================================================

_ENROLL_SCOPE_CLAUSE = (
    "(qp.course_id IS NULL OR EXISTS ("
    "  SELECT 1 FROM student_cohort_rel scr "
    "  JOIN series_cohort_course ccc_acc ON ccc_acc.cohort_id = scr.cohort_id "
    "  WHERE scr.user_id = %s AND scr.enroll_status = 'active' AND ccc_acc.id = qp.course_id"
    "))"
)

_PUBLISHED_V2_ACCESS_FILTER = (
    "q.yn = 1 "
    "AND EXISTS (SELECT 1 FROM question_bank qb_acc WHERE qb_acc.id = q.bank_id AND qb_acc.yn = 1) "
    "AND qp.review_status = 'PUBLISHED' "
    "AND m.review_status = 'teacher_approved' "
    f"AND {_ENROLL_SCOPE_CLAUSE}"
)

_VIDEO_COORD_JOINS = (
    "LEFT JOIN session_video sv ON sv.id = m.video_id "
    "LEFT JOIN session_asset sa ON sa.id = sv.asset_id "
    "LEFT JOIN series_cohort_session scs ON scs.id = sa.session_id "
    "LEFT JOIN series_cohort_course ccc_vid ON ccc_vid.id = scs.series_cohort_course_id "
    "LEFT JOIN series_cohort sc_vid ON sc_vid.id = ccc_vid.cohort_id "
)


def _parse_json_field(raw: Any) -> Any:
    if raw is None or not isinstance(raw, (str, bytes, bytearray)):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    return json.loads(raw)


def _rows_to_dicts(cur: Any, rows: Any) -> list[dict[str, Any]]:
    if cur.description is None or not rows:
        return []
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in rows]


async def _fresh_fetch_one(sql: str, args: tuple[Any, ...] | None = None) -> dict[str, Any] | None:
    """Read a single row on a freshly rolled-back primary connection to avoid stale REPEATABLE READ snapshots."""
    async with transaction() as (conn, cur):
        await conn.rollback()
        await cur.execute(sql, args or ())
        row = await cur.fetchone()
        if row is None or cur.description is None:
            return None
        cols = [d[0] for d in cur.description]
        return dict(zip(cols, row))


async def _fresh_fetch_all(sql: str, args: tuple[Any, ...] | None = None) -> list[dict[str, Any]]:
    """Read multiple rows on a freshly rolled-back primary connection to avoid stale REPEATABLE READ snapshots."""
    async with transaction() as (conn, cur):
        await conn.rollback()
        await cur.execute(sql, args or ())
        return _rows_to_dicts(cur, await cur.fetchall())


def _normalize_options(raw_opts: Any) -> list[BloomQuestionOption]:
    parsed = _parse_json_field(raw_opts) or []
    result: list[BloomQuestionOption] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or item.get("key") or "").strip().upper()
        content = str(item.get("content") or item.get("text") or "").strip()
        if label in ("A", "B", "C", "D") and content:
            result.append(BloomQuestionOption(label=label, content=content[:250]))
    return result


async def list_bloom_questions(
    user_id: int,
    *,
    bloom_level: BloomLevel | None = None,
    video_id: int | None = None,
    page: int = 1,
    page_size: int = 20,
) -> BloomQuestionListResponse:
    """List learner-accessible V2 Bloom questions gated by PUBLISHED + teacher_approved."""
    where_clauses = [_PUBLISHED_V2_ACCESS_FILTER]
    args: list[Any] = [int(user_id)]
    if bloom_level is not None:
        where_clauses.append("m.bloom_level = %s")
        args.append(bloom_level.value)
    if video_id is not None:
        where_clauses.append("m.video_id = %s")
        args.append(int(video_id))

    where_sql = " AND ".join(where_clauses)
    count_row = await _fresh_fetch_one(
        "SELECT COUNT(*) AS total "
        "FROM question q "
        "JOIN quiz_question_publication qp ON qp.question_id = q.id "
        "JOIN question_bloom_meta m ON m.question_id = q.id "
        f"WHERE {where_sql}",
        tuple(args),
    )
    total = int((count_row or {}).get("total") or 0)
    offset = max(0, (page - 1) * page_size)
    rows = await _fresh_fetch_all(
        "SELECT q.id AS question_id, q.stem, q.options_json, "
        "m.video_id, m.bloom_level, m.start_ms, m.end_ms, m.review_status, "
        "sa.session_id, sc_vid.series_id "
        "FROM question q "
        "JOIN quiz_question_publication qp ON qp.question_id = q.id "
        "JOIN question_bloom_meta m ON m.question_id = q.id "
        + _VIDEO_COORD_JOINS
        + f"WHERE {where_sql} "
        "ORDER BY q.id DESC LIMIT %s OFFSET %s",
        tuple([*args, int(page_size), int(offset)]),
    )

    items: list[BloomQuestionItem] = []
    for r in rows:
        opts = _normalize_options(r.get("options_json"))
        if len(opts) != 4:
            continue
        start_ms = int(r["start_ms"])
        items.append(
            BloomQuestionItem(
                question_id=int(r["question_id"]),
                video_id=int(r["video_id"]),
                session_id=int(r["session_id"]) if r.get("session_id") is not None else None,
                series_id=int(r["series_id"]) if r.get("series_id") is not None else None,
                bloom_level=BloomLevel(str(r["bloom_level"])),
                stem=str(r["stem"]),
                options=opts,
                start_ms=start_ms,
                end_ms=int(r["end_ms"]),
                start_seconds=round(start_ms / 1000.0, 2),
                review_status=str(r["review_status"]),
            )
        )

    return BloomQuestionListResponse(items=items, total=total, page=page, page_size=page_size)


async def _sync_mastery_and_remediation(
    *,
    user_id: int,
    series_id: int | None,
    question_id: int,
    bloom_level: str | None,
    is_correct: bool,
    event_type: Literal["quiz_attempt", "variant_attempt"],
    need_remediation: bool,
) -> list[dict[str, Any]] | None:
    """Update BKT+FSRS and build remediation path on exact kp_code match; degrade to None."""
    if series_id is None:
        return None
    try:
        kp_rows = await _fresh_fetch_all(
            "SELECT knowledge_code FROM quiz_question_kp WHERE question_id = %s",
            (int(question_id),),
        )
        codes = sorted({str(r["knowledge_code"]).strip() for r in kp_rows if r.get("knowledge_code")})
        if not codes:
            return None
        placeholders = ",".join(["%s"] * len(codes))
        matched = await _fresh_fetch_one(
            f"SELECT kp_code FROM kg_knowledge_point "
            f"WHERE series_id = %s AND kp_code IN ({placeholders}) "
            f"ORDER BY topo_level ASC, kp_code ASC LIMIT 1",
            (int(series_id), *codes),
        )
        if not matched or str(matched["kp_code"]) not in codes:
            return None
        kp_code = str(matched["kp_code"])

        from app.domains.review.mastery.router import (
            build_remediation_for_user,
            record_mastery_event,
        )
        from app.domains.review.mastery.schemas import MasteryEventRequest

        await record_mastery_event(
            user_id=int(user_id),
            req=MasteryEventRequest(
                series_id=int(series_id),
                kp_code=kp_code,
                event_type=event_type,
                is_correct=is_correct,
                hint_level=0,
                bloom_level=bloom_level,
            ),
            verify_kp_exists=False,
        )
        if not need_remediation:
            return None
        path = await build_remediation_for_user(
            user_id=int(user_id),
            series_id=int(series_id),
            kp_code=kp_code,
        )
        return [clip.model_dump(mode="json") for clip in path.clips] if path.clips else None
    except Exception as exc:  # noqa: BLE001
        _logger.warning("Mastery/remediation hook degraded (qid=%s): %s: %s", question_id, type(exc).__name__, exc)
        return None


async def submit_bloom_attempt(
    user_id: int,
    payload: BloomAttemptRequest,
) -> BloomAttemptDiagnosisResponse:
    """Grade a V2 question attempt and attribute distractor misconception in O(1) with 0 LLM calls."""
    t0 = time.perf_counter()
    row = await _fresh_fetch_one(
        "SELECT q.id AS question_id, q.question_code, q.answer_text, q.analysis_text, "
        "qp.subject_code, m.video_id, m.bloom_level, m.start_ms, m.end_ms, m.evidence_quote, "
        "m.distractor_misconceptions_json, sa.session_id, sc_vid.series_id "
        "FROM question q "
        "JOIN quiz_question_publication qp ON qp.question_id = q.id "
        "JOIN question_bloom_meta m ON m.question_id = q.id "
        + _VIDEO_COORD_JOINS
        + f"WHERE q.id = %s AND {_PUBLISHED_V2_ACCESS_FILTER} LIMIT 1",
        (int(payload.question_id), int(user_id)),
    )
    if not row:
        raise AppException("40440", "未找到可作答的已发布视频习题", http_status=404)

    answer_opt = str(row["answer_text"] or "").strip().upper()
    if answer_opt not in ("A", "B", "C", "D"):
        raise AppException("50000", "题目标准答案格式异常", http_status=500)

    misc_map = _parse_json_field(row.get("distractor_misconceptions_json")) or {}
    is_correct, m_type, m_label, hint = resolve_distractor_misconception(
        misc_map,
        payload.selected_option,
        answer_opt,
    )

    video_id = int(row["video_id"])
    start_ms = int(row["start_ms"])
    end_ms = int(row["end_ms"])
    custom_code = f"Q-{row['question_code']}"[:64]
    subject_code = str(row.get("subject_code") or "video_topics")[:32]
    answer_json = json.dumps(payload.selected_option, ensure_ascii=False)
    added_to_wrong_book = False

    async with transaction() as (_, cur):
        await cur.execute(
            "INSERT INTO quiz_attempt_diagnosis "
            "(user_id, question_id, video_id, selected_option, is_correct, "
            "misconception_type, misconception_label, remediation_hint, jump_start_ms, jump_end_ms) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (
                int(user_id),
                int(payload.question_id),
                video_id,
                payload.selected_option,
                1 if is_correct else 0,
                m_type.value if m_type else None,
                m_label,
                hint,
                start_ms,
                end_ms,
            ),
        )
        diagnosis_id = int(cur.lastrowid)

        if not is_correct:
            added_to_wrong_book = True
            await cur.execute(
                "INSERT INTO quiz_wrong_book (user_id, question_id, custom_question_code, subject_code, "
                "question_type, wrong_count, correct_count, master_threshold, status, next_review_at, "
                "last_wrong_answer_json, created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, 'SINGLE', 1, 0, 3, 'ACTIVE', DATE_ADD(NOW(), INTERVAL 6 HOUR), %s, NOW(), NOW()) "
                "ON DUPLICATE KEY UPDATE wrong_count = wrong_count + 1, "
                "correct_count = IF(correct_count > 0, correct_count - 1, 0), status = 'ACTIVE', "
                "next_review_at = DATE_ADD(NOW(), INTERVAL 6 HOUR), "
                "last_wrong_answer_json = %s, updated_at = NOW()",
                (int(user_id), int(payload.question_id), custom_code, subject_code, answer_json, answer_json),
            )
        else:
            await cur.execute(
                "SELECT id, correct_count, master_threshold FROM quiz_wrong_book "
                "WHERE user_id = %s AND custom_question_code = %s AND question_id <=> %s LIMIT 1 FOR UPDATE",
                (int(user_id), custom_code, int(payload.question_id)),
            )
            old_wrong = await cur.fetchone()
            if old_wrong:
                new_count = int(old_wrong[1]) + 1
                wb_status = "MASTERED" if new_count >= int(old_wrong[2]) else "ACTIVE"
                if wb_status == "MASTERED":
                    await cur.execute(
                        "UPDATE quiz_wrong_book SET correct_count=%s, status=%s, next_review_at=NULL, updated_at=NOW() WHERE id=%s",
                        (new_count, wb_status, int(old_wrong[0])),
                    )
                else:
                    await cur.execute(
                        "UPDATE quiz_wrong_book SET correct_count=%s, status=%s, "
                        "next_review_at=DATE_ADD(NOW(), INTERVAL 3 DAY), updated_at=NOW() WHERE id=%s",
                        (new_count, wb_status, int(old_wrong[0])),
                    )

    series_id_val = int(row["series_id"]) if row.get("series_id") is not None else None
    remediation_path = await _sync_mastery_and_remediation(
        user_id=int(user_id),
        series_id=series_id_val,
        question_id=int(payload.question_id),
        bloom_level=str(row["bloom_level"]) if row.get("bloom_level") else None,
        is_correct=is_correct,
        event_type="quiz_attempt",
        need_remediation=not is_correct,
    )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return BloomAttemptDiagnosisResponse(
        diagnosis_id=diagnosis_id,
        question_id=int(payload.question_id),
        selected_option=payload.selected_option,
        is_correct=is_correct,
        correct_option=answer_opt,  # type: ignore[arg-type]
        analysis_text=str(row.get("analysis_text") or ""),
        misconception_type=m_type,
        misconception_label=m_label,
        remediation_hint=hint,
        video_jump=VideoJumpAnchor(
            video_id=video_id,
            session_id=int(row["session_id"]) if row.get("session_id") is not None else None,
            series_id=series_id_val,
            start_ms=start_ms,
            end_ms=end_ms,
            start_seconds=round(start_ms / 1000.0, 2),
            evidence_quote=str(row.get("evidence_quote") or ""),
        ),
        remediation_path=remediation_path,
        added_to_wrong_book=added_to_wrong_book,
        latency_ms=latency_ms,
    )


async def _find_backup_question(
    user_id: int,
    *,
    base_question_id: int,
    video_id: int,
) -> BackupQuestionPayload | None:
    """Graceful degradation fallback: return an unattempted PUBLISHED question on same kp_code or video_id."""
    kp_rows = await _fresh_fetch_all(
        "SELECT knowledge_code FROM quiz_question_kp WHERE question_id = %s",
        (int(base_question_id),),
    )
    kp_codes = [str(r["knowledge_code"]) for r in kp_rows if r.get("knowledge_code")]

    select_cols = (
        "SELECT q.id AS question_id, q.question_code, q.stem, q.options_json, "
        "m.bloom_level, m.video_id, m.start_ms, m.end_ms, m.evidence_quote, "
        "sa.session_id, sc_vid.series_id "
        "FROM question q "
        "JOIN question_bank qb ON qb.id = q.bank_id AND qb.yn = 1 "
        "JOIN dim_question_type qt ON qt.id = q.question_type_id AND qt.type_code = 'single_choice' "
        "JOIN quiz_question_publication qp ON qp.question_id = q.id "
        "LEFT JOIN question_bloom_meta m ON m.question_id = q.id "
        + _VIDEO_COORD_JOINS
    )
    base_where = (
        "WHERE q.yn = 1 AND q.id <> %s AND qp.review_status = 'PUBLISHED' "
        "AND (m.review_status IS NULL OR m.review_status = 'teacher_approved') "
        f"AND {_ENROLL_SCOPE_CLAUSE} "
        "AND NOT EXISTS ("
        "  SELECT 1 FROM quiz_attempt_diagnosis qad "
        "  WHERE qad.user_id = %s AND qad.question_id = q.id"
        ") "
        "AND NOT EXISTS ("
        "  SELECT 1 FROM quiz_answer_session qas "
        "  WHERE qas.user_id = %s AND qas.question_id = q.id"
        ") "
    )

    candidate: dict[str, Any] | None = None
    if kp_codes:
        placeholders = ",".join(["%s"] * len(kp_codes))
        candidate = await _fresh_fetch_one(
            select_cols
            + base_where
            + f"AND EXISTS (SELECT 1 FROM quiz_question_kp k WHERE k.question_id = q.id AND k.knowledge_code IN ({placeholders})) "
            "ORDER BY (m.question_id IS NOT NULL) DESC, q.id ASC LIMIT 1",
            (int(base_question_id), int(user_id), int(user_id), int(user_id), *kp_codes),
        )

    if candidate is None:
        candidate = await _fresh_fetch_one(
            select_cols
            + base_where
            + "AND m.video_id = %s ORDER BY (m.question_id IS NOT NULL) DESC, q.id ASC LIMIT 1",
            (int(base_question_id), int(user_id), int(user_id), int(user_id), int(video_id)),
        )

    if candidate is None:
        return None

    opts = _normalize_options(candidate.get("options_json"))
    if len(opts) != 4:
        return None

    jump: VideoJumpAnchor | None = None
    if candidate.get("video_id") is not None and candidate.get("start_ms") is not None and candidate.get("end_ms") is not None:
        s_ms = int(candidate["start_ms"])
        e_ms = int(candidate["end_ms"])
        if e_ms > 0:
            jump = VideoJumpAnchor(
                video_id=int(candidate["video_id"]),
                session_id=int(candidate["session_id"]) if candidate.get("session_id") is not None else None,
                series_id=int(candidate["series_id"]) if candidate.get("series_id") is not None else None,
                start_ms=s_ms,
                end_ms=e_ms,
                start_seconds=round(s_ms / 1000.0, 2),
                evidence_quote=str(candidate.get("evidence_quote") or ""),
            )

    b_lvl = candidate.get("bloom_level")
    q_code = str(candidate.get("question_code") or "")
    return BackupQuestionPayload(
        question_id=int(candidate["question_id"]),
        custom_code=f"Q-{q_code}"[:64] if q_code else None,
        is_v2=b_lvl is not None,
        bloom_level=BloomLevel(str(b_lvl)) if b_lvl else None,
        stem=str(candidate["stem"]),
        options=opts,
        video_jump=jump,
    )


async def get_or_create_variant(
    user_id: int,
    diagnosis_id: int,
    agents: VariantAgents,
) -> VariantResponse:
    """Return an unseen pooled variant in <30ms, or generate + verify + pool a fresh one, with graceful fallback."""
    diag = await _fresh_fetch_one(
        "SELECT d.id, d.user_id, d.question_id, d.video_id, d.is_correct, "
        "d.misconception_type, d.misconception_label, "
        "q.stem AS base_stem, m.bloom_level, m.source_window_id, m.node_id, "
        "m.start_ms, m.end_ms, m.evidence_quote, sa.session_id, sc_vid.series_id "
        "FROM quiz_attempt_diagnosis d "
        "JOIN question q ON q.id = d.question_id "
        "JOIN quiz_question_publication qp ON qp.question_id = q.id "
        "JOIN question_bloom_meta m ON m.question_id = q.id "
        + _VIDEO_COORD_JOINS
        + f"WHERE d.id = %s AND d.user_id = %s AND {_PUBLISHED_V2_ACCESS_FILTER} LIMIT 1",
        (int(diagnosis_id), int(user_id), int(user_id)),
    )
    if not diag:
        raise AppException("40440", "未找到对应的错因诊断记录", http_status=404)
    if int(diag["is_correct"]) == 1 or not diag.get("misconception_type"):
        raise AppException("40900", "该次作答正确或无归因误解，无需生成错因变式题", http_status=409)

    base_qid = int(diag["question_id"])
    video_id = int(diag["video_id"])
    target_misc = MisconceptionType(str(diag["misconception_type"]))
    bloom_lvl = BloomLevel(str(diag["bloom_level"]))
    start_ms = int(diag["start_ms"])
    end_ms = int(diag["end_ms"])
    jump = VideoJumpAnchor(
        video_id=video_id,
        session_id=int(diag["session_id"]) if diag.get("session_id") is not None else None,
        series_id=int(diag["series_id"]) if diag.get("series_id") is not None else None,
        start_ms=start_ms,
        end_ms=end_ms,
        start_seconds=round(start_ms / 1000.0, 2),
        evidence_quote=str(diag.get("evidence_quote") or ""),
    )

    t_pool = time.perf_counter()
    pooled = await _fresh_fetch_one(
        "SELECT vp.id, vp.stem, vp.options_json "
        "FROM variant_question_pool vp "
        "WHERE vp.base_question_id = %s "
        "AND vp.target_misconception_type = %s "
        "AND vp.status = 'active' "
        "AND NOT EXISTS ("
        "  SELECT 1 FROM variant_question_attempt vqa "
        "  WHERE vqa.user_id = %s AND vqa.variant_id = vp.id"
        ") "
        "ORDER BY vp.id ASC LIMIT 1",
        (base_qid, target_misc.value, int(user_id)),
    )
    if pooled is not None:
        pool_opts = _normalize_options(pooled.get("options_json"))
        if len(pool_opts) == 4:
            return VariantResponse(
                diagnosis_id=int(diagnosis_id),
                from_pool=True,
                fallback=False,
                fallback_reason=None,
                jaccard_similarity=None,
                latency_ms=round((time.perf_counter() - t_pool) * 1000.0, 3),
                variant=VariantQuestionPayload(
                    variant_id=int(pooled["id"]),
                    base_question_id=base_qid,
                    target_misconception_type=target_misc,
                    bloom_level=bloom_lvl,
                    stem=str(pooled["stem"]),
                    options=pool_opts,
                    video_jump=jump,
                ),
                backup_question=None,
            )

    t_gen = time.perf_counter()
    quote = str(diag.get("evidence_quote") or "").strip()
    if len(quote) < 8:
        quote = (quote + " 视频课程核心讲解片段")[:800]
    start_sec = max(0.0, start_ms / 1000.0)
    end_sec = max(start_sec + 0.1, end_ms / 1000.0)
    window = SourceWindow(
        id=int(diag["source_window_id"]),
        node_id=str(diag.get("node_id") or "node_default"),
        chapter_title="视频原片证据片段",
        evidence_segment_ids=[0],
        start_seconds=start_sec,
        end_seconds=end_sec,
        text=quote[:800],
    )

    outcome = await generate_verified_variant(
        base_stem=str(diag["base_stem"]),
        bloom_level=bloom_lvl,
        target_misconception=target_misc,
        misconception_label=diag.get("misconception_label"),
        window=window,
        generator=agents.generator,
        solver=agents.solver,
        rng=random.Random(f"{diagnosis_id}:{target_misc.value}"),
        timeout_sec=agents.timeout_sec,
    )

    if outcome.accepted and outcome.draft is not None:
        opts_payload = [{"label": o.label, "content": o.content} for o in outcome.draft.options]
        async with transaction() as (_, cur):
            await cur.execute(
                "INSERT INTO variant_question_pool "
                "(base_question_id, video_id, target_misconception_type, bloom_level, "
                "source_window_id, start_ms, end_ms, stem, options_json, answer_option, analysis_text, status) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'active')",
                (
                    base_qid,
                    video_id,
                    target_misc.value,
                    bloom_lvl.value,
                    int(diag["source_window_id"]),
                    start_ms,
                    end_ms,
                    outcome.draft.stem,
                    json.dumps(opts_payload, ensure_ascii=False),
                    outcome.draft.answer,
                    outcome.draft.analysis,
                ),
            )
            variant_id = int(cur.lastrowid)

        return VariantResponse(
            diagnosis_id=int(diagnosis_id),
            from_pool=False,
            fallback=False,
            fallback_reason=None,
            jaccard_similarity=outcome.jaccard_similarity,
            latency_ms=round((time.perf_counter() - t_gen) * 1000.0, 3),
            variant=VariantQuestionPayload(
                variant_id=variant_id,
                base_question_id=base_qid,
                target_misconception_type=target_misc,
                bloom_level=bloom_lvl,
                stem=outcome.draft.stem,
                options=[BloomQuestionOption(label=o.label, content=o.content) for o in outcome.draft.options],
                video_jump=jump,
            ),
            backup_question=None,
        )

    backup = await _find_backup_question(user_id, base_question_id=base_qid, video_id=video_id)
    return VariantResponse(
        diagnosis_id=int(diagnosis_id),
        from_pool=False,
        fallback=True,
        fallback_reason=outcome.reject_reason or "variant_unavailable",
        jaccard_similarity=outcome.jaccard_similarity,
        latency_ms=round((time.perf_counter() - t_gen) * 1000.0, 3),
        variant=None,
        backup_question=backup,
    )


async def submit_variant_attempt(
    user_id: int,
    variant_id: int,
    payload: VariantAttemptRequest,
) -> VariantAttemptResponse:
    """Grade a learner attempt on a pooled variant question and record it for deduplication."""
    row = await _fresh_fetch_one(
        "SELECT vp.id, vp.base_question_id, vp.answer_option, vp.analysis_text, "
        "m.bloom_level, sc_vid.series_id "
        "FROM variant_question_pool vp "
        "JOIN question q ON q.id = vp.base_question_id "
        "JOIN quiz_question_publication qp ON qp.question_id = q.id "
        "JOIN question_bloom_meta m ON m.question_id = q.id "
        + _VIDEO_COORD_JOINS
        + f"WHERE vp.id = %s AND vp.status = 'active' AND {_PUBLISHED_V2_ACCESS_FILTER} LIMIT 1",
        (int(variant_id), int(user_id)),
    )
    if not row:
        raise AppException("40440", "未找到可作答的变式巩固题", http_status=404)

    diag_id: int | None = None
    if payload.diagnosis_id is not None:
        diag_row = await _fresh_fetch_one(
            "SELECT id FROM quiz_attempt_diagnosis WHERE id = %s AND user_id = %s LIMIT 1",
            (int(payload.diagnosis_id), int(user_id)),
        )
        if not diag_row:
            raise AppException("40440", "关联的错因诊断记录不存在", http_status=404)
        diag_id = int(diag_row["id"])

    correct_opt = str(row["answer_option"] or "").strip().upper()
    if correct_opt not in ("A", "B", "C", "D"):
        raise AppException("50000", "变式题标准答案格式异常", http_status=500)
    is_correct = payload.selected_option == correct_opt

    async with transaction() as (_, cur):
        await cur.execute(
            "INSERT INTO variant_question_attempt (user_id, variant_id, diagnosis_id, selected_option, is_correct) "
            "VALUES (%s, %s, %s, %s, %s)",
            (
                int(user_id),
                int(variant_id),
                diag_id,
                payload.selected_option,
                1 if is_correct else 0,
            ),
        )
        attempt_id = int(cur.lastrowid)

    await _sync_mastery_and_remediation(
        user_id=int(user_id),
        series_id=int(row["series_id"]) if row.get("series_id") is not None else None,
        question_id=int(row["base_question_id"]),
        bloom_level=str(row["bloom_level"]) if row.get("bloom_level") else None,
        is_correct=is_correct,
        event_type="variant_attempt",
        need_remediation=False,
    )

    return VariantAttemptResponse(
        attempt_id=attempt_id,
        variant_id=int(variant_id),
        selected_option=payload.selected_option,
        is_correct=is_correct,
        correct_option=correct_opt,  # type: ignore[arg-type]
        analysis_text=str(row.get("analysis_text") or ""),
    )
