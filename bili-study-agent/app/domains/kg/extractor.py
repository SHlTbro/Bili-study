"""Multi-part course KnowledgePoint extraction, entity normalization, and DAG persistence (T11)."""
from __future__ import annotations

import asyncio
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from loguru import logger

from app.core.providers import (
    VEC_LOCK_DIM,
    EmbeddingProvider,
    LLMProvider,
    ModelTier,
    VectorSpaceLockError,
    get_embedding_provider,
    get_llm_gateway,
)
from app.domains.kg.dag_builder import (
    DagBuildResult,
    KnowledgePointNode,
    PrereqEdgeCandidate,
    build_clean_dag,
)

MIN_MICRO_CLIP_MS = 30_000
MAX_MICRO_CLIP_MS = 180_000
DEFAULT_SIMILARITY_THRESHOLD = 0.88
_PUNCT_WS_RE = re.compile(r"[\s\-_·•.,，。:：;；/\\()（）\[\]【】\"'`]+")
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


@dataclass(frozen=True)
class LessonArtifactInput:
    """Normalized per-lesson VideoArtifact input for concept extraction."""

    series_id: int
    lesson_order: int
    video_id: int
    title: str
    duration_ms: int
    segments: tuple[tuple[int, int, str], ...]
    summary_overview: str = ""


@dataclass(frozen=True)
class RawConceptMention:
    """Single concept mention extracted from a lesson VideoArtifact."""

    name: str
    aliases: tuple[str, ...] = ()
    lesson_order: int = 1
    video_id: int = 0
    start_ms: int = 0
    end_ms: int = 0
    duration_ms: int = 0
    embedding: Sequence[float] | None = None
    is_full_explanation: bool = True


@dataclass(frozen=True)
class SeriesExtractionResult:
    """Full extraction + normalization + clean DAG output for a course series."""

    series_id: int
    lesson_count: int
    raw_mention_count: int
    dag: DagBuildResult
    alias_to_kp: dict[str, str]


def normalize_concept_key(text: str) -> str:
    """Normalize a concept name or alias for deterministic string matching."""
    return _PUNCT_WS_RE.sub("", (text or "").strip().lower())


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two dense embedding vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def normalize_micro_clip_window(
    start_ms: int,
    end_ms: int,
    *,
    duration_ms: int,
    min_ms: int = MIN_MICRO_CLIP_MS,
    max_ms: int = MAX_MICRO_CLIP_MS,
) -> tuple[int, int]:
    """Clamp and expand a concept explanation window into a valid 30-180s micro-lesson clip."""
    safe_duration = max(0, int(duration_ms))
    if safe_duration == 0:
        return (0, 0)

    s = max(0, min(int(start_ms), safe_duration))
    e = max(s, min(int(end_ms), safe_duration))

    if safe_duration <= min_ms:
        return (0, safe_duration)

    if e - s > max_ms:
        e = s + max_ms

    if e - s < min_ms:
        e = min(safe_duration, s + min_ms)
        if e - s < min_ms:
            s = max(0, safe_duration - min_ms)
            e = safe_duration

    return (s, e)


def compute_prereq_weight(
    llm_conf: float,
    from_lesson: int,
    from_start_ms: int,
    to_lesson: int,
    to_start_ms: int,
) -> tuple[float, float, bool]:
    """Compute teaching-temporal-prior prerequisite weight and violation flag.

    Formula:
      w(u->v) = 0.70 * conf_llm + 0.30 * I[T(u) < T(v)] * exp(-0.15 * max(0, lesson_v - lesson_u))
    """
    conf = max(0.0, min(1.0, float(llm_conf)))
    is_forward = (int(from_lesson), int(from_start_ms)) < (int(to_lesson), int(to_start_ms))
    if is_forward:
        delta_lesson = max(0, int(to_lesson) - int(from_lesson))
        temporal_bonus = 0.30 * math.exp(-0.15 * delta_lesson)
    else:
        temporal_bonus = 0.0
    weight = 0.70 * conf + temporal_bonus
    return round(weight, 6), round(temporal_bonus, 6), (not is_forward)


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))

    def find(self, idx: int) -> int:
        while self.parent[idx] != idx:
            self.parent[idx] = self.parent[self.parent[idx]]
            idx = self.parent[idx]
        return idx

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def merge_concepts_across_parts(
    mentions: Sequence[RawConceptMention],
    *,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> tuple[list[KnowledgePointNode], dict[str, str]]:
    """Merge cross-part concepts via Union-Find on cosine >= 0.88 or normalized alias hit."""
    if not mentions:
        return [], {}

    ordered = sorted(
        mentions,
        key=lambda m: (
            int(m.lesson_order),
            int(m.start_ms),
            int(m.end_ms),
            0 if m.is_full_explanation else 1,
            m.name.strip(),
        ),
    )

    n = len(ordered)
    uf = _UnionFind(n)

    alias_owner: dict[str, int] = {}
    for idx, item in enumerate(ordered):
        for raw in (item.name, *item.aliases):
            norm = normalize_concept_key(raw)
            if not norm:
                continue
            if norm in alias_owner:
                uf.union(idx, alias_owner[norm])
            else:
                alias_owner[norm] = idx

    for i in range(n):
        vec_i = ordered[i].embedding
        if not vec_i:
            continue
        for j in range(i + 1, n):
            if uf.find(i) == uf.find(j):
                continue
            vec_j = ordered[j].embedding
            if vec_j and cosine_similarity(vec_i, vec_j) >= similarity_threshold:
                uf.union(i, j)

    groups: dict[int, list[RawConceptMention]] = {}
    for idx, item in enumerate(ordered):
        root = uf.find(idx)
        groups.setdefault(root, []).append(item)

    sorted_groups = sorted(
        groups.values(),
        key=lambda grp: min(
            (0 if m.is_full_explanation else 1, m.lesson_order, m.start_ms, m.name)
            for m in grp
        ),
    )

    nodes: list[KnowledgePointNode] = []
    alias_to_kp: dict[str, str] = {}

    for seq_idx, grp in enumerate(sorted_groups, start=1):
        kp_code = f"KP-{seq_idx:03d}"
        primary = min(
            grp,
            key=lambda m: (
                0 if m.is_full_explanation else 1,
                int(m.lesson_order),
                int(m.start_ms),
                int(m.end_ms),
                m.name,
            ),
        )
        p_start, p_end = normalize_micro_clip_window(
            primary.start_ms,
            primary.end_ms,
            duration_ms=primary.duration_ms,
        )
        all_names: list[str] = []
        seen_raw: set[str] = set()
        for item in grp:
            for candidate in (item.name, *item.aliases):
                cleaned = (candidate or "").strip()
                if cleaned and cleaned not in seen_raw:
                    seen_raw.add(cleaned)
                    all_names.append(cleaned)
                norm = normalize_concept_key(cleaned)
                if cleaned:
                    alias_to_kp.setdefault(cleaned, kp_code)
                if norm:
                    alias_to_kp.setdefault(norm, kp_code)

        nodes.append(
            KnowledgePointNode(
                kp_code=kp_code,
                name=primary.name.strip(),
                aliases=tuple(all_names),
                primary_video_id=int(primary.video_id),
                primary_start_ms=p_start,
                primary_end_ms=p_end,
            )
        )

    return nodes, alias_to_kp


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    if not text:
        return {}
    block_match = _JSON_BLOCK_RE.search(text)
    if block_match:
        text = block_match.group(1).strip()
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(text[start : end + 1])
                return parsed if isinstance(parsed, dict) else {}
            except json.JSONDecodeError:
                return {}
        return {}


def _parse_bool(value: Any, *, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"false", "0", "no", "n", "off"}:
            return False
        if lowered in {"true", "1", "yes", "y", "on"}:
            return True
    return default


async def _complete_json(
    llm_provider: LLMProvider,
    messages: list[dict[str, Any]],
    *,
    tier: ModelTier,
    max_tokens: int = 2400,
) -> dict[str, Any]:
    """Call LLMProvider requesting non-thinking JSON output, falling back if extra_body is unsupported."""
    base_kwargs: dict[str, Any] = {
        "tier": tier,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    try:
        resp = await llm_provider.complete(
            messages,
            **base_kwargs,
            extra_body={"thinking": {"type": "disabled"}},
        )
    except Exception as exc:  # noqa: BLE001
        if not isinstance(exc, TypeError) and getattr(exc, "error_code", None) != "40000":
            raise
        resp = await llm_provider.complete(messages, **base_kwargs)
    return _extract_json_object(resp.content)


def _format_transcript_for_prompt(lesson: LessonArtifactInput, max_chars: int = 6000) -> str:
    lines: list[str] = []
    total = 0
    step = 1
    if len(lesson.segments) > 120:
        step = max(1, len(lesson.segments) // 100)
    for idx, (start_ms, end_ms, txt) in enumerate(lesson.segments):
        if idx % step != 0 and idx != len(lesson.segments) - 1:
            continue
        clean_txt = " ".join((txt or "").split())
        if not clean_txt:
            continue
        line = f"[{start_ms}-{end_ms}ms] {clean_txt}"
        if total + len(line) + 1 > max_chars:
            break
        lines.append(line)
        total += len(line) + 1
    return "\n".join(lines)


async def _extract_lesson_mentions(
    lesson: LessonArtifactInput,
    llm_provider: LLMProvider,
) -> list[RawConceptMention]:
    if not lesson.segments:
        return []

    transcript_snippet = _format_transcript_for_prompt(lesson)
    if not transcript_snippet.strip():
        return []

    prompt = (
        f"请从课程第 {lesson.lesson_order} 课《{lesson.title}》（总时长 {lesson.duration_ms}ms）"
        f"的字幕片段中抽取 3 到 8 个核心原子知识点（KnowledgePoint）。\n"
        f"课程概述：{lesson.summary_overview or '无'}\n"
        f"要求：\n"
        f"1. 严格输出 JSON 对象，格式为 "
        f'{{"concepts": [{{"name": "概念名", "aliases": ["别名"], "start_ms": 整数, "end_ms": 整数, "is_full_explanation": true}}]}}。\n'
        f"2. start_ms 和 end_ms 必须来自下方真实字幕时间区间，优先覆盖核心讲解时段（30s-180s）。\n"
        f"3. 若仅为简要提及而非完整讲解，is_full_explanation 设为 false。\n\n"
        f"字幕时间轴：\n{transcript_snippet}"
    )

    payload = await _complete_json(
        llm_provider,
        [
            {"role": "system", "content": "你是教学知识图谱专家，只输出合法 JSON 对象。"},
            {"role": "user", "content": prompt},
        ],
        tier=ModelTier.FAST,
        max_tokens=2000,
    )
    raw_items = payload.get("concepts")
    if not isinstance(raw_items, list):
        return []

    fallback_start = int(lesson.segments[0][0])
    fallback_end = int(lesson.segments[-1][1])
    mentions: list[RawConceptMention] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        aliases_raw = item.get("aliases") or []
        aliases = tuple(
            str(a).strip() for a in aliases_raw if isinstance(a, str) and a.strip()
        )
        try:
            start_ms = int(item.get("start_ms", fallback_start))
        except (TypeError, ValueError):
            start_ms = fallback_start
        try:
            end_ms = int(item.get("end_ms", fallback_end))
        except (TypeError, ValueError):
            end_ms = fallback_end
        norm_start, norm_end = normalize_micro_clip_window(
            start_ms,
            end_ms,
            duration_ms=lesson.duration_ms,
        )
        mentions.append(
            RawConceptMention(
                name=name[:120],
                aliases=aliases,
                lesson_order=lesson.lesson_order,
                video_id=lesson.video_id,
                start_ms=norm_start,
                end_ms=norm_end,
                duration_ms=lesson.duration_ms,
                is_full_explanation=_parse_bool(item.get("is_full_explanation"), default=True),
            )
        )
    return mentions


async def _induce_prereq_edges(
    nodes: Sequence[KnowledgePointNode],
    node_timing: dict[str, tuple[int, int]],
    alias_to_kp: dict[str, str],
    llm_provider: LLMProvider,
) -> list[PrereqEdgeCandidate]:
    if len(nodes) < 2:
        return []

    kp_lines = []
    for node in nodes:
        lesson_order, start_ms = node_timing[node.kp_code]
        aliases_preview = ", ".join(node.aliases[:4])
        kp_lines.append(
            f"- {node.kp_code} | {node.name} | lesson={lesson_order} | start_ms={start_ms} | aliases=[{aliases_preview}]"
        )

    prompt = (
        "请基于以下按教学时序排列的课程知识点列表，推导其中的先修依赖有向边（from_kp -> to_kp 表示学习 to_kp 之前需要先掌握 from_kp）。\n"
        "严格输出 JSON 对象，格式为："
        '{"edges": [{"from_kp": "KP-001", "to_kp": "KP-002", "confidence": 0.85}]}\n'
        "要求：\n"
        "1. 仅输出有明确教学前置关系的边，confidence 取值 0.0~1.0。\n"
        "2. 禁止自环，尽量避免循环依赖。\n\n"
        "知识点列表：\n" + "\n".join(kp_lines)
    )

    payload = await _complete_json(
        llm_provider,
        [
            {"role": "system", "content": "你是课程教学设计师，只输出合法 JSON 对象。"},
            {"role": "user", "content": prompt},
        ],
        tier=ModelTier.STRONG,
        max_tokens=2400,
    )
    raw_edges = payload.get("edges")
    if not isinstance(raw_edges, list):
        return []

    valid_codes = {n.kp_code for n in nodes}

    def _resolve_kp(raw_ref: Any) -> str | None:
        text = str(raw_ref or "").strip()
        if not text:
            return None
        if text in valid_codes:
            return text
        if text in alias_to_kp:
            return alias_to_kp[text]
        return alias_to_kp.get(normalize_concept_key(text))

    candidates: list[PrereqEdgeCandidate] = []
    for item in raw_edges:
        if not isinstance(item, dict):
            continue
        from_kp = _resolve_kp(item.get("from_kp"))
        to_kp = _resolve_kp(item.get("to_kp"))
        if not from_kp or not to_kp or from_kp == to_kp:
            continue
        try:
            conf = float(item.get("confidence", 0.7))
        except (TypeError, ValueError):
            conf = 0.7
        conf = max(0.0, min(1.0, conf))

        from_lesson, from_start = node_timing[from_kp]
        to_lesson, to_start = node_timing[to_kp]
        weight, temporal_bonus, violates = compute_prereq_weight(
            conf,
            from_lesson,
            from_start,
            to_lesson,
            to_start,
        )
        candidates.append(
            PrereqEdgeCandidate(
                from_kp_code=from_kp,
                to_kp_code=to_kp,
                weight=weight,
                llm_conf=round(conf, 6),
                temporal_bonus=temporal_bonus,
                violates_temporal=violates,
                teacher_verified=False,
                edge_status="active",
            )
        )
    return candidates


async def load_ready_lessons_from_db(series_id: int) -> list[LessonArtifactInput]:
    """Load ordered READY VideoArtifacts for a course series from MySQL + MinIO."""
    from app.config import settings
    from app.database import fetch_all
    from app.domains.video_learning.artifacts import load_video_artifact
    from app.services.source_asset_store import SourceAssetStore

    rows = await fetch_all(
        """
        SELECT
            sv.id AS video_id,
            sv.video_title,
            sv.duration_seconds,
            vlp.id AS pub_id,
            vlp.bucket,
            vlp.object_key,
            vlp.object_sha256,
            scc.stage_no,
            scs.session_no,
            sa.sort_no
        FROM series s
        JOIN series_cohort sc ON sc.series_id = s.id
        JOIN series_cohort_course scc ON scc.cohort_id = sc.id
        JOIN series_cohort_session scs ON scs.series_cohort_course_id = scc.id
        JOIN session_asset sa ON sa.session_id = scs.id
        JOIN session_video sv ON sv.asset_id = sa.id
        JOIN video_learning_publication vlp ON vlp.id = (
            SELECT v2.id
            FROM video_learning_publication v2
            WHERE v2.video_id = sv.id AND v2.rag_status = 'ready'
            ORDER BY v2.id DESC
            LIMIT 1
        )
        WHERE s.id = %s
        ORDER BY scc.stage_no ASC, scs.session_no ASC, sa.sort_no ASC, sv.id ASC
        """,
        (int(series_id),),
    )

    store = SourceAssetStore()

    def _read_artifact_sync(row: dict[str, Any]) -> LessonArtifactInput | None:
        temp_path = store.fetch_to_temp(
            row["bucket"],
            row["object_key"],
            expected_sha256=row["object_sha256"],
            max_bytes=5_000_000,
        )
        try:
            artifact = load_video_artifact(Path(temp_path))
        finally:
            store.cleanup_temp(temp_path)
        duration_ms = max(0, int(round(float(artifact.source.duration) * 1000)))
        if duration_ms <= 0 and row.get("duration_seconds"):
            duration_ms = int(row["duration_seconds"]) * 1000
        segments = tuple(
            (int(round(seg.start * 1000)), int(round(seg.end * 1000)), seg.text)
            for seg in artifact.transcript.segments
        )
        return LessonArtifactInput(
            series_id=int(series_id),
            lesson_order=int(row["lesson_order"]),
            video_id=int(row["video_id"]),
            title=str(row.get("video_title") or artifact.source.title),
            duration_ms=duration_ms,
            segments=segments,
            summary_overview=artifact.summary.overview,
        )

    lessons: list[LessonArtifactInput] = []
    seen_video_ids: set[int] = set()
    lesson_seq = 0
    for row in rows:
        vid = int(row["video_id"])
        if vid in seen_video_ids:
            continue
        seen_video_ids.add(vid)
        lesson_seq += 1
        enriched = dict(row)
        enriched["lesson_order"] = lesson_seq
        if not settings.MINIO_ENDPOINT:
            continue
        lessons.append(await asyncio.to_thread(_read_artifact_sync, enriched))
    return lessons


async def load_locked_edges_from_db(series_id: int) -> list[PrereqEdgeCandidate]:
    """Load teacher-verified or teacher-rejected edges from MySQL if table exists."""
    from app.database import fetch_all

    try:
        rows = await fetch_all(
            """
            SELECT from_kp_code, to_kp_code, weight, llm_conf, temporal_bonus,
                   teacher_verified, edge_status
            FROM kg_prereq_edge
            WHERE series_id = %s AND (teacher_verified = 1 OR edge_status = 'teacher_rejected')
            """,
            (int(series_id),),
        )
    except Exception as exc:  # noqa: BLE001
        logger.debug("[kg.extractor] skip loading locked edges for series {}: {}", series_id, exc)
        return []

    return [
        PrereqEdgeCandidate(
            from_kp_code=str(r["from_kp_code"]),
            to_kp_code=str(r["to_kp_code"]),
            weight=float(r["weight"]),
            llm_conf=float(r["llm_conf"]),
            temporal_bonus=float(r["temporal_bonus"]),
            violates_temporal=float(r["temporal_bonus"]) == 0.0,
            teacher_verified=bool(r["teacher_verified"]),
            edge_status=str(r["edge_status"]),  # type: ignore[arg-type]
        )
        for r in rows
    ]


async def extract_series_concepts(
    series_id: int,
    *,
    lessons: Sequence[LessonArtifactInput] | None = None,
    existing_locked_edges: Sequence[PrereqEdgeCandidate] | None = None,
    llm_provider: LLMProvider | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> SeriesExtractionResult:
    """Extract, normalize, induce prerequisite edges, and build a 0-cycle DAG for a series."""
    llm = llm_provider or get_llm_gateway()
    embedder = embedding_provider or get_embedding_provider()

    resolved_lessons = (
        list(lessons) if lessons is not None else await load_ready_lessons_from_db(series_id)
    )
    resolved_lessons.sort(key=lambda item: (item.lesson_order, item.video_id))

    locked_edges = (
        list(existing_locked_edges)
        if existing_locked_edges is not None
        else await load_locked_edges_from_db(series_id)
    )

    raw_mentions: list[RawConceptMention] = []
    for lesson in resolved_lessons:
        if not lesson.segments:
            continue
        try:
            extracted = await _extract_lesson_mentions(lesson, llm)
            raw_mentions.extend(extracted)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "[kg.extractor] series={} video={} lesson={} extraction failed: {}",
                series_id,
                lesson.video_id,
                lesson.lesson_order,
                exc,
            )

    if raw_mentions:
        embed_texts = [
            f"{m.name} {' '.join(m.aliases)}".strip() for m in raw_mentions
        ]
        embed_result = await embedder.embed(embed_texts)
        if embed_result.dim != VEC_LOCK_DIM or len(embed_result.vectors) != len(raw_mentions):
            raise VectorSpaceLockError(
                f"VEC-LOCK violation in KG extractor: expected dim={VEC_LOCK_DIM} "
                f"and count={len(raw_mentions)}, got dim={embed_result.dim}, count={len(embed_result.vectors)}"
            )
        embedded_mentions = [
            RawConceptMention(
                name=m.name,
                aliases=m.aliases,
                lesson_order=m.lesson_order,
                video_id=m.video_id,
                start_ms=m.start_ms,
                end_ms=m.end_ms,
                duration_ms=m.duration_ms,
                embedding=vec,
                is_full_explanation=m.is_full_explanation,
            )
            for m, vec in zip(raw_mentions, embed_result.vectors)
        ]
    else:
        embedded_mentions = []

    merged_nodes, alias_to_kp = merge_concepts_across_parts(
        embedded_mentions,
        similarity_threshold=similarity_threshold,
    )

    video_lesson_map = {lesson.video_id: lesson.lesson_order for lesson in resolved_lessons}
    node_timing = {
        node.kp_code: (video_lesson_map.get(node.primary_video_id, 1), node.primary_start_ms)
        for node in merged_nodes
    }

    auto_edges = await _induce_prereq_edges(merged_nodes, node_timing, alias_to_kp, llm)

    # Merge locked/rejected edges over auto-generated candidates
    locked_pairs = {(e.from_kp_code, e.to_kp_code) for e in locked_edges}
    combined_edges = [
        e for e in auto_edges if (e.from_kp_code, e.to_kp_code) not in locked_pairs
    ]
    combined_edges.extend(locked_edges)

    dag = build_clean_dag(merged_nodes, combined_edges)
    return SeriesExtractionResult(
        series_id=int(series_id),
        lesson_count=len(resolved_lessons),
        raw_mention_count=len(raw_mentions),
        dag=dag,
        alias_to_kp=alias_to_kp,
    )


_UPSERT_KP_SQL = """
INSERT INTO kg_knowledge_point
  (series_id, kp_code, name, aliases_json, primary_video_id, primary_start_ms, primary_end_ms, topo_level)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s) AS new_row
ON DUPLICATE KEY UPDATE
  name = new_row.name,
  aliases_json = new_row.aliases_json,
  primary_video_id = new_row.primary_video_id,
  primary_start_ms = new_row.primary_start_ms,
  primary_end_ms = new_row.primary_end_ms,
  topo_level = new_row.topo_level
""".strip()

_UPSERT_EDGE_SQL = """
INSERT INTO kg_prereq_edge
  (series_id, from_kp_code, to_kp_code, weight, llm_conf, temporal_bonus, teacher_verified, edge_status)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s) AS new_row
ON DUPLICATE KEY UPDATE
  weight = IF(kg_prereq_edge.teacher_verified = 1 OR kg_prereq_edge.edge_status = 'teacher_rejected', kg_prereq_edge.weight, new_row.weight),
  llm_conf = IF(kg_prereq_edge.teacher_verified = 1 OR kg_prereq_edge.edge_status = 'teacher_rejected', kg_prereq_edge.llm_conf, new_row.llm_conf),
  temporal_bonus = IF(kg_prereq_edge.teacher_verified = 1 OR kg_prereq_edge.edge_status = 'teacher_rejected', kg_prereq_edge.temporal_bonus, new_row.temporal_bonus),
  teacher_verified = GREATEST(kg_prereq_edge.teacher_verified, new_row.teacher_verified),
  edge_status = IF(kg_prereq_edge.teacher_verified = 1 OR kg_prereq_edge.edge_status = 'teacher_rejected', kg_prereq_edge.edge_status, new_row.edge_status)
""".strip()


async def _persist_with_cursor(
    cur: Any,
    series_id: int,
    dag_result: DagBuildResult,
) -> dict[str, int]:
    sid = int(series_id)
    upserted_kps = 0
    for node in dag_result.nodes:
        await cur.execute(
            _UPSERT_KP_SQL,
            (
                sid,
                node.kp_code,
                node.name[:128],
                json.dumps(list(node.aliases), ensure_ascii=False),
                int(node.primary_video_id),
                int(node.primary_start_ms),
                int(node.primary_end_ms),
                int(dag_result.topo_levels.get(node.kp_code, 0)),
            ),
        )
        upserted_kps += 1

    all_edges = (
        list(dag_result.active_edges)
        + list(dag_result.pruned_edges)
        + list(dag_result.rejected_edges)
    )
    upserted_edges = 0
    current_pairs: set[tuple[str, str]] = set()
    for edge in all_edges:
        current_pairs.add((edge.from_kp_code, edge.to_kp_code))
        await cur.execute(
            _UPSERT_EDGE_SQL,
            (
                sid,
                edge.from_kp_code,
                edge.to_kp_code,
                round(float(edge.weight), 4),
                round(float(edge.llm_conf), 4),
                round(float(edge.temporal_bonus), 4),
                1 if edge.teacher_verified else 0,
                edge.edge_status,
            ),
        )
        upserted_edges += 1

    # Remove stale auto-generated edges no longer emitted by this run while preserving locked/rejected ones.
    deleted_stale = 0
    await cur.execute(
        """
        SELECT id, from_kp_code, to_kp_code
        FROM kg_prereq_edge
        WHERE series_id = %s AND teacher_verified = 0 AND edge_status != 'teacher_rejected'
        """,
        (sid,),
    )
    existing_auto_rows = await cur.fetchall()
    stale_ids = [
        int(row[0])
        for row in (existing_auto_rows or [])
        if (str(row[1]), str(row[2])) not in current_pairs
    ]
    if stale_ids:
        placeholders = ",".join(["%s"] * len(stale_ids))
        await cur.execute(
            f"DELETE FROM kg_prereq_edge WHERE id IN ({placeholders})",
            tuple(stale_ids),
        )
        deleted_stale = len(stale_ids)

    # Remove stale KnowledgePoints only when the current run produced non-empty nodes,
    # and never delete any KP still referenced by teacher_verified=1 or teacher_rejected edges.
    deleted_stale_kps = 0
    if dag_result.nodes:
        current_kp_codes = {node.kp_code for node in dag_result.nodes}
        await cur.execute(
            """
            SELECT from_kp_code, to_kp_code
            FROM kg_prereq_edge
            WHERE series_id = %s AND (teacher_verified = 1 OR edge_status = 'teacher_rejected')
            """,
            (sid,),
        )
        locked_refs = await cur.fetchall()
        protected_kps: set[str] = set(current_kp_codes)
        for row in (locked_refs or []):
            protected_kps.add(str(row[0]))
            protected_kps.add(str(row[1]))

        await cur.execute(
            "SELECT id, kp_code FROM kg_knowledge_point WHERE series_id = %s",
            (sid,),
        )
        existing_kp_rows = await cur.fetchall()
        stale_kp_ids = [
            int(row[0])
            for row in (existing_kp_rows or [])
            if str(row[1]) not in protected_kps
        ]
        if stale_kp_ids:
            kp_placeholders = ",".join(["%s"] * len(stale_kp_ids))
            await cur.execute(
                f"DELETE FROM kg_knowledge_point WHERE id IN ({kp_placeholders})",
                tuple(stale_kp_ids),
            )
            deleted_stale_kps = len(stale_kp_ids)

    return {
        "upserted_kps": upserted_kps,
        "upserted_edges": upserted_edges,
        "deleted_stale_auto_edges": deleted_stale,
        "deleted_stale_kps": deleted_stale_kps,
    }


async def persist_series_dag(
    series_id: int,
    dag_result: DagBuildResult,
    *,
    cursor: Any | None = None,
) -> dict[str, int]:
    """Idempotently persist KnowledgePoints and PrerequisiteEdges to MySQL.

    Protects existing `teacher_verified=1` and `teacher_rejected` rows atomically
    via `ON DUPLICATE KEY UPDATE` on `(series_id, from_kp_code, to_kp_code)`.
    """
    if cursor is not None:
        return await _persist_with_cursor(cursor, series_id, dag_result)

    from app.database import transaction

    async with transaction() as (_, cur):
        return await _persist_with_cursor(cur, series_id, dag_result)
