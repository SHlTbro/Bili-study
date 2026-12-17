"""BKT × FSRS mastery tracking and MP-MRP remediation REST API (T13).

Endpoints under `/api/review/mastery/*` (isolated from `/api/courses/{id}/reviews`):
- GET  /api/review/mastery/series/{series_id}  Heatmap & due-review queue for current learner
- POST /api/review/mastery/remediation         Compute bounded <=600s RemediationPath
- POST /api/review/mastery/events              Record quiz/variant/watch event updating BKT+FSRS
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from typing import Any, Sequence

from fastapi import APIRouter, Depends

from app.auth import CurrentUser, get_current_user
from app.common.exceptions import AppException
from app.core.resp import ok
from app.database import transaction
from app.domains.kg import neo4j_repo

from .bkt_tracker import (
    BktParams,
    DEFAULT_P_INIT,
    WATCHED_RATIO_THRESHOLD,
    cold_start_params,
    update as bkt_update,
)
from .fsrs_scheduler import (
    as_utc,
    dump_card_json,
    effective_mastery,
    is_card_due,
    map_rating,
    new_card_json,
    review as fsrs_review,
)
from .remediation import compute_remediation_path
from .schemas import (
    MASTERY_THRESHOLD,
    MasteryEventRequest,
    MasteryEventResponse,
    MasteryHeatmapItem,
    MasterySeriesResponse,
    MasteryStatus,
    RemediationPathResult,
    RemediationRequest,
)

router = APIRouter(
    prefix="/api/review/mastery",
    tags=["review · BKT/FSRS 掌握度与补漏"],
)


def _to_naive_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return as_utc(dt).replace(tzinfo=None)


def _parse_json(raw: Any) -> Any:
    if raw is None:
        return None
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def _rows_to_dicts(cur: Any, rows: Any) -> list[dict[str, Any]]:
    if cur.description is None or not rows:
        return []
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r)) for r in rows]


async def _fresh_fetch_all(sql: str, args: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
    async with transaction() as (conn, cur):
        if not conn.get_autocommit():
            await conn.rollback()
        await cur.execute(sql, args)
        return _rows_to_dicts(cur, await cur.fetchall())


async def _fresh_fetch_one(sql: str, args: tuple[Any, ...] = ()) -> dict[str, Any] | None:
    rows = await _fresh_fetch_all(sql, args)
    return rows[0] if rows else None


def _classify_status(p_effective: float, *, attempt_count: int, watch_ratio: float) -> MasteryStatus:
    if attempt_count == 0 and watch_ratio < WATCHED_RATIO_THRESHOLD:
        return "unstarted"
    if p_effective >= MASTERY_THRESHOLD:
        return "mastered"
    if p_effective < 0.50:
        return "weak"
    return "learning"


async def _ensure_series_exists(series_id: int) -> None:
    row = await _fresh_fetch_one("SELECT id FROM series WHERE id = %s LIMIT 1", (int(series_id),))
    if row is None:
        raise AppException("40440", f"课程系列不存在：{series_id}", http_status=404)


async def _load_lesson_orders(video_ids: Sequence[int]) -> dict[int, int]:
    unique_ids = sorted({int(v) for v in video_ids if v and int(v) > 0})
    if not unique_ids:
        return {}
    placeholders = ",".join(["%s"] * len(unique_ids))
    rows = await _fresh_fetch_all(
        f"""
        SELECT sv.id AS video_id, scs.session_no AS lesson_order
        FROM session_video sv
        JOIN session_asset sa ON sa.id = sv.asset_id
        JOIN series_cohort_session scs ON scs.id = sa.session_id
        WHERE sv.id IN ({placeholders})
        """,
        tuple(unique_ids),
    )
    return {int(r["video_id"]): int(r["lesson_order"]) for r in rows}


async def resolve_kp_by_video_timestamp(
    series_id: int,
    video_id: int,
    timestamp_ms: int | None,
) -> str | None:
    """Resolve the best matching `kp_code` in a series for `(video_id, timestamp_ms)`."""
    rows = await _fresh_fetch_all(
        """
        SELECT kp_code, primary_start_ms, primary_end_ms, topo_level
        FROM kg_knowledge_point
        WHERE series_id = %s AND primary_video_id = %s
        ORDER BY primary_start_ms ASC, topo_level ASC, kp_code ASC
        """,
        (int(series_id), int(video_id)),
    )
    if not rows:
        return None
    if timestamp_ms is None:
        return str(rows[0]["kp_code"])

    ts = max(0, int(timestamp_ms))
    containing: list[tuple[int, int, str]] = []
    nearest: list[tuple[int, int, str]] = []
    for r in rows:
        s_ms = max(0, int(r["primary_start_ms"] or 0))
        e_ms = max(s_ms, int(r["primary_end_ms"] or s_ms))
        topo = int(r["topo_level"] or 0)
        code = str(r["kp_code"])
        if s_ms <= ts <= e_ms:
            containing.append((e_ms - s_ms, topo, code))
        else:
            dist = min(abs(ts - s_ms), abs(ts - e_ms))
            nearest.append((dist, topo, code))

    if containing:
        containing.sort()
        return containing[0][2]
    nearest.sort()
    return nearest[0][2]


async def get_series_mastery(
    *,
    user_id: int,
    series_id: int,
    now: datetime | None = None,
) -> MasterySeriesResponse:
    """Return course-wide mastery heatmap and due-review list for a learner."""
    sid = int(series_id)
    uid = int(user_id)
    now_utc = as_utc(now)
    await _ensure_series_exists(sid)

    kp_rows = await _fresh_fetch_all(
        """
        SELECT kp_code, name, topo_level, primary_video_id, primary_start_ms, primary_end_ms
        FROM kg_knowledge_point
        WHERE series_id = %s
        ORDER BY topo_level ASC, primary_video_id ASC, primary_start_ms ASC, kp_code ASC
        """,
        (sid,),
    )
    state_rows = await _fresh_fetch_all(
        """
        SELECT kp_code, p_mastery, fsrs_card_json, last_review_at, due_at, watch_ratio, attempt_count
        FROM user_kp_mastery_state
        WHERE user_id = %s AND series_id = %s
        """,
        (uid, sid),
    )
    state_by_kp = {str(r["kp_code"]): r for r in state_rows}

    items: list[MasteryHeatmapItem] = []
    due_reviews: list[MasteryHeatmapItem] = []
    for kp in kp_rows:
        code = str(kp["kp_code"])
        st = state_by_kp.get(code)
        if st is None:
            p_mastery = DEFAULT_P_INIT
            p_eff = DEFAULT_P_INIT
            retr = 1.0
            is_due = False
            due_at = None
            last_review_at = None
            attempt_count = 0
            watch_ratio = 0.0
        else:
            p_mastery = float(st["p_mastery"])
            card_json = _parse_json(st.get("fsrs_card_json"))
            p_eff, retr = effective_mastery(p_mastery, card_json, now=now_utc)
            is_due = is_card_due(card_json, now=now_utc)
            due_at = as_utc(st["due_at"]) if st.get("due_at") is not None else None
            last_review_at = (
                as_utc(st["last_review_at"]) if st.get("last_review_at") is not None else None
            )
            attempt_count = int(st.get("attempt_count") or 0)
            watch_ratio = float(st.get("watch_ratio") or 0.0)

        status = _classify_status(p_eff, attempt_count=attempt_count, watch_ratio=watch_ratio)
        item = MasteryHeatmapItem(
            kp_code=code,
            name=str(kp["name"]),
            topo_level=int(kp["topo_level"] or 0),
            primary_video_id=int(kp["primary_video_id"] or 0),
            primary_start_ms=int(kp["primary_start_ms"] or 0),
            primary_end_ms=int(kp["primary_end_ms"] or 0),
            p_mastery=round(p_mastery, 6),
            p_effective=round(p_eff, 6),
            retrievability=round(retr, 6),
            status=status,
            due_at=due_at,
            is_due=is_due,
            last_review_at=last_review_at,
            attempt_count=attempt_count,
            watch_ratio=round(watch_ratio, 4),
        )
        items.append(item)
        if is_due or (last_review_at is not None and p_eff < MASTERY_THRESHOLD):
            due_reviews.append(item)

    due_reviews.sort(
        key=lambda x: (
            x.due_at is None,
            x.due_at or datetime.max.replace(tzinfo=timezone.utc),
            x.p_effective,
            x.kp_code,
        )
    )

    total = len(items)
    avg_p_eff = round(sum(i.p_effective for i in items) / total, 4) if total else 0.0
    stats: dict[str, int | float] = {
        "total_kps": total,
        "mastered_count": sum(1 for i in items if i.status == "mastered"),
        "learning_count": sum(1 for i in items if i.status == "learning"),
        "weak_count": sum(1 for i in items if i.status == "weak"),
        "unstarted_count": sum(1 for i in items if i.status == "unstarted"),
        "due_count": len(due_reviews),
        "avg_p_effective": avg_p_eff,
    }
    return MasterySeriesResponse(
        series_id=sid,
        mastery_threshold=MASTERY_THRESHOLD,
        items=items,
        due_reviews=due_reviews,
        stats=stats,
    )


async def record_mastery_event(
    *,
    user_id: int,
    req: MasteryEventRequest,
    now: datetime | None = None,
    verify_kp_exists: bool = True,
) -> MasteryEventResponse:
    """Transactionally apply one BKT + FSRS update and log the event for offline EM."""
    uid = int(user_id)
    sid = int(req.series_id)
    code = req.kp_code.strip()
    now_utc = as_utc(now)

    if verify_kp_exists:
        kp_row = await _fresh_fetch_one(
            "SELECT id FROM kg_knowledge_point WHERE series_id = %s AND kp_code = %s LIMIT 1",
            (sid, code),
        )
        if kp_row is None:
            raise AppException("40440", f"知识点不存在：{code}", http_status=404)

    async with transaction() as (_, cur):
        await cur.execute(
            """
            SELECT p_mastery, p_init, p_transit, p_guess, p_slip,
                   fsrs_card_json, last_review_at, due_at, watch_ratio, attempt_count
            FROM user_kp_mastery_state
            WHERE user_id = %s AND series_id = %s AND kp_code = %s
            LIMIT 1 FOR UPDATE
            """,
            (uid, sid, code),
        )
        raw = await cur.fetchone()
        dict_rows = _rows_to_dicts(cur, [raw] if raw is not None else [])
        existing = dict_rows[0] if dict_rows else None

        incoming_watch = float(req.watch_ratio) if req.watch_ratio is not None else 0.0
        is_cold_watch_only = existing is None and req.is_correct is None
        if existing is None:
            watch_ratio = incoming_watch
            params = cold_start_params(watch_ratio=watch_ratio, bloom_level=req.bloom_level)
            step_params = params
            p_curr = params.p_init
            card_json: dict[str, Any] = new_card_json(now=now_utc)
            last_review_at: datetime | None = None
            due_at: datetime | None = None
            prev_attempts = 0
        else:
            watch_ratio = max(float(existing["watch_ratio"] or 0.0), incoming_watch)
            params = BktParams(
                p_init=float(existing["p_init"]),
                p_transit=float(existing["p_transit"]),
                p_guess=float(existing["p_guess"]),
                p_slip=float(existing["p_slip"]),
            )
            if req.bloom_level:
                tier_cfg = cold_start_params(bloom_level=req.bloom_level)
                step_params = BktParams(
                    p_init=params.p_init,
                    p_transit=params.p_transit,
                    p_guess=tier_cfg.p_guess,
                    p_slip=tier_cfg.p_slip,
                )
            else:
                step_params = params
            p_curr = float(existing["p_mastery"])
            parsed_card = _parse_json(existing.get("fsrs_card_json"))
            card_json = parsed_card if isinstance(parsed_card, dict) else new_card_json(now=now_utc)
            last_review_at = (
                as_utc(existing["last_review_at"]) if existing.get("last_review_at") is not None else None
            )
            due_at = as_utc(existing["due_at"]) if existing.get("due_at") is not None else None
            prev_attempts = int(existing["attempt_count"] or 0)

        if is_cold_watch_only:
            p_before = p_curr
            p_after = p_curr
            effective_guess = step_params.p_guess
        else:
            bkt_res = bkt_update(
                p_curr,
                is_correct=req.is_correct,
                params=step_params,
                hint_level=req.hint_level,
                revealed=req.revealed,
                event_type=req.event_type,
                watch_ratio=watch_ratio,
            )
            p_before = bkt_res.p_before
            p_after = bkt_res.p_after
            effective_guess = bkt_res.effective_guess

        fsrs_rating_val: int | None = None
        if req.is_correct is not None:
            rating = map_rating(
                is_correct=req.is_correct,
                hint_level=req.hint_level,
                response_ms=req.response_ms,
                bloom_level=req.bloom_level,
                revealed=req.revealed,
            )
            rev = fsrs_review(card_json, rating, now=now_utc, response_ms=req.response_ms)
            card_json = rev.card_json
            last_review_at = rev.last_review_at
            due_at = rev.due_at
            fsrs_rating_val = int(rating.value)

        p_eff, retr = effective_mastery(p_after, card_json, now=now_utc)
        attempt_count = prev_attempts + (1 if req.is_correct is not None else 0)

        await cur.execute(
            """
            INSERT INTO user_kp_mastery_state (
                user_id, series_id, kp_code,
                p_mastery, p_init, p_transit, p_guess, p_slip,
                fsrs_card_json, last_review_at, due_at, watch_ratio, attempt_count
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) AS new_row
            ON DUPLICATE KEY UPDATE
                p_mastery = new_row.p_mastery,
                fsrs_card_json = new_row.fsrs_card_json,
                last_review_at = new_row.last_review_at,
                due_at = new_row.due_at,
                watch_ratio = new_row.watch_ratio,
                attempt_count = new_row.attempt_count
            """,
            (
                uid,
                sid,
                code,
                round(p_after, 6),
                round(params.p_init, 6),
                round(params.p_transit, 6),
                round(params.p_guess, 6),
                round(params.p_slip, 6),
                dump_card_json(card_json),
                _to_naive_utc(last_review_at),
                _to_naive_utc(due_at),
                round(watch_ratio, 4),
                attempt_count,
            ),
        )
        await cur.execute(
            """
            INSERT INTO user_kp_mastery_event (
                user_id, series_id, kp_code, event_type, is_correct,
                hint_level, response_ms, bloom_level, watch_ratio, fsrs_rating,
                p_before, p_after
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                uid,
                sid,
                code,
                req.event_type,
                None if req.is_correct is None else (1 if req.is_correct else 0),
                int(req.hint_level),
                req.response_ms,
                (req.bloom_level or None),
                round(incoming_watch, 4) if req.watch_ratio is not None else None,
                fsrs_rating_val,
                round(p_before, 6),
                round(p_after, 6),
            ),
        )

    status = _classify_status(p_eff, attempt_count=attempt_count, watch_ratio=watch_ratio)
    return MasteryEventResponse(
        series_id=sid,
        kp_code=code,
        p_before=round(p_before, 6),
        p_after=round(p_after, 6),
        p_effective=round(p_eff, 6),
        retrievability=round(retr, 6),
        effective_guess=round(effective_guess, 6),
        fsrs_rating=fsrs_rating_val,
        due_at=due_at,
        attempt_count=attempt_count,
        status=status,
    )


async def build_remediation_for_user(
    *,
    user_id: int,
    series_id: int,
    kp_code: str,
    max_hops: int = 4,
    now: datetime | None = None,
    driver: Any | None = None,
    allow_default_driver: bool = True,
) -> RemediationPathResult:
    """Query upstream prerequisite subgraph (Neo4j -> MySQL fallback) and run MP-MRP."""
    sid = int(series_id)
    uid = int(user_id)
    now_utc = as_utc(now)

    subgraph = await neo4j_repo.query_upstream_subgraph(
        sid,
        kp_code,
        max_hops=max_hops,
        driver=driver,
        allow_default_driver=allow_default_driver,
    )
    target = subgraph.get("target")
    if not target:
        return compute_remediation_path(subgraph, {})

    all_nodes = [target, *(subgraph.get("ancestors") or ())]
    node_codes = sorted({str(n["kp_code"]) for n in all_nodes})
    video_ids = [int(n.get("primary_video_id") or 0) for n in all_nodes]
    lesson_orders = await _load_lesson_orders(video_ids)

    placeholders = ",".join(["%s"] * len(node_codes))
    state_rows = await _fresh_fetch_all(
        f"""
        SELECT kp_code, p_mastery, fsrs_card_json
        FROM user_kp_mastery_state
        WHERE user_id = %s AND series_id = %s AND kp_code IN ({placeholders})
        """,
        (uid, sid, *node_codes),
    )
    eff_map: dict[str, float] = {}
    for row in state_rows:
        code = str(row["kp_code"])
        p_eff, _ = effective_mastery(
            float(row["p_mastery"]),
            _parse_json(row.get("fsrs_card_json")),
            now=now_utc,
        )
        eff_map[code] = p_eff

    return compute_remediation_path(
        subgraph,
        eff_map,
        lesson_orders=lesson_orders,
    )


@router.get("/series/{series_id}", summary="课程掌握度热力图与 FSRS 到期复习清单")
async def series_mastery(
    series_id: int,
    user: CurrentUser = Depends(get_current_user),
):
    data = await get_series_mastery(user_id=user.user_id, series_id=series_id)
    return ok(data=data.model_dump(mode="json"))


@router.post("/events", summary="记录作答或补学微课事件并更新 BKT + FSRS")
async def post_mastery_event(
    body: MasteryEventRequest,
    user: CurrentUser = Depends(get_current_user),
):
    data = await record_mastery_event(user_id=user.user_id, req=body)
    return ok(data=data.model_dump(mode="json"))


@router.post("/remediation", summary="计算 <=600s 最短微课补漏路径（支持 kp_code 或视频时间戳）")
async def post_remediation(
    body: RemediationRequest,
    user: CurrentUser = Depends(get_current_user),
):
    target_kp = body.kp_code
    if target_kp is None:
        if body.video_id is None:
            raise AppException("42200", "必须提供 kp_code 或 video_id", http_status=422)
        target_kp = await resolve_kp_by_video_timestamp(
            body.series_id,
            body.video_id,
            body.timestamp_ms,
        )
        if target_kp is None:
            raise AppException(
                "40440",
                f"课程 {body.series_id} 视频 {body.video_id} 下未找到可定位的知识点",
                http_status=404,
            )

    result = await build_remediation_for_user(
        user_id=user.user_id,
        series_id=body.series_id,
        kp_code=target_kp,
        max_hops=body.max_hops,
    )
    if result.source == "empty":
        raise AppException("40440", f"知识点不存在：{target_kp}", http_status=404)
    return ok(data=result.model_dump(mode="json"))
