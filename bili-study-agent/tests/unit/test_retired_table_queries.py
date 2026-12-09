"""Regression tests verifying retired v1 tables are no longer queried on active read paths."""
from __future__ import annotations

import asyncio
import inspect
import re
from types import SimpleNamespace

import pytest

RETIRED_TABLES = (
    "session_homework_submission",
    "session_exam_submission",
    "dim_learning_goal",
    "refund_request",
    "learning_daily_summary",
    "community_post",
    "community_comment",
    "user_vocab_card",
    "order_item",
    "staff_profile",
    "org_campus",
    "org_classroom",
    "mcp_server",
    "mcp_tool",
)


def _strip_docstrings_and_comments(source: str) -> str:
    lines: list[str] = []
    in_triple = False
    triple_char = ""
    for line in source.splitlines():
        s = line.strip()
        if not in_triple:
            if s.startswith("#"):
                continue
            if s.startswith('"""') or s.startswith("'''"):
                triple_char = s[:3]
                if s.count(triple_char) == 1:
                    in_triple = True
                continue
            lines.append(line)
        else:
            if triple_char in s:
                in_triple = False
    return "\n".join(lines)


def test_active_read_functions_do_not_reference_retired_tables():
    from app.chat.tool_calling import list_enabled_tool_metas
    from app.domains.course.repository.series_repo import SeriesRepo
    from app.domains.course_admin.repository.cohort_repo import CohortAdminRepo
    from app.domains.course_admin.repository.series_repo import SeriesAdminRepo
    from app.domains.course_admin.repository.session_repo import SessionAdminRepo
    from app.domains.enrollment.repository import EnrollmentRepo
    from app.domains.learning.repository import StudyRepo
    from app.domains.learning.study_context import _load_authorized_context
    from app.gamification.service import _collect_user_metrics, _live_ranking, _user_metric_value
    from app.progress.service import get_course_progress, get_dashboard
    from app.users.router import get_my_learning_summary

    targets = [
        StudyRepo.get_homework_done,
        _load_authorized_context,
        EnrollmentRepo.get_progress_done,
        EnrollmentRepo.get_progress_snapshot,
        EnrollmentRepo.get_next_session,
        EnrollmentRepo.get_refund_by_order_item,
        get_dashboard,
        get_course_progress,
        get_my_learning_summary,
        _collect_user_metrics,
        _user_metric_value,
        _live_ranking,
        SeriesRepo.list_series,
        SeriesAdminRepo.count_references,
        CohortAdminRepo.head_teacher_exists,
        CohortAdminRepo.campus_exists,
        SessionAdminRepo.room_exists,
        list_enabled_tool_metas,
    ]
    sql_ref_re = re.compile(r"\b(" + "|".join(RETIRED_TABLES) + r")\b")
    for fn in targets:
        lines = inspect.getsource(fn).splitlines()
        body_source = "\n".join(line for line in lines if not line.lstrip().startswith("async def ") and not line.lstrip().startswith("def "))
        code_only = _strip_docstrings_and_comments(body_source)
        m = sql_ref_re.search(code_only)
        assert m is None, f"{fn.__qualname__} still references retired table {m.group(1) if m else ''}"

    assert SessionAdminRepo._CHILD_TABLES == ("session_asset",)


@pytest.mark.parametrize("user_id", [1, 1001])
def test_retired_read_methods_return_safe_empty_or_zero_values(monkeypatch: pytest.MonkeyPatch, user_id: int):
    from app.chat import tool_calling
    from app.domains.course_admin.repository import cohort_repo as cohort_repo_mod
    from app.domains.course_admin.repository import series_repo as series_admin_repo_mod
    from app.domains.course_admin.repository import session_repo as session_repo_mod
    from app.domains.enrollment import repository as enrollment_repo_mod
    from app.domains.learning import repository as learning_repo_mod
    from app.gamification import service as gamification_mod
    from app.progress import service as progress_mod
    from app.users import router as users_router_mod

    recorded_sql: list[str] = []

    async def fake_fetch_all(sql: str, params=()):
        recorded_sql.append(sql)
        if "FROM series_cohort_course" in sql:
            return [{"module_id": 10, "module_name": "M1", "stage_no": 1, "session_id": 101, "session_no": 1, "session_title": "S1", "teaching_status": "scheduled"}]
        return []

    async def fake_fetch_one(sql: str, params=()):
        recorded_sql.append(sql)
        if "FROM series_cohort WHERE series_id" in sql:
            return {"cnt": 2}
        if "FROM sys_user WHERE id" in sql:
            return {"ok": 1}
        if "FROM session_video_play" in sql:
            return {"total_watched_seconds": 120, "total_days": 1, "total_study_seconds": 120, "s": 180}
        if "FROM student_cohort_rel" in sql:
            return {"active_cohorts_count": 4, "cnt": 4}
        if "FROM quiz_answer_session" in sql:
            return {"attempts": 0, "correct": 0, "c": 0}
        if "FROM user_point_log" in sql:
            return {"min1": 0, "min2": 0, "s": 0}
        if "FROM user_badge" in sql:
            return {"c": 0}
        return {"cnt": 0, "s": 0, "c": 0}

    for mod in (
        learning_repo_mod,
        enrollment_repo_mod,
        progress_mod,
        users_router_mod,
        gamification_mod,
        series_admin_repo_mod,
        cohort_repo_mod,
        session_repo_mod,
        tool_calling,
    ):
        if hasattr(mod, "fetch_all"):
            monkeypatch.setattr(mod, "fetch_all", fake_fetch_all)
        if hasattr(mod, "fetch_one"):
            monkeypatch.setattr(mod, "fetch_one", fake_fetch_one)

    async def _run():
        lrepo = learning_repo_mod.StudyRepo()
        assert await lrepo.get_homework_done(user_id, [101, 102]) == set()

        erepo = enrollment_repo_mod.EnrollmentRepo()
        assert await erepo.get_progress_done([8015], user_id) == {}
        mods, done_set = await erepo.get_progress_snapshot(8015, user_id)
        assert len(mods) == 1 and done_set == set()
        assert await erepo.get_refund_by_order_item(123) is None

        sadmin = series_admin_repo_mod.SeriesAdminRepo()
        refs = await sadmin.count_references(3189)
        assert refs == {"cohorts": 2, "orders": 0, "total": 2}

        cadmin = cohort_repo_mod.CohortAdminRepo()
        assert await cadmin.head_teacher_exists(1001) is True
        assert await cadmin.campus_exists(999) is True

        sess_admin = session_repo_mod.SessionAdminRepo()
        assert await sess_admin.room_exists(999) is True

        tools = await tool_calling.list_enabled_tool_metas()
        assert isinstance(tools, list)

        dash = await progress_mod.get_dashboard(user_id, days=7)
        assert dash.total_study_seconds == 120
        assert len(dash.recent_days) == 7
        assert all(d.homework_submitted == 0 and d.exam_submitted == 0 for d in dash.recent_days)

        summary = await users_router_mod.get_my_learning_summary(user=SimpleNamespace(user_id=user_id))
        assert summary["data"]["homework_submitted"] == 0
        assert summary["data"]["exam_submitted"] == 0
        assert summary["data"]["exam_avg_score"] == 0.0

        metrics = await gamification_mod._collect_user_metrics(user_id)
        assert metrics["STUDY_MIN_TOTAL"] == 3
        assert metrics["VOCAB_MASTERED"] == 0
        assert metrics["POST_LIKES_TOTAL"] == 0
        assert metrics["COMMENT_LIKES_TOTAL"] == 0

        study_min = await gamification_mod._user_metric_value(user_id, "WEEKLY", "STUDY_MIN")
        assert study_min == 3
        ranking = await gamification_mod._live_ranking(scope="WEEKLY", dimension="STUDY_MIN", top_n=5)
        assert ranking == []

    asyncio.run(_run())

    for sql in recorded_sql:
        for tbl in RETIRED_TABLES:
            assert tbl not in sql, f"Retired table {tbl} queried via SQL: {sql}"
