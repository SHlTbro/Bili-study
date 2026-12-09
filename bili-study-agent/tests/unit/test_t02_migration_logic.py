"""T02 Seam 2: Pure migration contract & validation tests for scripts/migrate_4_courses.py."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MIGRATE_SCRIPT = REPO_ROOT / "scripts" / "migrate_4_courses.py"


def _load_module():
    assert MIGRATE_SCRIPT.is_file(), f"Missing {MIGRATE_SCRIPT}"
    spec = importlib.util.spec_from_file_location("migrate_4_courses", MIGRATE_SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules["migrate_4_courses"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_expected_accounts_and_series_constants() -> None:
    mod = _load_module()
    assert mod.TARGET_SERIES_IDS == (3189, 3190, 3191, 3192)
    accounts = mod.EXPECTED_ACCOUNTS
    assert len(accounts) == 8
    by_role = {"admin": [], "manager": [], "student": []}
    for acc in accounts:
        by_role[acc["role"]].append(acc["username"])
    assert by_role["admin"] == ["adm02test"]
    assert by_role["manager"] == ["mgr01test", "mgr02test"]
    assert by_role["student"] == ["user000001", "student02", "student03", "student04", "student05"]


def test_sanitize_cover_url_strips_bilibili_webpage_urls() -> None:
    mod = _load_module()
    assert mod.sanitize_cover_url("https://www.bilibili.com/video/BV1jPJP6REKS/") is None
    assert mod.sanitize_cover_url("http://bilibili.com/video/BV1xx/") is None
    assert mod.sanitize_cover_url("https://b23.tv/abc123") is None
    assert mod.sanitize_cover_url(None) is None
    assert mod.sanitize_cover_url("") is None
    assert mod.sanitize_cover_url("/assets/covers/3189.png") == "/assets/covers/3189.png"
    assert mod.sanitize_cover_url("minio://edu-course/covers/3189.jpg") == "minio://edu-course/covers/3189.jpg"


def test_validate_migration_report_catches_violations() -> None:
    mod = _load_module()
    good_report = {
        "table_count": 40,
        "forbidden_tables": [],
        "series_ids": [3189, 3190, 3191, 3192],
        "bad_cover_urls": [],
        "accounts": [
            {"username": "adm02test", "role": "admin"},
            {"username": "mgr01test", "role": "manager"},
            {"username": "mgr02test", "role": "manager"},
            {"username": "user000001", "role": "student"},
            {"username": "student02", "role": "student"},
            {"username": "student03", "role": "student"},
            {"username": "student04", "role": "student"},
            {"username": "student05", "role": "student"},
        ],
        "student_enrollment_count": 20,
        "milvus_collection": "bili_study_v2_kb",
        "milvus_loaded": True,
        "milvus_row_count": 1238,
        "milvus_dim": 1024,
        "milvus_series_ids": [3189, 3190, 3191, 3192],
    }
    assert mod.validate_migration_report(good_report) == []

    bad = dict(good_report, table_count=41, forbidden_tables=["order"], bad_cover_urls=["https://www.bilibili.com/video/BV1"])
    errors = mod.validate_migration_report(bad)
    assert len(errors) >= 3
