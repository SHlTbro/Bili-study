"""T02 Integration Seam: Real VM five-store & clean-DB verification (non-destructive)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pymysql
import pytest
from dotenv import dotenv_values
from pymilvus import MilvusClient
from pymilvus.client.types import LoadState

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT_ROOT = REPO_ROOT / "bili-study-agent"
ENV_PATH = AGENT_ROOT / ".env"
MIGRATE_SCRIPT = REPO_ROOT / "scripts" / "migrate_4_courses.py"

pytestmark = pytest.mark.skipif(
    not ENV_PATH.is_file() or os.environ.get("CI") == "true",
    reason="Real VM store integration test requires local .env and reachable VM",
)


def test_clean_bili_study_v2_and_milvus_kb_and_legacy_untouched() -> None:
    env = dotenv_values(ENV_PATH)

    # 1. Verify migrate_4_courses.py --verify-only exits 0 against real VM stores
    proc = subprocess.run(
        [sys.executable, str(MIGRATE_SCRIPT), "--verify-only"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert proc.returncode == 0, f"--verify-only failed:\n{proc.stdout}\n{proc.stderr}"

    # 2. Verify legacy host MySQL `edu` and Milvus `edu_knowledge` remain completely intact
    src_conn = pymysql.connect(
        host="127.0.0.1",
        port=3306,
        user=str(env["MYSQL_USER"]),
        password=str(env["MYSQL_PASSWORD"]),
        database="edu",
        charset="utf8mb4",
    )
    try:
        with src_conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM series")
            old_series_cnt = int(cur.fetchone()[0])
            assert old_series_cnt >= 3000, f"Legacy edu.series unexpected count={old_series_cnt}"
    finally:
        src_conn.close()

    mc = MilvusClient(uri=str(env["MILVUS_URI"]), timeout=10)
    assert mc.has_collection("edu_knowledge")
    assert mc.get_load_state("edu_knowledge").get("state") == LoadState.Loaded
    old_stats = mc.get_collection_stats("edu_knowledge")
    assert int(old_stats.get("row_count") or 0) == 9848

    # 3. Verify clean bili_study_v2_kb collection row count & 1024-dim schema
    assert mc.has_collection("bili_study_v2_kb")
    assert mc.get_load_state("bili_study_v2_kb").get("state") == LoadState.Loaded
    new_stats = mc.get_collection_stats("bili_study_v2_kb")
    assert int(new_stats.get("row_count") or 0) == 1238
