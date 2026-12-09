"""T02 Seam 5: scripts/start-v2.cmd and scripts/stop-v2.cmd contract tests."""
from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
START_CMD = REPO_ROOT / "scripts" / "start-v2.cmd"
STOP_CMD = REPO_ROOT / "scripts" / "stop-v2.cmd"

FORBIDDEN_STRINGS = (
    "docker",
    "Docker Desktop",
    "prisma-ai-redis-container-1",
    r"Z:\anaconda3\envs\kb311",
)


def test_start_v2_cmd_avoids_docker_desktop_and_enforces_v2_contract() -> None:
    assert START_CMD.is_file(), f"Missing {START_CMD}"
    text = START_CMD.read_text(encoding="utf-8", errors="strict")
    lowered = text.lower()
    for bad in FORBIDDEN_STRINGS:
        assert bad.lower() not in lowered, f"Forbidden reference {bad!r} in start-v2.cmd"

    assert "EDU_PYTHON" in text
    assert r"bili-study-agent\.venv\Scripts\python.exe" in text
    assert "DEBUG=false" in text
    assert "/health/ready" in text
    assert "/login-register.html" in text
    assert "r2.status_code==200" in text
    assert "standalone" not in lowered
    assert "'dev','-H','127.0.0.1','-p','3322'" in text or "next dev -H 127.0.0.1 -p 3322" in text
    assert "--no-pause" in text


def test_stop_v2_cmd_avoids_docker_and_stops_host_ports() -> None:
    assert STOP_CMD.is_file(), f"Missing {STOP_CMD}"
    text = STOP_CMD.read_text(encoding="utf-8", errors="strict")
    lowered = text.lower()
    for bad in FORBIDDEN_STRINGS:
        assert bad.lower() not in lowered, f"Forbidden reference {bad!r} in stop-v2.cmd"

    assert "9988" in text
    assert "3322" in text
    assert "--no-pause" in text
