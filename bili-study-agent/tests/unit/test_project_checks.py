"""TDD tests for scripts/check_project.py and scripts/check_branch_scope.py.

Pre-agreed seams:
- CLI entrypoints and pure inspection helpers in `scripts/check_project.py`
  and `scripts/check_branch_scope.py`.
- Filesystem fixtures use real temporary directories (`tmp_path`), with zero
  mocking of internal helpers. Only the external GitHub Issue closed-state
  boundary is injected via a plain set/CLI argument.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[3]
CHECK_PROJECT_SCRIPT = REPO_ROOT / "scripts" / "check_project.py"
CHECK_SCOPE_SCRIPT = REPO_ROOT / "scripts" / "check_branch_scope.py"


def _build_valid_minimal_repo(root: Path) -> None:
    """Create a minimal repository tree that satisfies all governance rules."""
    (root / "CLAUDE.md").write_text("@AGENTS.md\n", encoding="utf-8")
    (root / "AGENTS.md").write_text(
        "# Bili-Study v2\n\nSee [Architecture](docs/architecture.md) and [Glossary](GLOSSARY.md).\n",
        encoding="utf-8",
    )
    (root / "GLOSSARY.md").write_text("# Glossary\n\n**SourceWindow** — test.\n", encoding="utf-8")
    (root / "README.md").write_text("# Bili-Study v2\n\nSee [AGENTS](AGENTS.md).\n", encoding="utf-8")

    (root / "docs" / "adr").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "agents").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "specs").mkdir(parents=True, exist_ok=True)
    (root / "docs" / "architecture.md").write_text(
        "# Architecture\n\nSee [ADR-0001](adr/0001-sample.md).\n", encoding="utf-8"
    )
    (root / "docs" / "contracts.md").write_text("# Contracts\n", encoding="utf-8")
    (root / "docs" / "testing.md").write_text("# Testing\n", encoding="utf-8")
    (root / "docs" / "adr" / "0001-sample.md").write_text("# 0001. Sample\n", encoding="utf-8")
    (root / "docs" / "agents" / "issue-tracker.md").write_text("# Tracker\n", encoding="utf-8")
    (root / "docs" / "specs" / ".gitkeep").write_text("", encoding="utf-8")

    (root / "bili-study-frontend" / "public").mkdir(parents=True, exist_ok=True)
    (root / "bili-study-frontend" / "public" / "dashboard.html").write_text(
        "<!doctype html><html><body>Dashboard</body></html>\n", encoding="utf-8"
    )
    (root / "bili-study-agent" / "app").mkdir(parents=True, exist_ok=True)


def _run_script(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(script), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def test_check_project_passes_on_valid_minimal_repo(tmp_path: Path) -> None:
    _build_valid_minimal_repo(tmp_path)
    res = _run_script(CHECK_PROJECT_SCRIPT, "--root", str(tmp_path), "--offline")
    assert res.returncode == 0, f"expected 0, got {res.returncode}\nstdout={res.stdout}\nstderr={res.stderr}"


def test_check_project_fails_on_broken_markdown_link(tmp_path: Path) -> None:
    _build_valid_minimal_repo(tmp_path)
    (tmp_path / "docs" / "architecture.md").write_text(
        "# Architecture\n\nBroken ref: [Ghost](adr/9999-missing.md)\n",
        encoding="utf-8",
    )
    res = _run_script(CHECK_PROJECT_SCRIPT, "--root", str(tmp_path), "--offline")
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert "9999-missing.md" in combined


def test_check_project_fails_on_closed_issue_spec(tmp_path: Path) -> None:
    _build_valid_minimal_repo(tmp_path)
    (tmp_path / "docs" / "specs" / "t01.md").write_text(
        "---\nissue: #1\n---\n# T01 Spec\n",
        encoding="utf-8",
    )
    res = _run_script(
        CHECK_PROJECT_SCRIPT,
        "--root",
        str(tmp_path),
        "--offline",
        "--closed-issues",
        "1,2",
    )
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert "t01.md" in combined and "#1" in combined


def test_check_project_fails_when_active_specs_exceed_limit(tmp_path: Path) -> None:
    _build_valid_minimal_repo(tmp_path)
    for idx in range(1, 5):
        (tmp_path / "docs" / "specs" / f"t0{idx}.md").write_text(
            f"---\nissue: #{idx + 10}\n---\n# Spec {idx}\n",
            encoding="utf-8",
        )
    res = _run_script(CHECK_PROJECT_SCRIPT, "--root", str(tmp_path), "--offline")
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert "docs/specs" in combined


@pytest.mark.parametrize(
    ("rel_path", "content", "expected_marker"),
    [
        ("bili-study-frontend/src/app/(user)/page.tsx", "export default function P(){return null}\n", "(user)"),
        ("bili-study-frontend/public/coupons.html", "<html></html>\n", "coupons.html"),
        ("bili-study-frontend/public/dashboard.html", "<script>const MOCK_DATA = [1];</script>\n", "MOCK_DATA"),
        ("bili-study-agent/app/domains/trade/order.py", "x = 1\n", "trade"),
    ],
)
def test_check_project_blocks_legacy_regressions_and_mock_data(
    tmp_path: Path, rel_path: str, content: str, expected_marker: str
) -> None:
    _build_valid_minimal_repo(tmp_path)
    target = tmp_path / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")

    res = _run_script(CHECK_PROJECT_SCRIPT, "--root", str(tmp_path), "--offline")
    assert res.returncode != 0
    combined = res.stdout + res.stderr
    assert expected_marker in combined


def test_check_branch_scope_allows_whitelisted_and_blocks_out_of_scope() -> None:
    allowed = "bili-study-agent/app/ai_engine/**,bili-study-agent/tests/integration/test_harness_l0_l1.py"
    ok = _run_script(
        CHECK_SCOPE_SCRIPT,
        "--allowed",
        allowed,
        "--changed",
        "bili-study-agent/app/ai_engine/harness.py,bili-study-agent/tests/integration/test_harness_l0_l1.py",
    )
    assert ok.returncode == 0, f"expected 0, got {ok.returncode}\nstdout={ok.stdout}\nstderr={ok.stderr}"

    bad = _run_script(
        CHECK_SCOPE_SCRIPT,
        "--allowed",
        allowed,
        "--changed",
        "bili-study-agent/app/ai_engine/harness.py,bili-study-agent/app/main.py",
    )
    assert bad.returncode != 0
    combined = bad.stdout + bad.stderr
    assert "bili-study-agent/app/main.py" in combined


def test_check_branch_scope_parses_issue_markdown_shorthand(tmp_path: Path) -> None:
    issue_md = tmp_path / "issue6.md"
    issue_md.write_text(
        "## What to build\nDemo\n\n"
        "## Allowed write paths (Write-Lock Scope)\n"
        "- `bili-study-agent/app/ai_engine/schemas.py, harness.py, semantic_cache.py, "
        "bili-study-agent/tests/integration/test_harness_l0_l1.py`\n\n"
        "## Pre-agreed TDD Seams\nDemo\n",
        encoding="utf-8",
    )
    ok = _run_script(
        CHECK_SCOPE_SCRIPT,
        "--issue-file",
        str(issue_md),
        "--changed",
        "bili-study-agent/app/ai_engine/harness.py,bili-study-agent/app/ai_engine/semantic_cache.py",
    )
    assert ok.returncode == 0, f"stdout={ok.stdout}\nstderr={ok.stderr}"

    bad = _run_script(
        CHECK_SCOPE_SCRIPT,
        "--issue-file",
        str(issue_md),
        "--changed",
        "bili-study-frontend/public/learning.html",
    )
    assert bad.returncode != 0
    assert "bili-study-frontend/public/learning.html" in (bad.stdout + bad.stderr)
