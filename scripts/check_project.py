#!/usr/bin/env python3
"""Repository anti-rot & governance gate for Bili-Study v2.

Checks:
1. Required governance files exist and AGENTS.md stays concise (<= 60 lines).
2. All relative Markdown links in root/docs Markdown files resolve to existing paths.
3. Temporary specs under docs/specs/ stay <= 3, declare `issue: #<id>`, and never linger
   after their bound GitHub Issue is closed.
4. Retired legacy frontend routes, obsolete HTML pages, retired backend domains, and
   hardcoded MOCK_DATA declarations never regress back into the repository.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

MAX_AGENTS_LINES = 60
MAX_ACTIVE_SPECS = 3

REQUIRED_FILES = (
    "CLAUDE.md",
    "AGENTS.md",
    "GLOSSARY.md",
    "README.md",
    "docs/architecture.md",
    "docs/contracts.md",
    "docs/testing.md",
)

FORBIDDEN_PATHS = (
    "bili-study-frontend/src/app/(user)",
    "bili-study-frontend/src/app/(admin)",
    "bili-study-frontend/src/app/admin",
    "bili-study-frontend/refine-layer",
    "bili-study-frontend/public/coupons.html",
    "bili-study-frontend/public/refund.html",
    "bili-study-frontend/public/favorites.html",
    "bili-study-frontend/public/community.html",
    "bili-study-frontend/public/community-post.html",
    "bili-study-frontend/public/admin-mcp.html",
    "bili-study-frontend/public/admin-courses-recycle-proto.html",
    "bili-study-frontend/public/admin-users-refine-proto.html",
    "bili-study-agent/app/domains/trade",
    "bili-study-agent/app/domains/market",
    "bili-study-agent/app/domains/after_sales",
    "bili-study-agent/app/domains/privacy",
    "bili-study-agent/app/domains/analytics",
    "bili-study-agent/app/community",
    "bili-study-agent/app/mcp",
    "bili-study-agent/app/admin/trade_admin",
    "bili-study-agent/app/_archived",
)

MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
ISSUE_REF_RE = re.compile(r"^\s*issue\s*:\s*#?(\d+)\s*$", re.IGNORECASE | re.MULTILINE)
MOCK_DATA_RE = re.compile(r"\b(?:MOCK_DATA|const\s+MOCK_|let\s+MOCK_|var\s+MOCK_)\b")


def _strip_fenced_code(text: str) -> str:
    out: list[str] = []
    in_fence = False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if not in_fence:
            out.append(line)
    return "\n".join(out)


def _query_closed_issues_gh(repo: str) -> set[int]:
    if not shutil.which("gh"):
        return set()
    proc = subprocess.run(
        [
            "gh",
            "issue",
            "list",
            "--repo",
            repo,
            "--state",
            "closed",
            "--limit",
            "200",
            "--json",
            "number",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        return set()
    try:
        items = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return set()
    return {int(item["number"]) for item in items if "number" in item}


def check_governance_files(root: Path) -> list[str]:
    errors: list[str] = []
    for rel in REQUIRED_FILES:
        if not (root / rel).is_file():
            errors.append(f"[governance] missing required file: {rel}")

    agents = root / "AGENTS.md"
    if agents.is_file():
        line_count = len(agents.read_text(encoding="utf-8").splitlines())
        if line_count > MAX_AGENTS_LINES:
            errors.append(
                f"[governance] AGENTS.md has {line_count} lines (limit <= {MAX_AGENTS_LINES})"
            )

    adr_dir = root / "docs" / "adr"
    if not adr_dir.is_dir() or not list(adr_dir.glob("*.md")):
        errors.append("[governance] docs/adr/ must contain at least one ADR markdown file")
    return errors


def check_markdown_links(root: Path) -> list[str]:
    errors: list[str] = []
    md_files: list[Path] = []
    for name in ("AGENTS.md", "GLOSSARY.md", "README.md"):
        p = root / name
        if p.is_file():
            md_files.append(p)
    docs_dir = root / "docs"
    if docs_dir.is_dir():
        md_files.extend(sorted(docs_dir.rglob("*.md")))

    for md_file in md_files:
        content = _strip_fenced_code(md_file.read_text(encoding="utf-8", errors="replace"))
        for raw_target in MD_LINK_RE.findall(content):
            target = raw_target.strip().split()[0].strip("<>")
            if not target or target.startswith(("#", "http://", "https://", "mailto:", "file://")):
                continue
            path_part = target.split("#", 1)[0].split("?", 1)[0]
            if not path_part:
                continue
            resolved = (md_file.parent / path_part).resolve()
            if not resolved.exists():
                rel_md = md_file.relative_to(root).as_posix()
                errors.append(f"[broken-link] {rel_md} -> {target}")
    return errors


def check_specs(root: Path, closed_issues: set[int]) -> list[str]:
    errors: list[str] = []
    specs_dir = root / "docs" / "specs"
    if not specs_dir.is_dir():
        return errors

    spec_files = sorted(specs_dir.glob("*.md"))
    if len(spec_files) > MAX_ACTIVE_SPECS:
        errors.append(
            f"[specs] docs/specs has {len(spec_files)} active specs (limit <= {MAX_ACTIVE_SPECS})"
        )

    for spec in spec_files:
        head = "\n".join(spec.read_text(encoding="utf-8", errors="replace").splitlines()[:20])
        m = ISSUE_REF_RE.search(head)
        if not m:
            errors.append(f"[specs] {spec.name} is missing `issue: #<id>` header")
            continue
        issue_num = int(m.group(1))
        if issue_num in closed_issues:
            errors.append(
                f"[specs] {spec.name} references closed issue #{issue_num}; remove it with git rm"
            )
    return errors


def check_forbidden_regressions(root: Path) -> list[str]:
    errors: list[str] = []
    for rel in FORBIDDEN_PATHS:
        if (root / rel).exists():
            errors.append(f"[regression] retired path re-introduced: {rel}")

    public_dir = root / "bili-study-frontend" / "public"
    if public_dir.is_dir():
        for html_file in sorted(public_dir.glob("*.html")):
            text = html_file.read_text(encoding="utf-8", errors="replace")
            match = MOCK_DATA_RE.search(text)
            if match:
                rel_html = html_file.relative_to(root).as_posix()
                errors.append(
                    f"[mock-data] forbidden mock constant '{match.group(0)}' in {rel_html}"
                )
    return errors


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bili-Study v2 repository governance check.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live GitHub CLI issue status queries.",
    )
    parser.add_argument(
        "--repo",
        default="SHlTbro/Bili-study",
        help="GitHub repository owner/name for closed-issue lookup.",
    )
    parser.add_argument(
        "--closed-issues",
        default="",
        help="Comma-separated closed issue numbers (for offline tests/CI).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])
    root = args.root.resolve()

    closed_issues: set[int] = set()
    if args.closed_issues.strip():
        for token in args.closed_issues.split(","):
            token = token.strip().lstrip("#")
            if token.isdigit():
                closed_issues.add(int(token))
    elif not args.offline:
        closed_issues = _query_closed_issues_gh(args.repo)

    errors: list[str] = []
    errors.extend(check_governance_files(root))
    errors.extend(check_markdown_links(root))
    errors.extend(check_specs(root, closed_issues))
    errors.extend(check_forbidden_regressions(root))

    if errors:
        print("check_project FAILED:")
        for err in errors:
            print(f"  - {err}")
        return 1

    print(f"check_project OK ({root.as_posix()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
