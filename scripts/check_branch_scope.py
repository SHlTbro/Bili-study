#!/usr/bin/env python3
"""Branch write-lock scope guard for Bili-Study v2.

Validates that changed files on the current feature branch stay strictly inside
the `Allowed write paths` declared by the ticket (from --allowed, --issue-file,
or --issue via `gh`).
"""
from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

SECTION_HEADER_RE = re.compile(r"^##\s+Allowed write paths.*$", re.IGNORECASE | re.MULTILINE)
NEXT_SECTION_RE = re.compile(r"^##\s+", re.MULTILINE)
PARENS_NOTE_RE = re.compile(r"\s*[\(（][^\)）]*[\)）]")

EVERGREEN_DOC_PATTERNS = (
    "docs/architecture.md",
    "docs/contracts.md",
    "docs/testing.md",
    "docs/adr/**",
    "docs/specs/**",
    "GLOSSARY.md",
)


def _normalize(path_str: str) -> str:
    return path_str.strip().strip("`").replace("\\", "/").lstrip("./")


def parse_allowed_patterns_from_body(body: str) -> list[str]:
    """Extract and expand write-lock path patterns from an Issue Markdown body."""
    m = SECTION_HEADER_RE.search(body)
    if not m:
        return []
    rest = body[m.end() :]
    nxt = NEXT_SECTION_RE.search(rest)
    section = rest[: nxt.start()] if nxt else rest

    raw_items: list[str] = []
    for line in section.splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        cleaned = re.sub(r"^[-*]\s+", "", cleaned).strip()
        cleaned = cleaned.strip("`")
        cleaned = PARENS_NOTE_RE.sub("", cleaned)
        for piece in cleaned.split(","):
            piece = _normalize(piece)
            if piece:
                raw_items.append(piece)

    expanded: list[str] = []
    last_dir = ""
    for item in raw_items:
        if "/" in item:
            parent = item.rsplit("/", 1)[0]
            last_dir = parent
            expanded.append(item)
        elif last_dir:
            expanded.append(f"{last_dir}/{item}")
        else:
            expanded.append(item)
    return expanded


def matches_any(file_path: str, patterns: list[str]) -> bool:
    norm_file = _normalize(file_path)
    for raw_pat in patterns:
        pat = _normalize(raw_pat)
        if not pat:
            continue
        if pat.endswith("/**"):
            prefix = pat[:-3].rstrip("/")
            if norm_file == prefix or norm_file.startswith(prefix + "/"):
                return True
        elif pat.endswith("/"):
            if norm_file.startswith(pat):
                return True
        elif fnmatch.fnmatch(norm_file, pat):
            return True
    return False


def _git_changed_files(base: str, root: Path) -> list[str]:
    proc = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...HEAD"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git diff failed: {proc.stderr.strip()}")
    return [_normalize(line) for line in proc.stdout.splitlines() if line.strip()]


def _fetch_issue_body(issue_num: int, repo: str) -> str:
    proc = subprocess.run(
        ["gh", "issue", "view", str(issue_num), "--repo", repo, "--json", "body", "-q", ".body"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"gh issue view #{issue_num} failed: {proc.stderr.strip()}")
    return proc.stdout


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate changed files against ticket write-lock scope.")
    parser.add_argument("--allowed", default="", help="Comma-separated allowed path/glob patterns.")
    parser.add_argument("--issue-file", type=Path, help="Local Markdown file containing an Issue body.")
    parser.add_argument("--issue", type=int, help="GitHub Issue number to fetch via gh CLI.")
    parser.add_argument("--repo", default="SHlTbro/Bili-study", help="GitHub repository owner/name.")
    parser.add_argument("--changed", default="", help="Comma-separated changed file paths (skips git diff).")
    parser.add_argument("--base", default="origin/dev", help="Base git ref for diffing.")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Repository root directory.",
    )
    parser.add_argument(
        "--allow-docs",
        action="store_true",
        help="Also allow evergreen docs (docs/architecture.md, contracts.md, testing.md, adr, specs, GLOSSARY).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv if argv is not None else sys.argv[1:])

    patterns: list[str] = []
    if args.allowed.strip():
        patterns.extend([_normalize(p) for p in args.allowed.split(",") if p.strip()])
    elif args.issue_file:
        patterns.extend(parse_allowed_patterns_from_body(args.issue_file.read_text(encoding="utf-8")))
    elif args.issue is not None:
        patterns.extend(parse_allowed_patterns_from_body(_fetch_issue_body(args.issue, args.repo)))
    else:
        print("check_branch_scope FAILED: specify one of --allowed, --issue-file, or --issue")
        return 2

    if not patterns:
        print("check_branch_scope FAILED: no allowed write paths resolved")
        return 2

    if args.allow_docs:
        patterns.extend(EVERGREEN_DOC_PATTERNS)

    if args.changed.strip():
        changed_files = [_normalize(p) for p in args.changed.split(",") if p.strip()]
    else:
        changed_files = _git_changed_files(args.base, args.root.resolve())

    violations = [f for f in changed_files if not matches_any(f, patterns)]
    if violations:
        print("check_branch_scope FAILED — out-of-scope files:")
        for v in violations:
            print(f"  - {v}")
        print(f"Allowed patterns: {patterns}")
        return 1

    print(f"check_branch_scope OK ({len(changed_files)} changed files verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
