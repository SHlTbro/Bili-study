# Testing & Verification Policy (`Bili-Study v2`)

> Evergreen verification reference for TDD seams, local test commands, and PR merge gates.

## 1. TDD Seam Discipline

1. **Pre-agree public seams before writing tests**: Test public HTTP endpoints, Python `Protocol` contracts, CLI exit codes, and pure domain functions; do not test private helpers or mock internal classes.
2. **Mock at system boundaries only**: Mocks are permitted strictly for external cloud LLM HTTP calls, clock/RNG seeds, and external CLI subprocesses (`faster-whisper`, `mineru-kit`). MySQL, Redis, Neo4j, and pure domain algorithms run against real test databases or real data structures.
3. **One behavior per Red → Green cycle**: Write one failing test verified against an independent source of truth (hand-computed example, known graph cycle, or literal response envelope), then write the minimal code to pass.
4. **No test pollution**: Always pass `--noconftest` for targeted unit/video regressions so shared fixtures never wipe live VM Redis state.

## 2. Standard Verification Commands

```powershell
# 1. Repository governance & anti-rot checks
python scripts/check_project.py

# 2. Branch write-scope guard against origin/dev
python scripts/check_branch_scope.py --issue <number>

# 3. Backend unit & targeted pure tests (from bili-study-agent/)
$env:PYTHONPATH = "."
$env:DEBUG = "true"
$env:MYSQL_PASSWORD = "ci-placeholder-password"
$env:LLM_API_KEY = "ci-placeholder-key"
pytest tests/unit --noconftest -q

# 4. Frontend production build check (from bili-study-frontend/)
npm run build
```

## 3. Five PR Merge Gates (Required for `dev`)

1. **Automated Tests**: All unit/integration TDD tests pass with zero newly added skips or xfails.
2. **Anti-Rot Governance**: `python scripts/check_project.py` exits `0` (broken doc links, expired specs, legacy React regressions, forbidden `MOCK_DATA`).
3. **Real Runtime / Browser Evidence**: Any ticket touching APIs or UI runs real `DEBUG=false` verification (Playwright probe from T03 onwards) with screenshots/logs attached to the PR.
4. **Adversarial & Dual-Axis Review**: Core tickets (T04–T14) pass `/interrogate` and `/code-review` (Standards + Spec).
5. **Cleanup**: Close the linked GitHub Issue, `git rm` any temporary `docs/specs/t<NN>.md` in the same PR, and remove merged branches/worktrees.
