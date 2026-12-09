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

## 4. Real Browser Verification (T03+)

Real Playwright Chromium verification against `DEBUG=false` (`:9988` backend + `:3322` frontend + `192.168.85.101` VM stores) is standardized in [verify-bili-study](../.cursor/skills/verify-bili-study/SKILL.md) and its [feature verification map](../.cursor/skills/verify-bili-study/features/README.md).

```powershell
# Optional when bili-study-agent/.venv is absent on the current host:
# $env:EDU_PYTHON = "<path-to-python311-cuda.exe>"

# Full Launch -> Doctor -> Drive (J1-J4) -> Cleanup run:
node .cursor/skills/verify-bili-study/scripts/verify.mjs all

# Drive a single journey when an instance is already running:
node .cursor/skills/verify-bili-study/scripts/verify.mjs doctor --run-id local-check
node .cursor/skills/verify-bili-study/scripts/verify.mjs drive --run-id local-check --journey j2
node .cursor/skills/verify-bili-study/scripts/verify.mjs cleanup --run-id local-check
```

- **Four seeded journeys**: `J1` unauthenticated/student admin guard redirect, `J2` student 4-course (`3189`–`3192`) real MP4 playback (`video.readyState >= 2`, 0 ORB), `J3` admin course compilation & infra panel HTTP `200`, and `J4` manager role boundary (`grayManagerNav` + `admin-users` pre-flight guard + backend `403`).
- **Proof storage & gitignore**: Run artifacts (`summary.json`, `doctor.json`, `console.jsonl`, `network.jsonl`, `screenshots/*.png`) are written to `test-reports/verify-bili-study/<run-id>/` (ignored by `.gitignore`) and preserved across `cleanup`.
