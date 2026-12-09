---
name: verify-bili-study
description: "Drive and verify Bili-Study v2 end to end in real Playwright Chromium against live DEBUG=false backend (:9988), static clay frontend (:3322), and VM stores. Use before merging T04-T15 PRs or whenever proving real UI, auth guard, video playback, or admin workflow behavior."
disable-model-invocation: true
---

# Verify Bili-Study

Run real-browser Playwright Chromium verification against `Bili-Study v2` (`http://127.0.0.1:3322` proxying to FastAPI `http://127.0.0.1:9988` with `DEBUG=false` and VM stores at `192.168.85.101`).

All commands run from the repository root. Read [features/README.md](./features/README.md) before driving individual journeys.

## Launch

Start the stack via the repository launcher with `DEBUG=false`. If `bili-study-agent/.venv/Scripts/python.exe` does not exist on the machine, set `EDU_PYTHON` in the shell to your Python 3.11 + CUDA interpreter before calling `verify.mjs`. Never hardcode personal drive paths in scripts or docs.

```powershell
node .cursor/skills/verify-bili-study/scripts/verify.mjs launch --run-id <run-id>
```

Launch behavior and readiness gates:
1. Checks TCP ports `9988` and `3322`. If both are up and healthy, marks `launched_by_run: false` in `test-reports/verify-bili-study/.run-state.json` and reuses them; if only one port is open or unhealthy, aborts and instructs you to run `cleanup --force`.
2. Calls `scripts/start-v2.cmd --no-pause` (`DEBUG=false`), which verifies all 5 VM stores (`MySQL`, `Milvus`, `MinIO`, `Neo4j`, `Redis`) and starts backend + Next.js static rewrite server.
3. Polls until both gates pass:
   - `GET http://127.0.0.1:9988/health/ready` returns HTTP `200` with `status === "ready"` (confirming the primary embedding is ready and all 5 `stores.* === true`; optional rerankers may still finish background warmup).
   - `GET http://127.0.0.1:3322/login-register.html` returns HTTP `200`.

## Doctor

Run the read-only health and fixture check whenever starting a session or diagnosing a failure:

```powershell
node .cursor/skills/verify-bili-study/scripts/verify.mjs doctor --run-id <run-id>
```

Doctor checks:
- `GET http://127.0.0.1:9988/health/ready` returns `200` (`status === "ready"`, 5 stores `true`).
- `GET http://127.0.0.1:9988/health/detail` shows `milvus.loaded === true` and `milvus.row_count > 0`.
- `GET http://127.0.0.1:3322/login-register.html` returns `200`.
- `GET http://127.0.0.1:3322/api/series?page=1&page_size=20` returns `200` with all 4 seeded series (`3189`–`3192`).
- `GET http://127.0.0.1:9988/api/auth/me` without a token returns `401` (confirms `DEBUG=false` auth enforcement).
- Real login + `/api/auth/me` succeeds for all three roles when running `doctor` standalone (skipped inside `all` mode because `J1`–`J4` verify all 3 role logins in Chromium within the `/api/auth/login` 10-req/60s rate limit; password `Test@123456`, overridable via `VERIFY_PASSWORD`):
  - `adm02test` -> `admin`
  - `mgr01test` -> `manager`
  - `user000001` -> `student`
- Playwright Chromium binary can launch under `bili-study-frontend/node_modules/playwright` (uses Playwright Chromium when installed, otherwise falls back to standard system `chrome`/`msedge` channel or `PLAYWRIGHT_CHANNEL` / `PLAYWRIGHT_EXECUTABLE_PATH`).

Writes `<report-root>/<run-id>/doctor.json` and exits non-zero if any check fails.

## Drive

Run all 4 seeded user journeys or select a subset (`all`, `j1`, `j2`, `j3`, `j4`):

```powershell
node .cursor/skills/verify-bili-study/scripts/verify.mjs drive --run-id <run-id> --journey all
```

End-to-end wrapper (`launch -> doctor -> drive -> cleanup` with guaranteed teardown):

```powershell
node .cursor/skills/verify-bili-study/scripts/verify.mjs all
```

Core journeys mapped in [features/](./features/README.md):
- `j1` ([auth-guard.md](./features/auth-guard.md)): Unauthenticated redirect from admin pages to `login-register.html?redirect=...` with `0` `/api/admin/*` calls, plus student role denial banner and redirect back to `/dashboard.html`.
- `j2` ([student-video-playback.md](./features/student-video-playback.md)): Student login (`user000001`), course center `3189`–`3192` cover/ORB check, and muted real playback across all 4 MP4 lessons verifying `video.readyState >= 2`, `video.error === null`, `video.duration > 0`, and `/media/*` HTTP `200`/`206`.
- `j3` ([admin-compile-and-infra.md](./features/admin-compile-and-infra.md)): Admin login (`adm02test`), course list (`>= 4`), entering `admin-course-detail.html?id=3189` and opening `#videoKnowledgeAdmin` compilation panel, then opening `admin-infra.html` and triggering `#runDemo` with HTTP `200` on all core APIs.
- `j4` ([manager-role-boundary.md](./features/manager-role-boundary.md)): Manager login (`mgr01test`) to `admin-courses.html`, verifying `grayManagerNav()` disables admin-only nav links, `admin-users.html` blocks `/api/admin/users` pre-flight with honest banner, and direct backend call returns `403`.

## Evidence

Proof artifacts are stored under `test-reports/verify-bili-study/<run-id>/` (gitignored via `**/test-reports/`):
- `summary.json`: Run metadata, `debug_mode: false`, per-journey pass/fail metrics, `unexpected_console_errors`, `orb_errors`, `known_tracked_issues`, and `cleanup` verification.
- `doctor.json`: Read-only readiness and three-role auth check output.
- `console.jsonl`: Browser console messages and uncaught page errors.
- `network.jsonl`: `/api/*`, `/media/*`, `/demo/*`, failed requests, and `>= 400` responses.
- `screenshots/*.png`: Action and result screenshots across all driven journeys.

Proof standards:
- Drive real browser forms, clicks, and video playback; never inject localStorage tokens or call test-only setters to bypass login.
- Capture both action/guard states (e.g., student denial banner before redirect) and final resting states.
- Zero unexpected Console Errors and zero `ERR_BLOCKED_BY_ORB` failures are required to pass.
- Known tracked gaps (such as `admin-infra.html` fetching missing `demo/verification.json` 404 or `learning.html` requesting missing `pilot-material` pack 503, both tracked under Issue `#15`) are never masked by dummy files; they are recorded explicitly in `summary.json.known_tracked_issues` while keeping strict zero-error enforcement on everything else.

## Cleanup

Tear down processes started by the verification run while preserving all proof artifacts:

```powershell
node .cursor/skills/verify-bili-study/scripts/verify.mjs cleanup --run-id <run-id>
```

Cleanup rules:
- Stops backend `:9988`, frontend `:3322`, and workers via `scripts/stop-v2.cmd --no-pause` only when `launched_by_run === true` (or when `--force` is passed).
- Never kills processes by generic image name (`python.exe` / `node.exe`) and never stops the VM stores at `192.168.85.101`.
- Removes `test-reports/verify-bili-study/.run-state.json` and verifies TCP ports `9988` and `3322` are closed.
- Never deletes `test-reports/verify-bili-study/<run-id>/`; records post-cleanup `evidence_preserved` proof into `summary.json`.

## Helpers

- [scripts/verify.mjs](./scripts/verify.mjs): Single Node ESM driver implementing `launch`, `doctor`, `drive`, `cleanup`, and `all`. Uses `bili-study-frontend/node_modules/playwright` via `createRequire` with zero extra dependencies.

## Isolation & Concurrency

Only one local instance can own `:9988` and `:3322` at a time. Do not run parallel `verify.mjs` drives against the same ports; if an unknown instance occupies one of the ports, `launch` refuses to double-drive until `cleanup --force` clears it.

## Maintenance

Use `/maintain-verification-skill` whenever routes, selectors, auth roles, or seeded courses change across T04–T15 so `features/*.md` and `scripts/verify.mjs` stay aligned with the real pages.
