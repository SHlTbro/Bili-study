# Bili-Study v2 verification map

This directory is the maintained source for verifying the user-facing behavior of `Bili-Study v2`. Read this index before driving the app, then follow the matching feature recipe.

## Baseline preconditions

- Start the stack with `DEBUG=false` via `node .cursor/skills/verify-bili-study/scripts/verify.mjs launch --run-id <run-id>` (set `EDU_PYTHON` if `bili-study-agent/.venv/Scripts/python.exe` is absent).
- Ensure VM stores at `192.168.85.101` (`MySQL`, `Milvus`, `MinIO`, `Neo4j`, `Redis`) are reachable and clean `bili_study_v2` data is seeded (courses `3189`–`3192`, cohorts `8015`–`8018`).
- Use the three clean seeded roles (default password `Test@123456`):
  - Admin: `adm02test`
  - Manager: `mgr01test`
  - Student: `user000001` (enrolled in all 4 courses `3189`–`3192`)
- Run `node .cursor/skills/verify-bili-study/scripts/verify.mjs doctor --run-id <run-id>` and require all checks to pass before driving.
- Never double-drive an instance owned by another session when ports `9988`/`3322` are in a partial or unhealthy state.

## Driving conventions

- Start each journey in a fresh `BrowserContext` (`1440x900`) so `localStorage` tokens never leak across roles.
- Drive through real UI elements (`#li-id`, `#li-pwd`, `#login-btn`, `.card-link`, `.dd-btn`, `video.real-video`, `#runDemo`) and real browser navigation.
- Prefer stable DOM IDs, ARIA roles, data attributes (`[data-row]`, `[data-vid]`), and URL paths over brittle layout coordinates.
- Record all console messages, page errors, failed requests, and `/api/*`, `/media/*`, `/demo/*` HTTP statuses under `test-reports/verify-bili-study/<run-id>/`.
- Keep all proof artifacts after `cleanup`; never delete `test-reports/verify-bili-study/<run-id>/` during teardown.

## Proof and skip reporting

- Capture both action/transition evidence (e.g., denial banners, dropdown selection) and resting results.
- Every UI journey requires at least one full screenshot in `screenshots/`, zero `unexpectedConsoleErrors`, and zero `orbErrors`.
- Do not fabricate missing static files to silence a 404. Record confirmed tracked defects in `summary.json.known_tracked_issues` and document them in the feature's `Gotchas`.
- If a precondition is missing in seed data, fail the journey and record the missing precondition; never weaken assertions to pass.

## Feature entry contract

Each feature file starts with an H1 title and one paragraph describing the user-visible behavior, followed by exactly four H2 sections in order:

1. `Sub-features`
2. `How to get to it (user POV)`
3. `Driving it with verify.mjs`
4. `Gotchas`

## Features

- [Auth guard & role redirect](./auth-guard.md) covers unauthenticated admin redirects (`0` leaked `/api/admin/*` calls) and student denial banner + redirect.
- [Student video playback](./student-video-playback.md) covers student login, course center cover rendering, and real MP4 playback across all 4 courses (`3189`–`3192`).
- [Admin course compile & infra panel](./admin-compile-and-infra.md) covers admin course compilation inspection (`3189`) and live Redis/Mongo/event-stream infra snapshot checks.
- [Manager role boundary](./manager-role-boundary.md) covers manager login, disabled admin-only nav links, pre-flight blocking on `admin-users.html`, and backend `403` enforcement.
