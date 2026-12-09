# Admin course compile & infra panel

Admin course compile & infra panel allows an administrator to inspect course series, cohorts, modules, sessions, and video knowledge compilation tasks, as well as view live Redis, MongoDB, and learning-event infrastructure metrics.

## Sub-features

- `admin-courses-list` renders the series table on `/admin-courses.html` (`GET /api/admin/courses/series` HTTP `200`).
- `course-compile-panel` navigates into `/admin-course-detail.html?id=3189`, loads cohorts/modules/sessions (`200`), and opens `#videoKnowledgeAdmin` (`GET /api/admin/video-knowledge/tasks` HTTP `200`).
- `infra-snapshot-panel` loads `/admin-infra.html`, verifies `GET /api/admin/infra/snapshot` and `GET /api/knowledge/admin/document-capabilities` (`200`), and refreshes via `#runDemo`.

## How to get to it (user POV)

- Sign in at `/login-register.html` as `adm02test`.
- Navigate to `/admin-courses.html`, click "管理" on series `3189`, and select "班次" to reach `/admin-course-detail.html?id=3189`.
- Click "▶ 视频" on a lesson row to open the compilation panel.
- Open `/admin-infra.html` and click "运行演示" (`#runDemo`).

## Driving it with verify.mjs

Preconditions:

- Admin account `adm02test` exists and series `3189` has at least one cohort, module, and session.

- **Inspect admin courses and compile panel.** Run `node .cursor/skills/verify-bili-study/scripts/verify.mjs drive --journey j3`. `verify.mjs` signs in as `adm02test`, waits for `/admin-dashboard.html` `#view-success`, opens `/admin-courses.html`, opens the `.dd[data-row="3189"]` menu, clicks `admin-course-detail.html?id=3189`, and clicks the first `[data-vid]` button to open `#video-panel` and `#videoKnowledgeAdmin`.
- **Inspect infrastructure panel.** `verify.mjs` opens `/admin-infra.html`, waits for `#view-success` and `#viewer-chip` (`admin`), verifies `200` on `/api/admin/infra/snapshot` and `/api/knowledge/admin/document-capabilities`, then clicks `#runDemo` and confirms a fresh `200` snapshot response.
- **Proof.** `screenshots/j3-admin-courses.png`, `screenshots/j3-course-compile.png`, `screenshots/j3-admin-infra.png`, all core API statuses `200` in `summary.json`, `unexpectedConsoleErrors === 0`, and `orbErrors === 0`.

## Gotchas

- **Known tracked issue (`#15`)**: `admin-infra.html` executes `fetch("demo/verification.json")` after admin auth, and `bili-study-frontend/public/demo/` is currently absent in the repository, producing an HTTP `404` and a single browser console error on `/admin-infra.html` (the UI gracefully falls back in `.catch()`). Do not mask this with a fake file; `verify.mjs` logs exact `/demo/verification.json` matches into `summary.json.known_tracked_issues` (bound to Issue `#15`) while enforcing `0` unexpected console errors everywhere else.
- Wait for `admin-dashboard.html` `#view-success` before navigating away after login so in-flight dashboard metrics requests are not unnecessarily aborted.
