# Manager role boundary

Manager role boundary ensures an academic manager (`manager`) can operate course management pages, sees admin-only navigation links disabled, is blocked client-side before requesting `/api/admin/users`, and receives HTTP `403` if calling user-admin APIs directly.

## Sub-features

- `manager-course-access` allows `mgr01test` to sign in via `/login-register.html?redirect=%2Fadmin-courses.html` and load series (`200`).
- `manager-nav-graying` disables `admin-users.html` and `admin-dashboard.html` links via `eduGuard.requireAdmin()` (`pointer-events: none`, `opacity: .45`, `title="仅 ADMIN 可用"`).
- `manager-users-guard` blocks `admin-users.html` after `auth/me` returns `manager`, displays the denial banner without issuing `/api/admin/users` requests, while direct backend `GET /api/admin/users` returns HTTP `403`.

## How to get to it (user POV)

- Open `/login-register.html?redirect=%2Fadmin-courses.html` and sign in as `mgr01test`.
- Inspect the top navigation bar on `/admin-courses.html` for grayed-out admin-only links.
- Navigate directly to `/admin-users.html` to observe the client-side role block.

## Driving it with verify.mjs

Preconditions:

- Manager account `mgr01test` exists with role `manager`.

- **Log in to courses and check nav graying.** Run `node .cursor/skills/verify-bili-study/scripts/verify.mjs drive --journey j4`. `verify.mjs` signs in via `?redirect=%2Fadmin-courses.html`, verifies `#tbl-body tr.series-row` loads, and asserts `admin-users.html` and `admin-dashboard.html` anchors have `pointerEvents === "none"`, `opacity <= 0.5`, and `title === "仅 ADMIN 可用"`.
- **Verify client pre-flight block and backend `403`.** `verify.mjs` navigates to `/admin-users.html`, waits for the banner text `该模块仅 ADMIN 可用`, verifies `0` `/api/admin/users*` browser requests were sent, and sends an independent Node HTTP `GET /api/admin/users?page=1&page_size=10` with `mgr01test` token asserting HTTP `403`.
- **Proof.** `screenshots/j4-manager-courses.png`, `screenshots/j4-manager-users-guard.png`, `backendDirectUsersStatus === 403`, `browserUsersApiCalls === 0`, `unexpectedConsoleErrors === 0`, and `orbErrors === 0`.

## Gotchas

- `login-register.html` redirects both `admin` and `manager` to `/admin-dashboard.html` when no `?redirect=` parameter is present, and `admin-dashboard.html` routes hit `require_role([ADMIN])`. Always enter manager journeys through `?redirect=/admin-courses.html` or `/admin-courses.html` directly.
- Running the direct `403` probe outside Playwright prevents an intentional `403` resource error from polluting browser `console.error` telemetry.
