# Auth guard & role redirect

Auth guard ensures unauthenticated visitors cannot reach admin pages or trigger admin API calls, and non-admin learners are shown a clear denial banner before being redirected back to the student dashboard.

## Sub-features

- `unauth-admin-redirect` redirects visitors without a token from any `admin-*.html` page to `/login-register.html?redirect=<path>` with zero `/api/admin/*` requests.
- `student-admin-denial` shows the red denial banner ("无管理权限") when a `student` user opens an admin page and redirects back to `/dashboard.html`.

## How to get to it (user POV)

- Open `/admin-courses.html`, `/admin-infra.html`, or `/admin-users.html` directly in a clean browser session without logging in.
- Log in as student `user000001` at `/login-register.html`, then navigate directly to `/admin-courses.html`.

## Driving it with verify.mjs

Preconditions:

- Backend `:9988` (`DEBUG=false`) and frontend `:3322` pass `doctor`.
- Student account `user000001` exists with password `Test@123456`.

- **Verify unauthenticated redirects.** Run `node .cursor/skills/verify-bili-study/scripts/verify.mjs drive --journey j1`. In a fresh `BrowserContext`, `verify.mjs` visits `/admin-courses.html`, `/admin-infra.html`, and `/admin-users.html`. Each immediately redirects to `/login-register.html?redirect=%2Fadmin-...` with `0` `/api/admin/*` calls recorded in `network.jsonl`.
- **Verify student role denial.** In a second `BrowserContext`, `verify.mjs` fills `#li-id` (`user000001`) and `#li-pwd`, clicks `#login-btn`, waits for `/dashboard.html`, then visits `/admin-courses.html`. The banner containing `无管理权限` appears (captured in `screenshots/j1-student-denied-banner.png`) before redirecting to `/dashboard.html`.
- **Proof.** `screenshots/j1-unauth-redirect.png`, `screenshots/j1-student-denied-banner.png`, `unexpectedConsoleErrors === 0`, and `orbErrors === 0`.

## Gotchas

- `edu-guard.js` redirects student users after a `1200ms` `setTimeout`, so wait for the denial banner text before asserting the final `/dashboard.html` URL.
- Only `DEBUG=false` guarantees strict `401` and role rejection; `doctor` verifies `GET /api/auth/me` without a token returns `401` first.
