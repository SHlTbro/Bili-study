# Student video playback

Student video playback lets an enrolled learner sign in, browse the 4 seeded courses without broken or ORB-blocked covers, and stream the original MP4 video in each course's learning workspace.

## Sub-features

- `student-login` authenticates `user000001` through `/login-register.html` and lands on `/dashboard.html`.
- `courses-catalog` renders all 4 seeded series (`3189`–`3192`) on `/courses.html` with zero broken `<img>` tags and zero `ERR_BLOCKED_BY_ORB` failures.
- `mp4-playback` loads `<video class="real-video">` on `/learning.html` for every series (`3189`–`3192`, cohorts `8015`–`8018`), reaches `readyState >= 2`, reports `duration > 0` and `error === null`, and receives media HTTP `200`/`206` (supporting both `/media/*` proxy and MinIO presigned `/edu-course/*` URLs).

## How to get to it (user POV)

- Sign in at `/login-register.html` as `user000001`.
- Open `/courses.html` to view the course catalog and click into any series.
- Open `/learning.html?series_id=<id>&cohort_id=<cid>` and play the lesson video.

## Driving it with verify.mjs

Preconditions:

- `user000001` is enrolled in cohorts `8015`–`8018` covering series `3189`–`3192`.
- Original MP4 assets exist on the backend media mount and MinIO/local storage is reachable.

- **Log in and inspect course catalog.** Run `node .cursor/skills/verify-bili-study/scripts/verify.mjs drive --journey j2`. `verify.mjs` signs in as `user000001` and opens `/courses.html`, confirming `.card-link` contains `3189`–`3192`, `brokenImages === 0`, and captures `screenshots/j2-courses.png`.
- **Stream all 4 course MP4s.** For each `(seriesId, cohortId)` pair (`3189/8015` .. `3192/8018`), `verify.mjs` opens `/learning.html?series_id=<sid>&cohort_id=<cid>`, waits for `video.real-video`, sets `muted = true` and `preload = "auto"`, triggers playback, and waits until `readyState >= 2 && duration > 0 && error === null`. It verifies HTTP `200`/`206` on the media response (`resourceType === "media"`, matching `/media/*` or MinIO `/edu-course/*`).
- **Proof.** `screenshots/j2-courses.png`, `screenshots/j2-video-3189.png` .. `screenshots/j2-video-3192.png`, per-video metrics in `summary.json`, media `200`/`206` entries in `network.jsonl`, `unexpectedConsoleErrors === 0`, and `orbErrors === 0`.

## Gotchas

- **Known tracked issue (`#15`)**: `learning.html` requests `GET /api/study/sessions/{id}/pilot-material`, which returns HTTP `503` (`50340`) when the retired `content_packs/one-course-pilot/manifest.json` bundle is absent, producing a `503` network error and `[EAPI] 本课文字材料暂不可用` console entry. `verify.mjs` matches that exact endpoint and message into `summary.json.known_tracked_issues` (bound to Issue `#15`) while keeping strict `0` unexpected console error enforcement for everything else.
- `learning.html` sets `preload="metadata"` on `video.real-video`, so without a real muted `play()` trigger, `readyState` can stay at `1` (`HAVE_METADATA`) instead of `>= 2` (`HAVE_CURRENT_DATA`).
- Always mute the video before calling `play()` in Chromium so browser autoplay policies do not reject playback.
- Bilibili webpage URLs must never appear in `cover_url`; any `ERR_BLOCKED_BY_ORB` fails the journey immediately.
