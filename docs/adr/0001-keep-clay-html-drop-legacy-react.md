# 0001. Keep Clay-Style Static HTML Frontend and Drop Legacy React Routes

We standardize the frontend on the clay/candy-styled static HTML pages (`bili-study-frontend/public/*.html` + `public/theme.css` + `public/edu-api.js`) and remove the legacy Next.js App Router pages (`src/app/(user)`, `src/app/(admin)`, `src/app/admin`, `refine-layer`) together with 8 obsolete e-commerce/community/prototype pages. The minimal Next.js shell is kept solely for `/` redirect, `404` fallback, and same-origin `/api/*` + `/media/*` rewrites to FastAPI `:9988`.

## Considered Options
- Maintain dual React App Router and static HTML pages: rejected because routes diverged visually and functionally, causing broken links and duplicate state management.
- Rewrite all 19 clay-style HTML pages in React: rejected as unnecessary churn with zero thesis contribution.

## Consequences
- Future UI work (`learning.html`, `practice.html`, `knowledge-graph.html`, `edu-nav.js`) targets `public/*.html` directly.
- Re-introducing `src/app/(user)` or `src/app/(admin)` is blocked by `scripts/check_project.py`.
