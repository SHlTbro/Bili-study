# 0007. Isolate Mastery Tracking Under app/domains/review/mastery Subpackage

We place the `pyBKT` mastery tracker, `py-fsrs` spaced-repetition scheduler, and MP-MRP `RemediationPath` planner inside `bili-study-agent/app/domains/review/mastery/` instead of overwriting `app/domains/review/`. The existing `app/domains/review/` package owns student course star-rating reviews (`course_review`) and active `/api/courses/{id}/reviews` routes.

## Considered Options
- Replace `app/domains/review/` in place: rejected because it breaks existing course-detail rating routes and mixes unrelated aggregates.
- Create a brand-new top-level directory outside `app/domains/`: rejected to keep domain packages cohesive under `app/domains/`.

## Consequences
- Mastery routes live under `/api/review/mastery/*` while existing `/api/courses/{id}/reviews` routes remain unaffected.
- BKT updates receive `hint_level` discounts from `EduHarness` and combine with FSRS retrievability for remediation pruning.
