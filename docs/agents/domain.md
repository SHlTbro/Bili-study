# Domain Documentation Layout

- **Layout:** Single-context repository
- **Glossary:** Root `GLOSSARY.md`
- **Architecture Decision Records:** `docs/adr/NNNN-<slug>.md`
- **Evergreen Technical Docs:** `docs/architecture.md`, `docs/contracts.md`, `docs/testing.md` (edit in place; never create versioned copies like `architecture-v2.md`)
- **Ephemeral Specs:** `docs/specs/t<NN>.md` (optional, max 3 active concurrently, must declare `issue: #<id>` in frontmatter, must be `git rm`'d in the closing PR)

## ADR Lifecycle
Write an ADR only when a decision is hard to reverse, needs context beyond the code, and involves a real trade-off. If a decision is superseded, write a new ADR capturing the prior choice under `Considered Options`, then `git rm` the superseded ADR so agents never read stale rules.
