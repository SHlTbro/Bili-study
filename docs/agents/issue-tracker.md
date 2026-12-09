# Issue Tracker

- **Platform:** GitHub Issues via `gh` CLI
- **Repository:** `SHlTbro/Bili-study`
- **Integration branch:** `dev` (release milestones merge into `main`)
- **Dependencies:** Tracked via GitHub native `blocked_by` relationships (`POST /repos/SHlTbro/Bili-study/issues/{number}/dependencies/blocked_by`)

## Common Commands

```powershell
# List open ready-for-agent issues
gh issue list --repo SHlTbro/Bili-study --label ready-for-agent --state open

# Inspect full ticket scope, Allowed write paths, TDD seams, and acceptance criteria
gh issue view <number> --repo SHlTbro/Bili-study

# Claim an issue before branching
gh issue edit <number> --repo SHlTbro/Bili-study --add-assignee @me

# Open PR against dev
gh pr create --repo SHlTbro/Bili-study --base dev --head feat/t<NN>-<slug>
```
