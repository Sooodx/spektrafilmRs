Use `gh` for issues and specs in `Sooodx/spektrafilmRs`. Before the first issue creation each session, verify `gh repo view --json nameWithOwner`: forks can default to upstream. File only in the user's own repo. If the target differs, confirm ownership and destination with the user first.

**PRs as a request surface: no.** For ambiguous `#N` references, try `gh pr view N` before `gh issue view N`.

Read the body, labels and comments. Use heredocs for multiline bodies. Comment with the resolution before closing: `gh issue close --comment` silently drops the comment on already-closed issues.

## Relationships

Use native GitHub sub-issues and blocking dependencies. If `gh` lacks the flags, use `gh api` with the related issue's numeric database `.id`, not its number or node ID. If GitHub lacks the feature, put `Part of #N` or `Blocked by: #N, #M` at the top of the child body.

Start only when all blockers are closed. Check `issue_dependencies_summary.blocked_by` or count only open entries in `blockedBy`. Check fallback links manually.

## /wayfinder

- Keep Notes, Decisions-so-far and Fog in one `wayfinder:map` issue. Label children `wayfinder:<type>` (research, prototype, grilling or task). Without sub-issues, also list children in the map's task list.
- In map order, take the first open, unassigned, unblocked child. Assign it to the driving developer (`@me`) as the session's first write.
- After resolving and closing the child, append a summary and link to Decisions-so-far.
