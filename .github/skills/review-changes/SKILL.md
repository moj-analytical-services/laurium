---
name: review-changes
description: Use when reviewing a branch, diff or working-tree change. Read-only procedure that reports substantiated findings with severity and a verdict.
---

# Review changes
1. Confirm requested base branch and specification path; if missing, state the limitation.
2. Use read-only Git inspection: `git status --short`; `git diff --merge-base main HEAD` (or the named base); `git diff --cached`; `git diff`; inspect relevant untracked files without changing them. The branch comparison omits uncommitted changes, so inspect both.
3. Read changed functions and their callers, relevant tests and architecture constraints.
4. Build a criterion-by-criterion view: implemented, partly implemented, not covered, unclear.
5. Check security, data validation, error paths, compatibility and negative tests.
6. Run safe, already-configured checks only when authorised; record checks not run.
7. Report **substantiated** findings with severity, location, evidence and suggested correction. Keep stylistic preferences separate from defects.
8. Provide a reasoned verdict: APPROVE, REQUEST CHANGES or NEEDS INVESTIGATION. Do not edit files or merge.
9. Structure the report with the headings in `.github/templates/review-report.md` and reply in chat.
