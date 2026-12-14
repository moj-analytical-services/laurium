---
description: "Use when writing or editing documentation under docs/ or the README. How the docs are written and kept current."
applyTo: "docs/**,README.md"
---

# Documentation

The docs in `docs/` are written for people. Keep them accurate, current and
short.

- Describe the system as it is, in the present tense. Avoid "now",
  "previously", "no longer" and change narrative. Git holds the history.
- When behaviour changes, rewrite the affected section and delete what became
  false. Don't append a correction beside an outdated claim.
- Link to the doc that owns a topic instead of copying it. Each topic has one
  home: standards in `CODING_STANDARDS.md`, `LOGGING.md` and `TESTING.md`,
  and the architecture in `ARCHITECTURE.md`.
- Cite code by name (`src/laurium/<package>/<module>.py::function_name`), not by
  line number.
- Commands in docs must run as written. Run a command before documenting it,
  or mark it as unverified.
- Trace every claim to the code. A doc that describes a proposed or unbuilt
  feature must say so.
- Don't put ticket, epic or PR references in docs.
- Use UK spelling. Keep tables narrow, and use a list when a table would only
  map names to links.
- Use Mermaid when a flow or state diagram is clearer than prose.
- A narrow change stays narrow. Report wider restructuring as a suggestion
  rather than doing it.
