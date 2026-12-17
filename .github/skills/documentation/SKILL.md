---
name: documentation
description: Use after a code change that may make docs wrong (renamed or removed functions, changed behaviour, config fields, CLI flags, stages, prompts or API calls), when asked to sync or audit the docs, or when a generated doc needs regenerating. Finds the affected docs, rewrites them, and reports what was checked.
---

# Documentation

How to write docs is in `.github/instructions/doc.instructions.md`. This skill
is the procedure for finding and fixing docs that a change has made wrong.

## Where things are documented

| Code | Doc |
| --- | --- |
| Standards | [CODING_STANDARDS.md](../../../docs/CODING_STANDARDS.md), [LOGGING.md](../../../docs/LOGGING.md), [TESTING.md](../../../docs/TESTING.md) |
| `src/<package>/` | Add the owning doc here when one exists. |

## Generated docs

None yet. List each generated doc and its regeneration command here.

## Procedure

1. From the diff, list what changed: renamed or removed names, changed
   behaviour, defaults, config fields, CLI flags, log or file formats.
1. For each item, search `docs/`, `README.md` and `.github/` for it, and read
   the owning doc from the table above. A removal can make prose wrong even
   where no name matches, so read the section, not just the search hits.
1. Rewrite each affected section so it is true now. Delete what became false.
   Don't append a correction beside the old text.
1. Regenerate any generated doc whose inputs changed.
1. Check the links and `file.py::symbol` references you touched still
   resolve.
1. Report every doc you considered as one of: **updated**, **checked and
   clean**, or **not checked** (with the reason). Missing a check is not a
   pass.

## Halt and ask

- The code and the doc disagree and it is unclear which is intended.
- Fixing the doc properly needs restructuring beyond the change. Report it as
  a suggestion instead.
