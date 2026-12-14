---
description: "Use when writing, editing or reviewing Python in this repo. Points to the coding and logging standards in docs/ and lists the rules most often missed."
applyTo: "**/*.py"
---

# Python

Before writing or reviewing Python, read the section you need in:

- [docs/CODING_STANDARDS.md](../../docs/CODING_STANDARDS.md): style, types,
  exceptions, docstrings, config.
- [docs/LOGGING.md](../../docs/LOGGING.md): logger names, message format,
  levels.

The rules most often missed:

- Use f-strings everywhere, including inside `logger.*` calls
  (see docs/CODING_STANDARDS.md).
- Use 3.12+ types (`list[str]`, `str | None`), never `typing.List` or `Optional`.
  Type every public signature, and don't use `Any` without a reason.
- Every `except` logs or re-raises. Never write a silent or bare `except`.
- Don't use `print()` in library code.
- Name loggers as set out in docs/LOGGING.md. Messages use lower-case
  `key=value` pairs.
- Take settings as function or class parameters; don't read `os.environ` in
  business logic (see docs/CODING_STANDARDS.md).
- Comments say why, not what. Don't put ticket or PR references in code.
- Don't add a `*,` keyword-only marker unless it is really needed.

Load the `write-tests` skill before writing or changing tests. Load the
`review-changes` skill when reviewing a change.
