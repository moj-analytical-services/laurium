---
description: "Use when writing, editing, running or fixing tests under tests/. Points to docs/TESTING.md and lists the rules most often missed."
applyTo: "tests/**"
---

# Tests

Before writing or changing a test, read [docs/TESTING.md](../../docs/TESTING.md).

The rules most often missed:

- The test file mirrors the source path: `src/laurium/<package>/<module>.py` is
  tested by `tests/<package>/test_<module>.py`, for example
  `src/laurium/components/load.py` by `tests/components/test_load.py`.
  Every test package has an `__init__.py`.
- Name tests `test_<scenario>_<expected>`, with one behaviour per test.
- Keep tests hermetic: no network, no real AWS, Ollama or other LLM calls, and
  files only under `tmp_path`. Encoder tests need the `encoder` extra.
- Mock with `unittest.mock` at the boundary. Patch where the name is used.
- Never weaken an assertion to make a test pass.
- Run the narrowest scope while iterating (`uv run pytest -q <path>`), then the
  full suite before finishing.

Load the `write-tests` skill when planning tests for a change or diagnosing a
failure.
