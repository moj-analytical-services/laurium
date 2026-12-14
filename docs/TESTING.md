# Testing

How this project tests its code, and what a good test looks like. Tests run
with `pytest`. Mocks come from `unittest.mock`.

Related: [CODING_STANDARDS.md](CODING_STANDARDS.md).

## Running tests

```bash
uv run pytest -q                                          # whole suite
uv run pytest -q tests/components                         # one package
uv run pytest -q tests/components/test_utils.py           # one file
uv run pytest -q tests/components/test_utils.py::test_name
uv run pytest -q -k "prompt and not schema"               # by keyword
uv run pytest -q --lf                                     # last failures only
uv run coverage run -m pytest tests && uv run coverage report  # with coverage
```

With pip + venv, replace `uv run pytest` with `python -m pytest`.

The encoder tests under `tests/encoder_models/` need the optional `encoder`
extra (`uv sync --extra encoder`). `tests/components/test_eval_metrics.py`
also needs scikit-learn from that extra. Without it, collection fails with
`ModuleNotFoundError`.

## Layout

`tests/` mirrors `src/laurium/`. Each module `<name>.py` is tested by
`test_<name>.py` in the matching package:

| Source                                                  | Test                                                       |
| ------------------------------------------------------- | ---------------------------------------------------------- |
| `src/laurium/components/load.py`                        | `tests/components/test_load.py`                            |
| `src/laurium/decoder_models/prompts.py`                 | `tests/decoder_models/test_prompts.py`                     |
| `src/laurium/encoder_models/transformers/fine_tune.py`  | `tests/encoder_models/transformers/test_fine_tune.py`      |

A large module may be split across several focused files. Every test package
has an `__init__.py`, and a test file never imports another test file.

## What a good test looks like

- **One behaviour per test.** Arrange, act, assert. Use plain `assert`.
- **Named for the failure:** `test_<scenario>_<expected>`, so a failing name
  says what broke. Example: `test_repeated_line_breaks_collapse_to_single_lf`.
- **Builds its own inputs.** Small module-level builders with sensible
  defaults, such as `_doc(...)`, keep each test focused on the one field it
  cares about.
- **Hermetic.** No network, no real LLM, AWS or Ollama calls, no credentials,
  and no files outside `tmp_path`.
- **Deterministic.** It doesn't depend on run order, the clock, or another
  test's leftovers.
- **Starts with a docstring and `from __future__ import annotations`.**

Plain test functions are the default. Group them in a `Test<Subject>` class
when that makes a long file easier to read.

```python
"""Tests for regex_convert_vertical_whitespace in components/utils.py."""

from __future__ import annotations

from laurium.components.utils import regex_convert_vertical_whitespace


def test_repeated_line_breaks_collapse_to_single_lf():
    result = regex_convert_vertical_whitespace("a\r\n\n\nb")

    assert result == "a\nb"
```

## What to test

Test the public behaviour of a module. Test a private `_helper` directly only
when it holds real logic.

For each change, cover:

1. The happy path.
1. Empty and missing input: `[]`, `{}`, `None`, missing keys, blank strings.
1. Each branch, including error paths. Assert on raised exceptions with
   `pytest.raises(SomeError, match="...")`.
1. Logged output only when the log line is part of the contract, using `caplog`.

Use `@pytest.mark.parametrize` when the same logic runs over many inputs.

Don't assert on implementation details, the order of mock calls (unless the
order is the behaviour), or log wording that isn't a contract.

## Mocking

Mock at the system boundary, and nowhere else.

Use `unittest.mock` (`patch`, `MagicMock`). Patch the name where it is
**used**, not where it is defined.

Don't mock the code under test or plain data helpers. If a test needs many
mocks to reach its subject, the subject probably does too much.

## Fixing a failing test

1. Re-run only that test with `-x -vv` and read the assertion diff.
2. Decide whether the test or the code is wrong.
3. Never weaken an assertion, or change production behaviour, just to make a
   test pass. If the test's premise is wrong, say so and fix the test
   deliberately.
4. For a flaky test, look for shared module state, ordering, time or unmocked
   I/O.

Bug fixes start with a test that fails for the reported bug and passes after
the fix. The failure must come from the assertion, not from an import or setup
error.

Never update an expected value or fixture just because a test failed. Work out
the correct behaviour first. An expected value copied from the code's own
output can't catch a bug.

A test that something doesn't happen needs data that would trigger it, so the
test can fail. An empty input alone proves nothing.

## Checklist

- \[ \] The test file mirrors the source path and its package has an `__init__.py`.
- \[ \] Names follow `test_<scenario>_<expected>`.
- \[ \] Happy path, edge cases and error paths are covered.
- \[ \] No network, real API or LLM calls, or files outside `tmp_path`.
- \[ \] `uv run pytest -q` passes, and `ruff check` and `ruff format --check` are clean on touched files.
