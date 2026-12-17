# Coding Standards

How this project writes Python. Checked at code review. Existing code that
predates a rule is not retroactively flipped — change it only when already
editing the surrounding code.

Related: [LOGGING.md](LOGGING.md) for log message format.


______________________________________________________________________

## Data
- It should be easy for others to change parameters and data without needing to understand the full codebase.
- Where possible, it’s best practice to use lookup/reference files as much as possible, rather than hard-coding variables. An alternative approach is to store all parameters in one script, making it easy for the variables to be located and updated.
- Small data files that are not MoJ data can be committed to the Github repo (e.g. parameters, csvs containing assumptions, mock data for unit tests, lookup tables) - these should be stored in a ‘data’ folder within the project folder.
- Prefer text format (e.g. csv) to Excel.
- MoJ data should never be committed to your Github repository - even a ‘private’ repo isn’t secure. Instead, data should be stored in an S3 bucket or in Athena.

## Abstractions

Abstractions (e.g. functions, packages, modules etc.) should be used where possible. This makes code easier to understand, maintain and extend.

All non trivial functions should be documented using the programming language’s accepted standard. For Python follow `PEP8` and particularly `PEP257`.

## Code style
- Follow `PEP8`
- Use `Python 3`
- Use `uv` for package management.
- Use `pandas` for data analysis
- Use `loc` and `iloc` to write to data frames
- Use Altair for basic data visualisation
- Use Scikit Learn for machine learning
- Use SQLAlchemy and pandas for database interactions, rather than writing your own SQL

## Clear and concise code
- Choose clarity over cleverness - use advanced language tricks with care.
- Avoid unnecessary repetition in you code. For example, if you end up using the same piece of code 3 times it’s probably worth turning it into a function.
- Less code is usually better - but not at the expense of clarity.

## Strings — f-strings everywhere

Always use f-strings, including inside `logger.*` calls.

```python
✓  message = f"prison={prison_name} stage={stage}"
✓  logger.info(f"document routed doc={doc_id} folder={folder_path}")
✗  logger.info("document routed doc=%s", doc_id)
✗  message = "prison=" + prison_name
✗  message = "prison={}".format(prison_name)
```

Format specifiers work as normal: `f"size={size:.1f}"`, `f"seq={seq:06d}"`.

## Function signatures — plain by default

Don't add the keyword-only marker `*,` unless it is actually needed (public API
contract, many optional flags where positional calls would be unreadable, or
genuinely ambiguous positionals). Plain positional signatures are the default.

```python
✓  def resolve(code: str) -> tuple[str, str]: ...
✓  def build(payload, *, dry_run=False): ...   # *, justified: flag arg
```

## Exception handling

Every `except` block does exactly one of:

1. Log the exception (`logger.exception(...)` or `logger.warning(f"... err={exc}")`)
   and either swallow or re-raise.
1. Re-raise immediately, letting a higher-level handler log it.

```python
✓  try:
       vp.upload(document)
   except ViewpointUploadError:
       logger.exception(f"upload failed doc={doc_id}")

✗  try:
       result = something_risky()
   except Exception:
       pass
```

Prefer `except Exception:` over bare `except:`, and catch the narrowest type
that satisfies the recovery you intend. When re-raising after logging, use
`raise` or `raise NewError(...) from exc` — never bare `raise NewError(...)`,
which strips the cause.

## Type hints

Python 3.12+ syntax everywhere. Prefer `from __future__ import annotations`.

```python
✓  def resolve(code: str) -> tuple[str, str]: ...
✓  paths: list[str] = []
✓  building: str | None = None
✗  Tuple / List / Optional / Dict from typing
```

Type every public function signature (params and return). Private helpers
(`_underscore_named`) may omit return types when a one-line body makes them
obvious — but type the parameters. `Any` is a code-review smell; use a Pydantic
model for typed data and reserve `dict[str, Any]` for genuinely free-form maps.

## Imports

```python
from __future__ import annotations

import json
import logging
from pathlib import Path

from pydantic import BaseModel

from src.reference.core_area_structure import FOLDER_PATHS
```

Order: future, stdlib, third-party, first-party. Ruff's isort (`I`) rules
enforce it. Use absolute imports across package boundaries
(`from src.x import ...`); relative imports only within the same package.

## Formatting

Ruff (format and lint), line length 79; import sorting with Ruff's `I`
rules. See `.ruff.toml`.

## Naming

| Concern             | Convention                                           |
| ------------------- | ---------------------------------------------------- |
| Modules / packages  | `snake_case`                                         |
| Classes             | `PascalCase`                                         |
| Functions / methods | `snake_case`                                         |
| Constants           | `UPPER_SNAKE`                                        |
| Private helpers     | `_leading_underscore`                                |
| Test functions      | `test_<scenario>_<expected>` — readable when failing |

Avoid abbreviations except established ones (`id`, `url`, `http`).

## Comments and docstrings

Two distinct tools — **comments explain _why_; docstrings describe _what_.**

**Comments — the why.** Add one only when the reason is non-obvious — a hidden
constraint, a subtle invariant, a workaround. Don't restate what well-named code
already says, and don't reference the current task / PR. For complex logic
(non-trivial algorithm, multi-branch decision, units/edge cases), describe the
approach in a short comment above the block. No ticket / epic / issue tags in
non-`TODO` comments — those rot; state the durable _why_ instead.

**Docstrings — the what.** Functions, methods, classes, and enums carry a
docstring opening with a one-line summary. Document params and return with
`Args:` / `Returns:` / `Raises:` when not self-evident from the name and
signature. Describe what each value _means_, not its type.

```python
def lookup_building_name_from_code(prison_name, code):
    """Resolve a building number code to its human-readable name.

    Args:
        prison_name: Prison whose building reference data to search.
        code: Building number code (e.g. "BW107").

    Returns:
        The building name, or None if the code is not found.
    """
    ...
```

A trivial helper whose body is self-evident may keep a one-line docstring.

## Configuration

Read settings from `pipeline.toml` via the pipeline config layer, not
`os.environ` directly in business logic. Hard-coded values that vary across
environments are a smell — promote them to config.

## Testing

All new code ships with tests. See [testing.md](testing.md) for layout, naming,
mocking and what a good test looks like.

## Avoid these patterns

- **Failure disguised as empty data:** don't catch an exception and return
  `[]`, `None` or a default unless that is the agreed failure contract.
- **Defensive defaults in internal code:** validate external input (files,
  Viewpoint API, LLM output) at the boundary; don't add guards for states with
  no credible path.
- **Speculative retries and fallback chains:** reuse the existing mechanism;
  don't invent a new failure policy.
- **New abstractions before checking existing code:** look for the current
  helper or sibling first.
- **Python traps:** mutable default arguments, late-binding closures,
  exhausted iterators.
- **Provenance in code:** no ticket, epic or PR references in names, comments
  or docstrings; describe the behaviour instead.

## Forbidden

- `print()` in pipeline/library paths. CLI tools may `print` user output;
  diagnostics go to a logger or `sys.stderr`.
- `%`-style or `.format()` strings, and `+` concatenation for messages.
- Silent `except` (no log, no re-raise) and bare `except:`.
- `typing.List` / `typing.Dict` / `typing.Optional` — use builtin / `|` forms.
- `Any` without justification.
- `TODO` without an owner or ticket; ticket / epic tags in non-`TODO` comments.
- Auto-generated boilerplate comments restating the signature.

## Checklist for a new file

1. Strings: f-strings; no `+` concatenation.
1. Logging: module-level logger under `pipeline.*`; every `except` logs or re-raises.
1. Types: every public signature has hints; no `typing.List`-style imports.
1. Imports: ordered (future, stdlib, third-party, first-party).
1. No `print()` in library paths, no silent `except`.
1. Tests alongside the source.
1. Docstrings on functions, classes, and enums; complex logic explained with a comment.
