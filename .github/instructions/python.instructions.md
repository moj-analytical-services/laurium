---
applyTo: "**/*.py"
---

# Python conventions

Follow PEP8 and existing repository architecture and conventions.

Prefer a functional programming style. Separate testable calculations from actions with side effects. 

Classes should be used when state needs to be preserved. 

Dataclasses, namedtuples or Pydantic BaseModels should be used for logical blocks of data.

Do not use `break` or `continue` statements.

## Docstrings

Use concise NumPy-style docstrings for public classes, methods and functions.
Include `Parameters`, `Returns`, `Yields` and `Raises` sections where relevant.
For simple data models, a one-sentence summary is enough.

## Typing

Add type annotations to public APIs and important internal interfaces.

Do not add type ignores merely to silence a type checker without understanding the underlying issue.

Where an ignore is genuinely necessary, keep it as narrow as possible.

## Architecture

Keep data I/O separate from pure transformation logic where practical.

A transformation should be testable without AWS or a live database.

