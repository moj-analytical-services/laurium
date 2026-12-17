---
name: python-library-change
description: Use when adding, changing, refactoring or fixing reusable Python library code or production Python business logic.
---

# Python library change workflow

Use this workflow for reusable or production Python code.

## 1. Explore

Before editing:
- locate the relevant implementation
- inspect its callers
- inspect nearby tests
- identify public interfaces
- identify existing repository patterns

Do not invent a new abstraction until you understand the existing one.

## 2. Define behaviour

State briefly:
- current behaviour
- desired behaviour
- acceptance criteria
- important edge cases
- compatibility concerns

If several designs are plausible, compare them before implementing.

Prefer the simplest design that satisfies the requirements.

## 3. Work test-first

For a behaviour change:

1. Add or modify a focused test describing the desired behaviour.
2. Run it and establish that it fails for the expected reason.
3. Implement the minimum production change required.
4. Run the focused test until it passes.
5. Refactor if useful while keeping tests green.

For a bug fix, first reproduce the bug with a failing regression test whenever
reasonably possible.

Do not modify a correct test merely because the implementation fails it.

## 4. Check edge cases

Consider as relevant:
- empty inputs
- None/null values
- malformed inputs
- boundary conditions
- duplicate data
- numerical precision
- timezones
- deterministic ordering
- API compatibility

Do not add speculative handling for cases that cannot occur according to the
documented contract.

## 5. Verify

Run the narrowest useful tests first.

Then run the broader verification commands listed under Tooling in
`.github/copilot-instructions.md`.

Fix the underlying problem rather than suppressing legitimate failures.

## 6. Complete

Report:
- behaviour changed
- tests added or changed
- exact checks run
- anything not run
- compatibility or design concerns remaining

