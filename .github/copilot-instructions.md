# Repository working agreement

Treat files under .github/instructions/ as canonical for repository-specific conventions.
If there is any conflict, prefer the most specific matching .instructions.md file.
Before changing code, inspect the relevant implementation, callers, tests
and existing repository conventions.

Prefer the smallest coherent change that solves the problem.

## Tooling

This project uses uv for Python environment and dependency management.

Run project commands through uv.

Common verification commands:

- tests: `uv run --frozen pytest tests`
- lint: `uv run --frozen ruff check .`
- formatting: `uv run --frozen ruff format --check --diff`

For a focused change, run focused tests first before running broader checks.

Do not add or upgrade dependencies merely to solve an implementation problem.
If a new dependency is genuinely justified, explain why before adding it.

Do not manually edit `uv.lock`.

## Writing style

Use simple English in all written text: documentation, docstrings, code
comments, commit messages, issues and pull requests. Many readers are
technically skilled but do not speak English as their first language.

- Use short sentences and common words.
- Avoid idioms, slang, metaphors and jokes, for example "sidecar" or
  "out of the box".
- Explain an uncommon technical term the first time you use it.
- Say the same thing in the same words each time.

## Development approach

For non-trivial changes:

1. Understand the existing behaviour.
2. Define the desired behaviour and acceptance criteria.
3. Identify important edge cases.
4. Implement the smallest suitable change.
5. Verify the result.

For reusable and production code, prefer test-driven development.

For bug fixes, reproduce the bug with a failing regression test before fixing
it where reasonably practical.

Do not weaken correct tests simply to make an implementation pass.

Do not claim that a change works unless it has actually been verified.


## Safety

Treat production systems and data as read-only unless explicitly instructed
otherwise.

Never expose credentials, tokens, secrets or sensitive records in source,
tests, logs, notebooks or generated examples.

Do not execute production backfills or destructive database operations merely
to verify code.

## Completion

At completion report:
- what changed
- tests/checks actually run
- data validation actually performed
- anything that was not verified
- important assumptions or remaining risks
