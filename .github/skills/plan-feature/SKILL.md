---
name: plan-feature
description: Use when planning a feature or a change that crosses module or state boundaries. Produces a task list with acceptance checks, risks and decisions for a human, without writing code.
---

# Plan feature

1. Read the feature request and the relevant specification (normally `docs/SPECIFICATION.md`). Locate existing architecture context.

2. Separate **explicit** requirements from assumptions. Highlight decisions that block implementation.

3. Map each acceptance criterion to one or more implementation tasks and prospective tests.

4. Keep tasks small and independently verifiable; note likely files and interfaces without presenting guesses as facts.

5. Produce a task list with scope, acceptance checks, dependencies, risks and human decision points.

6. Do not write or modify code as part of planning unless explicitly requested.
