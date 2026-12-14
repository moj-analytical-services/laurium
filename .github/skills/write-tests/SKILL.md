---
name: write-tests
description: Use when writing, changing or diagnosing unit tests. Covers case selection, isolation, running the narrowest scope first and never weakening assertions.
---

# Write tests

1. Read applicable acceptance criteria and existing tests to match style and fixtures.

2. Define cases for normal behaviour, boundary inputs, errors and regression risks.

3. Prefer small tests of observable behaviour rather than implementation details.

4. Add or update tests in the existing framework. Isolate external services with suitable fakes or mocks.

5. Run the narrowest relevant tests first, then broader checks if practical; report commands and outcomes exactly.

6. Do not remove failing tests or dilute assertions to produce a pass; investigate the behaviour.
