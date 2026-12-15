---
name: design-change
description: Investigate and design a change before implementation
agent: plan
---

Investigate this task before implementing anything:

${input:task:Describe the change or problem}

Explore the relevant existing code, tests and documentation first.

Then give me:

1. Current behaviour and relevant architecture.
2. Requirements and assumptions.
3. Two or three plausible approaches when there is a meaningful design choice.
4. Trade-offs between those approaches.
5. Your recommended approach and why.
6. Concrete acceptance criteria.
7. Testing and data-validation strategy.
8. Risks, unknowns and compatibility concerns.

Avoid speculative abstractions.

Do not implement the change yet.

