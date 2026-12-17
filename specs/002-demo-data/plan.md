# Implementation Plan: Demo Data for Human Labelling

**Branch**: `firebreak-288-spec-kit` | **Date**: 2026-12-17 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/002-demo-data/spec.md`

## Summary

Ship a fixed, entirely fictional dataset of 200 customer-feedback records inside the package,
with the README's four-field schema and descriptions, so anyone can try the human labelling
tools without real data. A new `laurium.labelling.demo` module will provide two functions:

- `load_demo(n=None)` returns the data, schema and descriptions, ready for
  `LabellingProject.create`.
- `create_demo_project(location, ...)` builds a project in one step and, by default, pre-fills
  labels from three fictional labellers. These include agreements, disagreements, flags and
  unfinished work, so progress, consensus and agreement all show results straight away.

The README and labelling guide examples switch to the demo data and are run by a test so they
stay working.

## Technical Context

**Language/Version**: Python >=3.13 (CI matrix 3.13 and 3.14)

**Primary Dependencies**: pandas, numpy and the standard library (`importlib.resources`), all
already core. No new dependencies.

**Storage**: One CSV data file inside the package
(`src/laurium/labelling/data/demo_feedback.csv`). Demo projects use the existing labelling
storage layout from spec 001.

**Testing**: pytest and coverage (≥75%). There is no network access, and S3 is not exercised
(storage is already covered by spec 001 tests).

**Target Platform**: Anywhere Laurium installs; the demo is offline-capable (FR-007).

**Project Type**: Python library (new module in the existing `labelling` sub-package) plus a
packaged data file.

**Performance Goals**: `load_demo()` under 1 second. `create_demo_project()` with defaults under
10 seconds locally (about 124 label writes).

**Constraints**: Data file under 1 MB (FR-013). Fully synthetic, with no personal data
(FR-005). Deterministic content and assignments (FR-008, SC-003).

**Scale/Scope**: 200 records, 4 fields, 3 built-in fictional labellers.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle / Standard | Assessment | Status |
|----------------------|------------|--------|
| I. Provider-Agnostic LLM Access | No LLM calls; data is hand-authored, not generated (research R2). | PASS (N/A) |
| II. Schema-Driven Structured Output | Demo uses the README's `Literal` schema and descriptions. Simulated labels go through the standard validation in `LabellingSession.save`. | PASS |
| III. Data Protection & Privacy | Entirely fictional text with no names, contacts or references. It is reviewed in full in the PR and backed by pattern tests. The file is far below 5 MB. | PASS |
| IV. Tested & Reproducible | Fixed file and seeded simulation. Tests cover the content rules, determinism, the SC-004 outcomes and runnable docs, all offline. | PASS |
| V. Lean Core, Optional Heavy Deps | Core dependencies only; the module never imports marimo. | PASS |
| Engineering Standards | ruff, NumPy docstrings, README and `docs/labelling.md` updated. Version stays at the unreleased 0.7.0 (research R7). | PASS |
| Workflow & Quality Gates | Standard PR and CI; no workflow changes. | PASS |

**Post-design re-check (after Phase 1)**: PASS. The design adds one module and one data file,
with no new dependency, storage format or CLI. The pre-filled labels use the public session API.
No violations.

## Project Structure

### Documentation (this feature)

```text
specs/002-demo-data/
├── plan.md              # This file (/speckit-plan command output)
├── research.md          # Phase 0 output (/speckit-plan command)
├── data-model.md        # Phase 1 output (/speckit-plan command)
├── quickstart.md        # Phase 1 output (/speckit-plan command)
├── contracts/           # Phase 1 output (/speckit-plan command)
│   └── demo-api.md
└── tasks.md             # Phase 2 output (/speckit-tasks command - NOT created by /speckit-plan)
```

### Source Code (repository root)

```text
src/laurium/labelling/
├── demo.py                   # DemoData, load_demo(), create_demo_project(), pre-fill simulation
└── data/
    └── demo_feedback.csv     # 200 fictional records + hidden sim_* base answers

tests/
└── test_labelling_demo.py    # content rules, determinism, subsets, pre-fill outcomes, docs test

README.md                     # "Human labelling" examples use load_demo() and a local folder
docs/labelling.md             # "Try it with demo data" section; examples runnable unchanged
```

**Structure Decision**: The demo module goes in the existing `labelling` sub-package, next to the
project API it builds on, with data in a `data/` folder that hatchling already includes in the
wheel (verified by a probe build, research R1). Tests follow the flat `tests/test_labelling_*.py`
convention.

## Complexity Tracking

No constitution violations; table intentionally empty.
