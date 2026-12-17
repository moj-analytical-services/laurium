# Implementation Plan: Human Labelling Interface

**Branch**: `firebreak-288-spec-kit` | **Date**: 2026-12-17 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification from `/specs/001-human-labelling-interface/spec.md`

## Summary

Add human labelling to Laurium (issue #288). Coordinators turn a DataFrame and a standard Laurium
schema into a labelling project stored in one shared location (an S3 prefix on the Analytical
Platform, or a local directory). Records are split across labellers deterministically, with a
configurable overlap that every labeller labels. Non-technical labellers label their records in a
code-free marimo app that they launch from their own AP JupyterLab and open through their
owner-only AP tunnel. Each label is saved as its own object under that labeller's prefix. This
prevents lost updates by construction, and AP path-restricted bucket permissions ensure labellers
only see their own records. Coordinators can then track progress, collect combined and consensus
tables, and compute per-field agreement (percentage, Cohen's or Fleiss' kappa) from Python.
A later hosted version with its own sign-in (option B) is out of scope, but the design keeps it
possible.

## Technical Context

**Language/Version**: Python >=3.13 (CI matrix 3.13 and 3.14)

**Primary Dependencies**: Core (already present): pandas, numpy, pydantic, boto3, pyarrow
(via pydbtools). Optional, in a new `labelling` extra: marimo (already used in the `notebooks`
extra)

**Storage**: Shared project directory: S3 prefix on AP (boto3), or local directory for development
and tests. JSON for config and labels, Parquet for record tables (see
[contracts/storage-layout.md](./contracts/storage-layout.md))

**Testing**: pytest, pytest-mock, coverage (≥75%). Tests need no network or credentials, and
the S3 client is mocked

**Target Platform**: MoJ Analytical Platform JupyterLab (app on port 8081 through the
per-user tunnel); any machine with a local directory for development

**Project Type**: Python library (new sub-package) plus a launchable marimo web app and console
command

**Performance Goals**: A save takes under 1 second (one small object write). A labeller's
session opens in under 5 seconds for 1,000 assigned records. `collect()` handles about 30k labels
in under 5 minutes using parallel reads (SC-005)

**Constraints**: No new core runtime dependencies. No record text sent to external services or
written outside the project root. Labellers can only access their own prefix. Saves are
per-record and idempotent

**Scale/Scope**: Up to about 10,000 records and 20 labellers per project; single-value fields
only (no multi-select)

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

| Principle / Standard | Assessment | Status |
|----------------------|------------|--------|
| I. Provider-Agnostic LLM Access | Feature makes no LLM calls; labellers never see model output (FR-006). No provider coupling introduced. | PASS (N/A) |
| II. Schema-Driven Structured Output | Uses the exact Laurium `schema`/`descriptions` format; label validation reuses `make_dynamic_example_model`; schema hash guards against silent reinterpretation; invalid input surfaced, not coerced. | PASS |
| III. Data Protection & Privacy | Data stays in the project root on AP storage; per-labeller path permissions enforce isolation; no secrets in code (AWS credential chain); synthetic data only in tests/docs; no logging of text. | PASS |
| IV. Tested & Reproducible | Unit tests on local store and mocked S3; seeded deterministic assignment; no network in tests; coverage ≥75%. | PASS |
| V. Lean Core, Optional Heavy Deps | Coordinator API uses core deps only; marimo isolated in new optional `labelling` extra and imported lazily. | PASS |
| Engineering Standards | ruff, NumPy docstrings and type hints on public API, README + docs updated, MINOR version bump (0.6.0 → 0.7.0). | PASS |
| Workflow & Quality Gates | Standard PR template, CI gates unchanged. | PASS |

**Post-design re-check (after Phase 1)**: PASS. The design artifacts add no new core runtime
dependency. Isolation is enforced by storage permissions as well as by the app, and every
contract has a validation scenario in [quickstart.md](./quickstart.md). No violations to justify.

**Non-constitutional risk noted**: Under option A, each labeller has to run one launch command
(research R2). This conflicts with a strict reading of FR-011. Mitigations are a one-page
labeller guide and a follow-up request to AP for the marimo JupyterLab launcher. Option B
removes the step.

## Project Structure

### Documentation (this feature)

```text
specs/001-human-labelling-interface/
├── plan.md              # This file (/speckit-plan command output)
├── research.md          # Phase 0 output (/speckit-plan command)
├── data-model.md        # Phase 1 output (/speckit-plan command)
├── quickstart.md        # Phase 1 output (/speckit-plan command)
├── contracts/           # Phase 1 output (/speckit-plan command)
│   ├── python-api.md
│   ├── storage-layout.md
│   └── labeller-app.md
└── tasks.md             # Phase 2 output (/speckit-tasks command - NOT created by /speckit-plan)
```

### Source Code (repository root)

```text
src/laurium/labelling/
├── __init__.py          # public exports: LabellingProject, LabellingSession, LabellingError
├── schema.py            # FieldSpec, schema → FieldSpec conversion, hashing, label validation
├── storage.py           # ProjectStore interface, LocalStore, S3Store, path encoding
├── assign.py            # deterministic overlap + round-robin assignment
├── project.py           # LabellingProject (create/open/progress/collect/consensus)
├── session.py           # LabellingSession (labeller navigation, save, flag)
├── agreement.py         # percent agreement, Cohen's kappa, Fleiss' kappa
├── identity.py          # labeller id from AWS caller identity / override
├── app.py               # marimo app (thin UI over LabellingSession); marimo imported here only
└── cli.py               # `laurium-label` console entry point

tests/
├── test_labelling_schema.py
├── test_labelling_storage.py
├── test_labelling_assign.py
├── test_labelling_project.py
├── test_labelling_session.py
├── test_labelling_agreement.py
├── test_labelling_identity.py
└── test_labelling_app.py   # import/smoke test, skipped if marimo missing

pyproject.toml           # new `labelling` extra (+ `all`), [project.scripts] laurium-label, version 0.7.0
README.md                # "Human labelling" section + Modules Reference row
docs/labelling.md        # coordinator guide + one-page labeller guide (SC-001)
mkdocs.yaml              # nav entry for docs/labelling.md (API reference auto-generated)
```

**Structure Decision**: Single-project layout following the existing package convention
(`src/laurium/<area>/`, flat `tests/test_<area>_*.py`). The new `labelling` sub-package sits
alongside `components`, `decoder_models` and `encoder_models`. The UI is one module inside the
package rather than a separate front-end project, because it runs in the user's own environment
(research R1, R2).

## Complexity Tracking

No constitution violations; table intentionally empty.
