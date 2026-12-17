---

description: "Task list for the Human Labelling Interface feature"
---

# Tasks: Human Labelling Interface

**Input**: Design documents from `/specs/001-human-labelling-interface/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/ (python-api.md,
storage-layout.md, labeller-app.md), quickstart.md

**Tests**: Included. The spec does not request TDD, but constitution principle IV requires new
behaviour in `src/laurium` to ship with pytest tests (no network, no credentials, synthetic data
only, coverage ≥75%). Test tasks are listed before implementation in each phase and SHOULD fail
before the implementation lands.

**Organization**: Tasks are grouped by user story so each story can be implemented and tested
independently.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Field constraints are cited as `data-model.md` `Entity.field`; that document is canonical.

## Path Conventions

Single project: package code in `src/laurium/labelling/`, tests flat in `tests/` as
`tests/test_labelling_*.py` (matching existing `tests/test_<area>.py` convention).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Packaging and sub-package skeleton

- [X] T001 Add optional extra `labelling = ["marimo>=0.14.11"]`, add marimo to the `all` extra if not already listed, add `[project.scripts] laurium-label = "laurium.labelling.cli:main"`, and bump `version` to `0.7.0` in pyproject.toml; then run `uv lock` to refresh uv.lock
- [X] T002 Create sub-package skeleton with module docstrings only: src/laurium/labelling/__init__.py, schema.py, storage.py, assign.py, project.py, session.py, agreement.py, identity.py, app.py, cli.py (per plan.md Project Structure)
- [X] T003 [P] Create shared synthetic test fixtures in tests/conftest.py: a small sentiment DataFrame (`text` column, 3 rows), a 100-row customer-feedback DataFrame generated deterministically, the single-field `ai_label` schema and the four-field customer-feedback schema + descriptions from README.md, and a `tmp_path`-based project location fixture

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Schema handling, storage backends, errors and assignment that every story uses

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

### Tests for Foundational

- [X] T004 [P] Write tests in tests/test_labelling_schema.py covering: conversion of `Literal`/`str`/`int`/`float`/`bool` schema entries to FieldSpec per `data-model.md` `FieldSpec.kind` and `FieldSpec.allowed_values` (typed values preserved, e.g. `1` not `"1"`); missing descriptions default per `FieldSpec.description`; rejection of `list[str]`, nested models, Optionals, empty schema, and reserved names per `FieldSpec.name`; stable `LabellingSchema.schema_hash` (same input → same hash, changed allowed values → different hash); JSON round-trip; label value validation accepting valid values and rejecting out-of-set or missing fields
- [X] T005 [P] Write tests in tests/test_labelling_storage.py covering LocalStore read/write/list/exists on `tmp_path`, `encode_record_id` round-trip for ids containing `/`, spaces and unicode, S3Store behaviour against a `pytest-mock`-mocked boto3 client (put/get/list with pagination, parallel `read_many`), and translation of S3 `AccessDenied`/`NoSuchKey` into `LabellingError` with the "ask your coordinator" message and no record text
- [X] T006 [P] Write tests in tests/test_labelling_assign.py for the single-labeller and basic cases: overlap 0 with one labeller assigns every record exactly once; positions are a permutation `0..n-1` per labeller per `data-model.md` `Assignment.position`; identical inputs + seed give identical output

### Implementation for Foundational

- [X] T007 Implement `LabellingError(ValueError)` and public exports placeholder in src/laurium/labelling/__init__.py (export `LabellingError` now; `LabellingProject`/`LabellingSession` added by later tasks)
- [X] T008 [P] Implement FieldSpec dataclass, `schema_to_fields(schema, descriptions)`, canonical JSON (de)serialisation, `schema_hash` and `build_label_model(fields)` reusing `laurium.decoder_models.pydantic_models.make_dynamic_example_model` in src/laurium/labelling/schema.py, enforcing `data-model.md` `FieldSpec.name`, `FieldSpec.kind`, `FieldSpec.allowed_values`, `FieldSpec.description`, `LabellingSchema` field order (schema dict order, at least one field) and `LabellingSchema.schema_hash` (research R7)
- [X] T009 [P] Implement `ProjectStore` protocol (`read_bytes`, `write_bytes`, `exists`, `list`, `read_many` with a thread pool), `LocalStore` (pathlib), `S3Store` (boto3 client, list pagination), `open_store(location)` choosing backend from `s3://` vs path, and `encode_record_id`/`decode_record_id` using `urllib.parse.quote(..., safe="")` in src/laurium/labelling/storage.py per contracts/storage-layout.md and research R4/R5; map permission/not-found errors to `LabellingError` without echoing data
- [X] T010 [P] Implement `assign_records(record_ids, labellers, overlap, seed) -> pd.DataFrame` in src/laurium/labelling/assign.py per research R8: `numpy.random.default_rng(seed)` permutation, overlap count `floor(overlap × N + 0.5)`, round-robin dealing over a seeded shuffled labeller order, per-labeller seeded `position`; output columns per `data-model.md` `Assignment.record_id`, `Assignment.labeller_id`, `Assignment.is_overlap`, `Assignment.position`; validate `LabellingProject.overlap` range and return a flag when any labeller receives only overlap records

**Checkpoint**: Schema, storage and assignment are tested; user stories can begin

---

## Phase 3: User Story 1 - Label a dataset against a Laurium schema (Priority: P1) 🎯 MVP

**Goal**: A coordinator creates a project (one or more labellers); a non-technical labeller labels
their records in a code-free app, can stop/resume/edit/flag, and the coordinator exports a typed
results table.

**Independent Test**: Create a project from the single-field sentiment schema and three texts with
one labeller; label all three via `LabellingSession` (and manually via the app); `collect()`
returns `record_id`, `text` and `ai_label` matching the issue's expected output, with integer
labels.

### Tests for User Story 1

- [X] T011 [P] [US1] Write tests in tests/test_labelling_project.py for `LabellingProject.create`/`open`: files written match contracts/storage-layout.md; generated ids follow `data-model.md` `Record.record_id` (zero-padded position) when `id_column` is None; supplied ids validated (unique, non-null); missing text column, empty data, invalid ids per `Labeller.labeller_id`, and existing project at `LabellingProject.location` raise `LabellingError`; `project.json` stores `LabellingProject.format_version`, `LabellingProject.seed`, `LabellingProject.overlap`; labeller `records.parquet` excludes passthrough columns per `data-model.md` `Record` passthrough rule; `open` rejects unknown `format_version`
- [X] T012 [P] [US1] Write tests in tests/test_labelling_session.py for `LabellingSession`: opens at first unlabelled record; `save` validates against FieldSpec (rejects out-of-set and missing fields with a message naming them) and persists one label file per `data-model.md` `Label.status`, `Label.values`, `Label.saved_at`, `Label.schema_hash`; `flag` stores `Label.status = "flagged"` with optional `Label.comment` and empty values; re-saving overwrites (latest wins); reopening restores progress; navigation (`go_next`, `go_previous`, `go_to`, `go_next_unlabelled`) and `total`/`completed`; empty `Record.text` handled; the session never reads or writes outside `labellers/<labeller_id>/`
- [X] T013 [P] [US1] Write tests in tests/test_labelling_project.py for `collect()` with one labeller: one row per assignment with columns per data-model.md *Combined results*; `status` is `unlabelled`/`labelled`/`flagged`; choice/integer/boolean columns keep original types via pandas nullable dtypes; a label with a mismatched `Label.schema_hash` triggers a warning
- [X] T014 [P] [US1] Write tests in tests/test_labelling_identity.py for `resolve_labeller_id`: explicit override wins; AWS caller identity ARN with role `alpha_user_<name>` (mocked STS client) yields `<name>`; unrecognised ARN or no credentials raises `LabellingError` telling the user to pass `--labeller`
- [X] T015 [P] [US1] Write tests in tests/test_labelling_app.py (module-level `pytest.importorskip("marimo")`): app module imports; `laurium.labelling.cli.main` returns exit code 2 on missing arguments, 1 with a plain-English message when the project location does not exist, and 1 with "install laurium[labelling]" when marimo import is patched to fail; widget-choice helper maps `choice` ≤6 values → radio, >6 → dropdown, `text`/`integer`/`number`/`boolean` per contracts/labeller-app.md

### Implementation for User Story 1

- [X] T016 [US1] Implement `LabellingProject.create` and `LabellingProject.open` in src/laurium/labelling/project.py per contracts/python-api.md: validate inputs, build records with `data-model.md` `Record.record_id` and `Record.text`, call `assign_records`, write `project.json`, `records.parquet`, `assignments.parquet` and per-labeller `task.json` + `records.parquet` via `ProjectStore`, persisting `LabellingProject.text_column`, `LabellingProject.id_column`, `LabellingProject.project_id`, `LabellingProject.created_at`, `LabellingProject.format_version`, `LabellingProject.labellers`, `LabellingProject.schema`; expose read-only `location`, `labellers`, `overlap`, `seed`, `schema` and `assignments()` (depends on T008–T010)
- [X] T017 [US1] Implement `LabellingProject.collect()` in src/laurium/labelling/project.py: list and `read_many` all label files under each labeller prefix, join to assignments and records, produce data-model.md *Combined results* with nullable dtypes, warn on `Label.schema_hash` mismatch
- [X] T018 [P] [US1] Implement `LabellingSession` in src/laurium/labelling/session.py per contracts/python-api.md: open from `labellers/<labeller_id>/task.json` + `records.parquet`, load existing labels, navigation methods, `save(values)` validating with `build_label_model` and writing `Label` JSON per contracts/storage-layout.md (`Label.record_id`, `Label.labeller_id`, `Label.status`, `Label.values`, `Label.comment`, `Label.saved_at` in UTC ISO-8601, `Label.schema_hash`), `flag(comment)`; never access paths outside the labeller prefix
- [X] T019 [P] [US1] Implement `resolve_labeller_id(override=None)` in src/laurium/labelling/identity.py using boto3 STS `get_caller_identity` and the `alpha_user_<name>` convention (research R6), validating the result against `data-model.md` `Labeller.labeller_id`
- [X] T020 [US1] Implement the marimo app in src/laurium/labelling/app.py per contracts/labeller-app.md screen contract: read project location and labeller from `mo.cli_args()`, wrap a `LabellingSession`; header with progress bar; scrollable full-text panel ("(no text)" when empty); one input per FieldSpec in schema order with description, no default selection, pre-filled when revisiting; `Save & next` disabled until all fields set; flag with optional comment; Previous/Next/Next unlabelled/go-to; plain-English error messages; completion message; never display model predictions (FR-006); import marimo only in this module (depends on T018)
- [X] T021 [US1] Implement `main(argv=None) -> int` in src/laurium/labelling/cli.py per contracts/labeller-app.md: argparse (`PROJECT_LOCATION`, `--labeller`, `--port` default 8081, `--host` default 127.0.0.1), resolve labeller via `resolve_labeller_id`, verify the session opens before starting, launch `marimo run` on src/laurium/labelling/app.py in headless mode passing args, print local URL and AP tunnel URL hint, map errors to exit codes 0/1/2 with no stack trace by default (depends on T019, T020)
- [X] T022 [US1] Export `LabellingProject` and `LabellingSession` from src/laurium/labelling/__init__.py

**Checkpoint**: A single labeller can label, resume, edit and flag; the coordinator can export typed results. MVP complete.

---

## Phase 4: User Story 2 - Distribute work across multiple labellers with controlled overlap (Priority: P2)

**Goal**: Multiple labellers receive balanced, mostly disjoint subsets with a configurable shared
overlap; each sees only their own records; the coordinator tracks progress and gets combined and
consensus tables without merging by hand.

**Independent Test**: With 100 records, 3 labellers, overlap 0.1, seed 42: exactly 10 records are
assigned to all three, the other 90 once each, totals 40/40/40; labellers' files contain only their
records; concurrent saves by two labellers both persist; `progress()` and `collect()` reflect every
save.

### Tests for User Story 2

- [X] T023 [P] [US2] Extend tests/test_labelling_assign.py with invariant tests from `data-model.md` `Assignment.is_overlap` and the Assignment invariants: overlap count equals `floor(p × N + 0.5)`; overlap records have one assignment per labeller; non-overlap records exactly one; per-labeller totals differ by ≤1 (parametrise N ∈ {1, 7, 100}, L ∈ {1, 2, 3, 20}, p ∈ {0, 0.1, 0.5, 1}); `p=0` → no shared records; `p=1` → all shared; `p` outside [0, 1] rejected; more labellers than non-overlap records sets the overlap-only flag
- [X] T024 [P] [US2] Extend tests/test_labelling_project.py: `create` emits `UserWarning` when some labellers get only overlap records; each `labellers/<id>/records.parquet` and `task.json` contains no other labeller's ids, records or labels (FR-020); `progress()` columns and counts per data-model.md *Progress*; `access_paths()` returns `<root>/labellers/<id>` per labeller; `collect()` with three labellers has one row per (record, labeller) and includes `is_overlap`
- [X] T025 [P] [US2] Extend tests/test_labelling_session.py with a concurrency test: two `LabellingSession`s for different labellers on the same project save interleaved labels from threads; afterwards every label is present and none overwritten (FR-023); same-labeller two-session edit resolves to the latest save for that record only
- [X] T026 [P] [US2] Write tests in tests/test_labelling_project.py for `consensus()`: one row per record with each field's `<field>__agreement` column per data-model.md *Consensus results* (`single`, `agreed`, `disagreed` with null value, `missing`); flagged labels treated as missing

### Implementation for User Story 2

- [X] T027 [US2] Add the overlap-only `UserWarning` and labeller-prefix isolation checks to `LabellingProject.create` in src/laurium/labelling/project.py, ensuring per-labeller files contain only that labeller's assignments (FR-020)
- [X] T028 [US2] Implement `LabellingProject.progress()` in src/laurium/labelling/project.py using `ProjectStore.list` on each labeller's `labels/` prefix (reading label status via `read_many`) to produce data-model.md *Progress*
- [X] T029 [US2] Implement `LabellingProject.access_paths()` in src/laurium/labelling/project.py returning the per-labeller grant path from contracts/storage-layout.md *AP access grants*
- [X] T030 [US2] Implement `LabellingProject.consensus()` in src/laurium/labelling/project.py building on `collect()` to produce data-model.md *Consensus results* (`<field>__agreement` values `single`/`agreed`/`disagreed`/`missing`)
- [X] T031 [US2] Verify `collect()` in src/laurium/labelling/project.py uses parallel `read_many` with a bounded worker count (default 16) so ~30k labels meet SC-005; add a test with a mocked store counting concurrent calls in tests/test_labelling_storage.py

**Checkpoint**: Multi-labeller projects with overlap work end to end; US1 behaviour unchanged.

---

## Phase 5: User Story 3 - Measure inter-rater reliability on the overlap subset (Priority: P3)

**Goal**: Per-field agreement statistics on records labelled by multiple labellers.

**Independent Test**: Two labellers agreeing on 9 of 10 overlap records for a field → 90%
percentage agreement, Cohen's kappa reported with `n_records_kappa = 10`; three labellers → Fleiss'
kappa; overlap 0 or one labeller → rows with an explanatory `note`.

### Tests for User Story 3

- [X] T032 [P] [US3] Write tests in tests/test_labelling_agreement.py: `percent_agreement`, `cohen_kappa` and `fleiss_kappa` against hand-computed textbook examples (including perfect agreement, total disagreement and single-category edge cases where kappa is undefined → `None` with note); flagged/unlabelled responses treated as missing; output columns per data-model.md *AgreementReport* (`AgreementReport.field`, `n_records_pairwise`, `percent_agreement`, `statistic`, `n_records_kappa`, `kappa`, `note`)
- [X] T033 [P] [US3] Extend tests/test_labelling_project.py with `agreement()` scenarios: two labellers 9/10 agreement → 90% and Cohen's kappa; three labellers → Fleiss' kappa computed only on records labelled by all, `n_records_pairwise` counting records with ≥2 labels; overlap 0 or one labeller → one row per field with `note` and no exception

### Implementation for User Story 3

- [X] T034 [US3] Implement `percent_agreement`, `cohen_kappa`, `fleiss_kappa` and `agreement_report(collected_df, fields)` in src/laurium/labelling/agreement.py using numpy only (research R9), producing data-model.md *AgreementReport*
- [X] T035 [US3] Implement `LabellingProject.agreement()` in src/laurium/labelling/project.py delegating to `agreement_report(self.collect(), self.schema)`

**Checkpoint**: All three user stories are independently functional.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Documentation, privacy hardening and final validation

- [X] T036 [P] Add a "Human labelling" section to README.md (install `laurium[labelling]`, coordinator example using the customer-feedback schema, launching `laurium-label`, AP access grants) and a `labelling` row in the Modules Reference table
- [X] T037 [P] Write docs/labelling.md containing the coordinator guide and a one-page, non-technical labeller guide (open JupyterLab, run the one launch command, open the tunnel URL, label, flag, resume) supporting SC-001; note the hosted option is future work
- [X] T038 [P] Ensure every public function/class in src/laurium/labelling/ has NumPy-style docstrings and type hints so the MkDocs API reference builds without errors (`uv run --group docs mkdocs build`)
- [X] T039 Privacy review of src/laurium/labelling/: no logging or exception messages include record text; nothing written outside the project root (FR-024); no credentials in code; confirm tests and docs use synthetic data only
- [X] T040 Run `uv run ruff check`, `uv run ruff format --check` and `uv run coverage run -m pytest tests && uv run coverage report`; fix issues until coverage ≥75%
- [X] T041 Execute quickstart.md scenarios 1–4 locally and record results; scenario 5 (AP smoke test) is manual and noted for reviewers in the PR

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies.
- **Foundational (Phase 2)**: Depends on Setup; BLOCKS all user stories.
- **US1 (Phase 3)**: Depends on Foundational.
- **US2 (Phase 4)**: Depends on Foundational and on `LabellingProject.create`/`collect` (T016, T017) and `LabellingSession` (T018) from US1, which it extends.
- **US3 (Phase 5)**: `agreement.py` (T032, T034) depends only on Foundational and can be built in parallel with US1/US2; `LabellingProject.agreement()` (T033, T035) needs `collect()` (T017).
- **Polish (Phase 6)**: After the desired stories are complete.

### Story completion order

```text
Setup → Foundational → US1 (MVP) → US2 → US3
                    └───────────── agreement.py (T032, T034) can start here ┘
```

### Within each story

- Tests before implementation; models/helpers before project/session; session before app; app before CLI.
- Tasks editing src/laurium/labelling/project.py (T016, T017, T027–T031, T035) are sequential.

### Parallel Opportunities

- Setup: T003 alongside T001/T002.
- Foundational: tests T004–T006 together; implementations T008, T009, T010 together (different files).
- US1: tests T011–T015 together; T018 and T019 in parallel with T016/T017.
- US2: tests T023–T026 together.
- US3: T032 and T034 can run in parallel with US1/US2 work.
- Polish: T036, T037, T038 together.

---

## Parallel Example: User Story 1

```bash
# Tests for User Story 1 together:
Task: "Project create/open tests in tests/test_labelling_project.py"
Task: "Session tests in tests/test_labelling_session.py"
Task: "Identity tests in tests/test_labelling_identity.py"
Task: "App/CLI tests in tests/test_labelling_app.py"

# Independent implementation files together:
Task: "LabellingSession in src/laurium/labelling/session.py"
Task: "resolve_labeller_id in src/laurium/labelling/identity.py"
```

## Parallel Example: User Story 2

```bash
Task: "Assignment invariant tests in tests/test_labelling_assign.py"
Task: "Concurrency tests in tests/test_labelling_session.py"
Task: "Consensus tests in tests/test_labelling_project.py"
```

## Parallel Example: User Story 3

```bash
Task: "Agreement statistic tests in tests/test_labelling_agreement.py"
Task: "Implement agreement statistics in src/laurium/labelling/agreement.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 only)

1. Phase 1 Setup → Phase 2 Foundational.
2. Phase 3 US1: one coordinator, one labeller, label/resume/edit/flag, typed export.
3. **Stop and validate** with quickstart.md scenarios 1–3 (single labeller).

### Incremental Delivery

1. Setup + Foundational → foundation ready.
2. US1 → validate → demo (MVP).
3. US2 → validate multi-labeller overlap, isolation, concurrency → demo.
4. US3 → validate agreement statistics → demo.
5. Polish → docs, privacy review, full CI checks → PR (MINOR version bump to 0.7.0).

---

## Notes

- [P] tasks = different files, no dependencies on incomplete tasks.
- Commit after each task or logical group; keep commits focused.
- Use only synthetic data in tests, fixtures and docs (constitution III).
- Out of scope: hosted service with its own sign-in (option B), multi-select fields, pre-labelling
  with model predictions, adjudication workflows.
