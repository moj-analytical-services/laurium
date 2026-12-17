---

description: "Task list for Demo Data for Human Labelling"
---

# Tasks: Demo Data for Human Labelling

**Input**: Design documents from `/specs/002-demo-data/`

**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/demo-api.md,
quickstart.md

**Tests**: Included. Constitution Principle IV ("Tested & Reproducible") requires them, and
SC-003, SC-004 and SC-005 are only verifiable by automated tests. Write each test task first and
confirm it fails before implementing.

**Organization**: Tasks are grouped by user story so each story can be implemented and tested on
its own.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (US1, US2, US3)
- Field constraints are cited as `data-model.md` `Entity.field` rather than repeated here.

## Path Conventions

Single project: `src/laurium/labelling/`, with tests in `tests/` at the repository root
(plan.md, *Project Structure*).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Create the new module and data locations.

- [X] T001 Create the folder `src/laurium/labelling/data/`, and create `src/laurium/labelling/demo.py`. The module needs:
  - a NumPy-style module docstring stating the data is entirely synthetic (FR-006);
  - `__all__ = ["DemoData", "load_demo", "create_demo_project"]`;
  - imports from the core dependencies only: pandas, numpy and `importlib.resources`. It must never import marimo (plan.md, Principle V).
- [X] T002 [P] Create `tests/test_labelling_demo.py` with:
  - a module docstring;
  - a `raw_demo` fixture that reads the packaged CSV directly through `importlib.resources.files("laurium.labelling") / "data" / "demo_feedback.csv"` using `dtype=str, keep_default_na=False`, so the tests can inspect the hidden `sim_*` columns.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: The fixed demo dataset. Every user story reads it.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T003 Write dataset rule tests in `tests/test_labelling_demo.py` using the `raw_demo` fixture:
  - exactly 200 rows;
  - each column follows its rule: `data-model.md` `DemoRecord.feedback_id`, `DemoRecord.text`, `DemoRecord.channel`, `DemoRecord.received_on`, `DemoRecord.sim_sentiment`, `DemoRecord.sim_urgency`, `DemoRecord.sim_department` and `DemoRecord.sim_action_required`;
  - every rule under *Dataset rules* in `data-model.md`, including the at-least-five count for each allowed value (FR-004), the required awkward records, and the coverage of the first 20 rows;
  - the file is under 1 MB (FR-013);
  - privacy patterns (FR-005), checked by regex for:
    - email addresses;
    - UK phone numbers;
    - UK postcodes;
    - `http`/`www` URLs;
    - account- or case-style references such as two or more letters followed by six or more digits;
    - a title such as `Mr`, `Mrs`, `Ms` or `Dr` followed by a capitalised word.
- [X] T004 Author `src/laurium/labelling/data/demo_feedback.csv` by hand. It is UTF-8 with a header row and the columns of `data-model.md` *DemoRecord*, and satisfies every *Dataset rule* there:
  - 200 fictional UK-English feedback records about a fictional organisation's online service (research R2);
  - mostly 1 to 4 sentences, with a realistic mix of channels and dates;
  - pre-shuffled, so the first 20 rows are representative (research R4);
  - `sim_*` base answers that genuinely fit each text.

  Iterate until T003 passes.

**Checkpoint**: The dataset exists and passes every content rule. User story work can begin.

---

## Phase 3: User Story 1 - Try the labelling tools without real data (Priority: P1) 🎯 MVP

**Goal**: `load_demo()` returns fictional records, the schema and the descriptions, ready to pass straight into `LabellingProject.create`.

**Independent Test**: With no network access:

1. call `data, schema, descriptions = load_demo()`;
2. create a project with two labellers in `tmp_path`;
3. open a `LabellingSession` and save a valid label for the first record.

### Tests for User Story 1 ⚠️

> Write these tests first and make sure they fail before implementing.

- [X] T005 [US1] Write `load_demo` contract tests in `tests/test_labelling_demo.py`, following `contracts/demo-api.md` § `load_demo`:
  - the result is a `DemoData` and unpacks into three values;
  - `data` follows `data-model.md` `DemoData.data`: columns exactly `feedback_id, text, channel, received_on`, string dtype, and no `sim_*` columns;
  - `schema` and `descriptions` equal the README values, per `data-model.md` `DemoData.schema` and `DemoData.descriptions`;
  - two calls return equal but distinct objects, and mutating one leaves the next call unaffected (FR-008);
  - `load_demo(20).data` equals the first 20 rows of `load_demo().data`;
  - `n` values `0`, `201`, `-1`, `2.5`, `"20"` and `True` each raise `LabellingError` mentioning "between 1 and 200";
  - the result passes straight into `LabellingProject.create(..., id_column="feedback_id")` in `tmp_path` with `labellers=["ann", "ben"]`, and a `LabellingSession` can save a label for its first record;
  - `channel` and `received_on` appear in `project.collect()` (FR-002).
- [X] T006 [P] [US1] Add a test in `tests/test_labelling_app.py`, guarded with `pytest.importorskip("marimo")`, that checks two things:
  - for every `load_demo().data.text`, `render_text` output contains no raw `<` or `>` from the source text;
  - non-ASCII characters such as `£` and `é` survive rendering (spec *Edge Cases*).

### Implementation for User Story 1

- [X] T007 [US1] Implement module constants in `src/laurium/labelling/demo.py`:
  - `_DEMO_SCHEMA` (`data-model.md` `DemoData.schema`);
  - `_DEMO_DESCRIPTIONS` (`data-model.md` `DemoData.descriptions`);
  - a private `_read_raw(n)` that reads the packaged CSV via `importlib.resources` with `dtype=str, keep_default_na=False`;
  - validation of `n` as an `int`, not a `bool`, between 1 and 200, raising `LabellingError` (research R4);
  - `_read_raw(n)` returns the first `n` rows.
- [X] T008 [US1] Implement `DemoData` (a `typing.NamedTuple` with fields `data`, `schema` and `descriptions`) and `load_demo(n=None)` in `src/laurium/labelling/demo.py`:
  - drop every `sim_*` column and cast to string dtype (`data-model.md` `DemoData.data`);
  - return freshly built `schema` and `descriptions` dicts on every call;
  - write a NumPy-style docstring with an example.

  Make T005 and T006 pass.
- [X] T009 [US1] Export `DemoData`, `load_demo` and `create_demo_project` from `src/laurium/labelling/__init__.py`. Use a stub `create_demo_project` raising `NotImplementedError` until T013 if US2 is not yet done. Then check that `python -c "import laurium.labelling.demo"` succeeds with marimo uninstalled or blocked via `sys.modules`. Add this check to `tests/test_labelling_demo.py`.

**Checkpoint**: The demo data loads offline and deterministically, and a project can be created and labelled from it (quickstart scenarios 2–3).

---

## Phase 4: User Story 2 - Show the coordinator results straight away (Priority: P2)

**Goal**: `create_demo_project(location)` builds a demo project in one step, pre-filled with labels from `alice`, `bob` and `carol`, so progress, consensus and agreement show results immediately.

**Independent Test**: Call `create_demo_project(tmp_path / "demo")` and immediately check `progress()`, `consensus()` and `agreement()` against SC-004.

### Tests for User Story 2 ⚠️

- [X] T010 [US2] Write `create_demo_project` contract tests in `tests/test_labelling_demo.py`, following `contracts/demo-api.md` § `create_demo_project`. With the defaults:
  - the project has `labellers` `["alice", "bob", "carol"]` and 80 assignments each (`data-model.md` *DemoProject*);
  - `labelled + flagged` per labeller is 56, 40 and 28, matching `data-model.md` `SimulatedLabeller.completion_target` rounded half up, and every ratio is between 0.2 and 0.8 (SC-004);
  - `flagged == 2` per labeller (`data-model.md` `SimulatedLabeller.flags`), each with a non-empty comment, and no flags on overlap records;
  - `consensus()` has at least one `agreed` and one `disagreed` value, and the first overlap record is `agreed` on every field;
  - `agreement()` has a non-null `kappa` and a null `note` for every field;
  - opening a `LabellingSession` for `bob` starts at bob's first unfinished record (US2 acceptance 2).

  Also test the other behaviours:
  - **Determinism (SC-003)**: two calls at two locations give equal `assignments()`, and equal `collect()` after dropping `saved_at`.
  - **Prefill off**: `prefill=False` gives zero labelled records.
  - **Custom labellers**: `labellers=["dan", "erin"]` gives no labels. `labellers=["alice", "dan"]` pre-fills only `alice` (`data-model.md` `SimulatedLabeller.labeller_id`).
  - **Small project**: `n=20` succeeds.
  - **Existing project**: a second call at the same location raises `LabellingError` containing "already contains a labelling project". Every file's bytes and mtime are unchanged (FR-011).

### Implementation for User Story 2

- [X] T011 [US2] Implement `_SIMULATED_LABELLERS` in `src/laurium/labelling/demo.py`. Its entries are `labeller_id → (completion_target, flags)`, per `data-model.md` `SimulatedLabeller.labeller_id`, `SimulatedLabeller.completion_target` and `SimulatedLabeller.flags`. Also add:
  - a fixed tuple of at least four flag comments (research R5), for example "Not sure which department this belongs to";
  - `_DEVIATION_PROBABILITY = 0.15`.
- [X] T012 [US2] Implement `_simulate_labels(raw, assignments, labellers, seed)` in `src/laurium/labelling/demo.py`, following `data-model.md` *SimulatedLabeller* pre-fill rules 1–5 and research R5. It is a pure function:
  - **Plan**: return, per labeller, the ordered list of `(record_id, values_dict)` saves and `(record_id, comment)` flags.
  - **Base answers**: take them from `data-model.md` `DemoRecord.sim_sentiment`, `DemoRecord.sim_urgency` (cast to `int`), `DemoRecord.sim_department` and `DemoRecord.sim_action_required`.
  - **Deviations**: use one `numpy.random.default_rng(seed)`, drawn in labeller → position → field order.
  - **Agreement and disagreement**: never deviate on the first overlap record, and apply the urgency fallback from research R5 (last built-in labeller, last overlap record) when no overlap record disagrees.
  - **Flags**: chosen from labelled non-overlap records.
- [X] T013 [US2] Implement `create_demo_project(location, labellers=None, *, n=None, overlap=0.1, seed=42, prefill=True)` in `src/laurium/labelling/demo.py`:
  1. Call `load_demo(n)` and `LabellingProject.create(..., id_column="feedback_id", overlap=overlap, seed=seed)` (`data-model.md` *DemoProject*), letting the existing "already contains a labelling project" error propagate before anything is written.
  2. When `prefill` is true, write the `_simulate_labels` plan through `LabellingSession.open(location, labeller_id)`, then `.save()` and `.flag()`, for the built-in labellers present only.
  3. Return the opened project.
  4. Write a NumPy-style docstring.

  Make T010 pass.

**Checkpoint**: The demo project shows meaningful progress, consensus and agreement straight away (quickstart scenario 4). US1 tests still pass.

---

## Phase 5: User Story 3 - Follow the documentation with the demo data (Priority: P3)

**Goal**: Every human-labelling Python example in the README and the labelling guide runs unchanged against the demo data.

**Independent Test**: The docs-snippet test (T014) passes in a temporary working directory, with no network access or credentials.

### Tests for User Story 3 ⚠️

- [X] T014 [US3] Add a parametrised docs-snippet test in `tests/test_labelling_demo.py`, following `contracts/demo-api.md` § *Documentation contract*:
  1. Extract the fenced ` ```python ` blocks from `README.md` between `## Human labelling` and the next `## ` heading, and from all of `docs/labelling.md`.
  2. `monkeypatch.chdir(tmp_path)`.
  3. `exec` each document's blocks in order, in one fresh namespace per document.
  4. Assert that at least one block per document references `load_demo`.

### Implementation for User Story 3

- [X] T015 [P] [US3] Update the `## Human labelling` section of `README.md` (research R6):
  - **Introduction**: add a short "Try it with demo data" paragraph stating the data is entirely synthetic (FR-006) and showing `create_demo_project("labelling-demo")`.
  - **Coordinator example**: replace `pd.read_csv("feedback_sample.csv")` and the inline schema with `data, schema, descriptions = load_demo()`. Keep showing the schema dict as an explanatory, non-executed `text` block, or keep it inline if it stays runnable. Set the location to `"labelling-demo"` with an `# on the Analytical Platform: "s3://my-bucket/labelling/feedback"` comment.
  - **Labeller command**: `laurium-label labelling-demo --labeller alice`.
  - **Progress and results example**: open `"labelling-demo"`.
  - **Modules Reference**: update the `labelling` row to mention `load_demo` and `create_demo_project`.
- [X] T016 [P] [US3] Update `docs/labelling.md` (research R6):
  - add a "Try it with demo data" subsection near the top. It covers `load_demo()`, `load_demo(20)`, `create_demo_project(...)` with its pre-filled fictional labellers, and the statement that the data is synthetic (FR-006);
  - switch the step 2 create example to `load_demo()` and `"labelling-demo"`, with an S3 comment;
  - change the step 3 `access_paths()` sample output block from ` ```python ` to ` ```text `;
  - make steps 4–6 open `"labelling-demo"`.

  T014 must pass.

**Checkpoint**: All three stories work. The docs are runnable as written.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Packaging, quality gates and validation across all stories.

- [X] T017 [P] Check packaging:
  - run `uv build --wheel` and confirm `laurium/labelling/data/demo_feedback.csv` is in the wheel (`unzip -l dist/*.whl`) and is under 1 MB (FR-007, FR-013);
  - delete the `dist/` output afterwards.
- [X] T018 [P] Read all 200 records of `src/laurium/labelling/data/demo_feedback.csv` for a privacy review (SC-002, Principle III):
  - confirm every name and organisation is fictional and the text isn't copied from real feedback;
  - check that the `sim_*` answers are plausible;
  - note any fixes and the reviewer in the PR description.
- [X] T019 Run `uv run ruff check`, `uv run ruff format --check --diff` and `uv run mkdocs build`. Fix any issues in `src/laurium/labelling/demo.py`, `tests/test_labelling_demo.py`, `README.md` and `docs/labelling.md`.
- [X] T020 Run `uv run pytest -q -p no:cacheprovider tests/test_labelling_*.py` and `uv run coverage run -m pytest tests/test_labelling_*.py && uv run coverage report`. Confirm everything passes and coverage of `src/laurium/labelling/demo.py` is at least 75%.
- [X] T021 Run the scenarios in `specs/002-demo-data/quickstart.md`:
  - **Automated checks (scenario 1)**: run as part of T019–T020.
  - **Scenarios 2 and 4**: by script.
  - **Scenario 3**: start `laurium-label /tmp/laurium-demo --labeller alice` on a spare port and confirm HTTP 200, then stop it.
  - **Results**: record them in the PR description, and remove `/tmp/laurium-demo`.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: no dependencies.
- **Foundational (Phase 2)**: depends on Setup. T004 depends on T003. Blocks all user stories.
- **US1 (Phase 3)**: depends on Foundational.
- **US2 (Phase 4)**: depends on Foundational and on `load_demo` (T008) from US1, because `create_demo_project` calls it.
- **US3 (Phase 5)**: depends on US1. It depends on US2 only if the docs show `create_demo_project` (T015 and T016 do, so do US3 after US2).
- **Polish (Phase 6)**: depends on all stories.

### Within Each User Story

- Tests (T005, T010, T014) come first and must fail before implementation.
- Constants come before functions, functions before exports, and code before docs.
- `tests/test_labelling_demo.py` and `src/laurium/labelling/demo.py` are shared files, so tasks that touch them run in sequence.

### Parallel Opportunities

- T001 and T002 (different files).
- T006 (`tests/test_labelling_app.py`) alongside T005.
- T015 (`README.md`) and T016 (`docs/labelling.md`).
- T017 and T018 alongside each other and before T019.

---

## Parallel Example: User Story 1

```bash
# Tests in different files, together:
Task: "T005 load_demo contract tests in tests/test_labelling_demo.py"
Task: "T006 render_text demo-text test in tests/test_labelling_app.py"
```

## Parallel Example: User Story 3

```bash
Task: "T015 Update Human labelling section in README.md"
Task: "T016 Add demo section and switch examples in docs/labelling.md"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Phases 1–2: module skeleton and the validated 200-record CSV.
2. Phase 3: `load_demo()`.
3. **Stop and validate** with quickstart scenarios 2–3. This is already useful for trying the app.

### Incremental Delivery

1. Add US2: a one-step pre-filled project, giving the coordinator demo (quickstart scenario 4).
2. Add US3: runnable docs that use the demo.
3. Polish: packaging, privacy review, quality gates and quickstart.

---

## Notes

- `saved_at` is the only non-deterministic value. Exclude it from equality checks.
- Keep the module free of marimo imports. The app is only needed to *view* a demo project.
- Version stays at 0.7.0 (research R7). Bump to 0.8.0 only if 0.7.0 is released first.
