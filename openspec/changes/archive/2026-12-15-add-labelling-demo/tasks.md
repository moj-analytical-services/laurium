# Tasks

## 1. Demo datasets

- [x] 1.1 Write `src/laurium/labelling/_demo_data.py`:
  - 40 fictional `reviews` records (integer IDs 1–40, a review text and a reference `ai_label` of 0 or 1), covering both classes and a few ambiguous texts.
  - 40 fictional `tickets` records (IDs 101–140, ticket text, `channel` from email/web/phone/chat, and reference `sentiment`, `urgency`, `department`, `action_required`), covering every option of every field.

  Verify the module imports and every record has the expected keys.
- [x] 1.2 In `src/laurium/labelling/demo.py`, add:
  - a frozen `DemoDataset` dataclass (`name`, `data`, `schema` with real `Literal` types, `descriptions`, `context_columns`, `reference`);
  - `available_datasets()`;
  - `load_demo_dataset(name)`, which returns fresh DataFrames each call and raises a `ValueError` listing the names for an unknown dataset.

  Do not import marimo, and do not re-export from `laurium.labelling`. Verify with new tests in `tests/test_labelling_demo.py`:
  - sizes of at least 30;
  - schema and description contents;
  - every reference value allowed by `fields_from_schema`;
  - the `tickets` `channel` column;
  - IDs unique;
  - the unknown-name error;
  - returned frames not shared between calls.

## 2. Demo project creation and simulated labels

- [x] 2.1 Implement `create_demo_project(storage_uri, *, dataset="tickets", labellers=("alice", "bob", "carol"), overlap_fraction=0.2, seed=0, simulate_fraction=0.0, disagreement=0.15, overwrite=False)`. It validates the dataset name, `simulate_fraction` and `disagreement` (each 0–1, `ValueError`) before writing, then calls `create_project` with the dataset's context columns and no reference columns. Verify with tests:
  - the default project has the `tickets` schema, the three labellers, 8 shared items and `channel` context;
  - it opens with `open_project` and `LabellerSession.open`;
  - no reference values appear in the stored admin or labeller items;
  - `ProjectExistsError` is raised without overwrite and the existing project is unchanged;
  - out-of-range fraction or rate writes nothing.
- [x] 2.2 Implement label simulation. For each labeller:
  - open `LabellerSession.open(project.storage, labeller)`;
  - order items shared first, then unshared, each group in presentation order;
  - label the first `floor(simulate_fraction * n)` items with `save_label`;
  - draw values from `numpy.random.default_rng([seed, labeller_index])`, replacing each field's reference value with probability `disagreement` by a different option, converted to plain Python values.

  Verify with tests:
  - no labels by default;
  - fraction 1 labels every assigned item, and `agreement()` has a row per field;
  - a partial fraction at least the shared proportion labels all shared items by everyone and leaves at least one unlabelled item per labeller;
  - identical settings give identical `labels()` values;
  - a disagreement rate of 0 matches the reference and gives 100% agreement;
  - the default full simulation has every value allowed and at least one shared-item disagreement.
- [x] 2.3 Implement `compare_to_reference(project, dataset)`. It returns one row per field (`field`, `n_items`, `n_matching`, `match_rate`), counting only items with a consolidated value. Verify with tests:
  - rate 1.0 for every field when disagreement is 0;
  - `n_items` equals the number of consolidated non-missing values under partial simulation;
  - all-zero `n_items` (with `match_rate` missing) when nothing is labelled.

## 3. Command-line demo

- [x] 3.1 Add `main(argv)` and an `if __name__ == "__main__"` entry point to `demo.py` for `python -m laurium.labelling.demo`:
  - Arguments: positional `location`; `--dataset {reviews,tickets}`, `--labellers`, `--overlap`, `--seed`, `--simulate`, `--disagreement`, `--overwrite`; defaults shown in `--help`.
  - On success, print `project.summary()`, the number of simulated labels and a shlex-quoted `python -m laurium.labelling <location> --labeller <id>` line per labeller, plus an install hint when marimo is missing.
  - On known errors, print `Error: …` to stderr and return 1, with the existing-project message naming `--overwrite`.

  Verify with tests calling `main([...])` with `capsys`:
  - the reviews demo creates a project, prints a launch command per labeller and returns 0;
  - an existing project returns 1 with the `--overwrite` hint and no traceback;
  - an out-of-range `--simulate` returns non-zero and writes nothing;
  - an unknown `--dataset` exits non-zero;
  - `--help` lists every option.

  Also run `.venv/bin/python -m laurium.labelling.demo <tmpdir> --simulate 0.5` once and confirm there is no runpy warning.
- [x] 3.2 Add a "Try the demo" subsection at the start of the README "Human Labelling" section, covering:
  - the CLI command, including the simulated-labels option;
  - the launch command for a labeller;
  - the Python equivalent with `create_demo_project` and `compare_to_reference`;
  - that the data is fictional and a local folder is recommended.

  Verify the documented commands and snippet run as written against a temporary folder.

## 4. Demo notebook

- [x] 4.1 Create `notebooks/marimo/labelling_demo.py`, a marimo app with:
  - an introduction noting the data is fictional;
  - a settings form (dataset, comma-separated labellers, overlap/simulate/disagreement sliders, location defaulting to `labelling-demo`, overwrite);
  - project creation through `create_demo_project`, with errors shown in a callout;
  - a summary and per-labeller launch commands;
  - a refresh `run_button` that re-opens the project and shows `progress()`, `consolidated()`, `agreement()` and `compare_to_reference(...)`.

  Verify that `.venv/bin/marimo check notebooks/marimo/labelling_demo.py` passes and that a smoke test runs the app's cells without error (cells gated by the form stop cleanly).
- [x] 4.2 Exercise the notebook once in a browser:
  1. Create a `tickets` demo with simulated labels and confirm the summary, launch commands, progress, consolidated, agreement and reference-comparison outputs appear.
  2. Label an item through `python -m laurium.labelling <location> --labeller alice`.
  3. Refresh and confirm the outputs include it.
- [x] 4.3 Add a "Labelling demo notebook" entry to the README "Notebooks" section, with the `uv run marimo run notebooks/marimo/labelling_demo.py` command. Verify the path and command are correct.

## 5. Integration checks

- [x] 5.1 Run the full labelling test suite (`.venv/bin/pytest -q tests/test_labelling_*.py`), `ruff check` and `ruff format --check` on the changed files, and `openspec validate add-labelling-demo --strict`. All pass.

## Workflow follow-up

- Archive the change once reviewed, syncing the `labelling-demo` spec into `openspec/specs/`.
