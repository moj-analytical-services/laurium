# Design

## Context

`laurium.labelling` already provides the pieces a demo needs:
- `create_project`, which validates its inputs, assigns items with a seeded
  overlap and writes the `admin/` and `labellers/<id>/` areas;
- `LabellerSession.open(...).save_label`, which validates a label and writes
  it to the labeller's own area;
- `open_project`, which gives `progress`, `labels`, `consolidated` and
  `agreement`;
- the launcher, `python -m laurium.labelling <location> --labeller <id>`.

Field metadata is held as a `FieldSpec`, which has a `kind` and `options`.
Stored items contain only the ID, the text and the declared context columns,
so data passed in other columns is never persisted.

The motivation is in proposal.md and the behaviour is in
specs/labelling-demo/spec.md. This document covers how the demo fits on top
of the existing modules.

## Goals / Non-Goals

**Goals:**
- Build the demo entirely on the public labelling APIs. The demo project is
  then a real project, and simulated labels exercise the same code paths as
  real labelling.
- One implementation shared by Python callers, the CLI and the notebook.
- Deterministic output for fixed inputs, so tests and demonstrations are
  repeatable.

**Non-Goals:**
- Simulating labellers inside the running interface (for example, live
  "other user" activity).
- Simulating free-text, integer or boolean fields. The built-in datasets use
  only `Literal` fields. Disagreement for other kinds is not needed and is
  not built.
- Loading user-supplied or downloaded datasets. Users with real data use
  `create_project`.
- Hosting or deploying a shared demo server.

## Decisions

### Module layout: `laurium.labelling.demo` plus a private data module
- **Public functions** live in `src/laurium/labelling/demo.py`:
  `available_datasets()`, `load_demo_dataset(name)`,
  `create_demo_project(...)`, `compare_to_reference(project, dataset)` and
  `main(argv)`.
- **The fictional records** live in `src/laurium/labelling/_demo_data.py` as
  Python literals.
- **Why literals:** no package-data or `MANIFEST` configuration, no I/O, and
  they work offline. CSV/JSON files under package data were rejected because
  they need hatch include rules and loader code for about 80 short rows.
- **Not re-exported from `laurium.labelling`.** This keeps the main
  namespace focused. It also avoids a `runpy` warning: if the package
  imported `demo`, then `python -m laurium.labelling.demo` would find the
  module already in `sys.modules`.

### `DemoDataset` value object
A frozen dataclass with these fields:
- `name`
- `data`: a DataFrame with `id` and `text`, plus `channel` for `tickets`.
- `schema`: real `Literal[...]` types, the same form a user would pass to
  `create_project` or `BatchExtractor`.
- `descriptions`
- `context_columns`: `()` for `reviews`, `("channel",)` for `tickets`.
- `reference`: a DataFrame with `id` and one column per field.

`load_demo_dataset` builds new DataFrames on each call, so callers can't
change the shared data.

IDs are integers (reviews 1–40, tickets 101–140), which matches the README
examples. `consolidated()` restores integer IDs, so the reference joins on
`id` directly.

The reference labels sit in a separate frame from `data`. That makes it
structurally impossible to pass them to `create_project` by accident.

### `create_demo_project` signature
```
create_demo_project(
    storage_uri, *, dataset="tickets", labellers=("alice", "bob", "carol"),
    overlap_fraction=0.2, seed=0, simulate_fraction=0.0, disagreement=0.15,
    overwrite=False,
) -> LabellingProject
```
- **Order of work:**
  1. Validate the dataset name, `simulate_fraction` and `disagreement`
     first, raising `ValueError` (unknown dataset messages list the
     choices).
  2. Call `create_project`, which validates the remaining inputs and
     raises `ProjectExistsError`.
  3. Simulate labels, if requested.
- **Validation before writing:** checking these inputs before
  `create_project` guarantees that nothing is written on a bad input.

### Simulation through `LabellerSession`
For each labeller, at index `i`:
- open `LabellerSession.open(project.storage, labeller)`;
- order its items as shared items first, then unshared, each group in
  presentation order;
- take the first `floor(simulate_fraction * len(items))` items;
- for each one, call `save_label` with the noisy reference values.

**Why this approach:**
- **Real code path.** Going through the session gives validation and the
  normal per-labeller storage keys for free. Simulated labels are therefore
  indistinguishable from interface labels in `labels()` and `agreement()`.
- **Floor rounding.** Rounding down guarantees that a fraction below 1
  leaves at least one item unlabelled. If `f*n ≥ shared`, it still labels
  every shared item, because the shared count is an integer.
- **Rejected alternative.** Writing label JSON directly was rejected: it
  would duplicate the storage format and could drift from it.

### Deterministic, independent noise
- **Random generator per labeller:** `numpy.random.default_rng([seed, i])`.
- **Per item and field:**
  - if `rng.random() < disagreement`, the value is `rng.choice` from the
    field's other `options`;
  - otherwise, the reference value is used.
- **Repeatable.** The same inputs give the same labels.
- **Independent.** Labellers draw from independent streams, so they disagree
  on different items, which is what makes the kappa values meaningful.
- **Disagreement of 0** takes the reference value every time.
- **Python types.** Values chosen from `options` are converted back to plain
  Python values (not numpy scalars) before saving.

### Reference comparison helper
- **What it returns.** `compare_to_reference(project, dataset)` returns one
  row per field with columns `field`, `n_items`, `n_matching` and
  `match_rate`.
- **Which items count.** It joins `project.consolidated()` to
  `dataset.reference` on the ID column, and counts only items that have a
  consolidated value. Unlabelled items and ties count as missing.
- **Why a library helper.** Keeping it in the library rather than the
  notebook makes it testable, and it mirrors the evaluation analysts will
  run against LLM output.

### CLI: `python -m laurium.labelling.demo`
- **Arguments.** An argparse `main(argv)` with:
  - positional `location`;
  - `--dataset {reviews,tickets}`;
  - `--labellers ID [ID ...]`;
  - `--overlap`;
  - `--seed`;
  - `--simulate FRACTION`;
  - `--disagreement RATE`;
  - `--overwrite`.

  Defaults are shown in the help via `ArgumentDefaultsHelpFormatter`.
- **Errors.**
  - `ProjectExistsError`, `ProjectValidationError`, `ValueError` and
    `StorageError` are printed as `Error: …` to stderr and exit with
    status 1.
  - The existing-project message adds "use --overwrite to replace it".
  - argparse handles unknown datasets and bad numbers, exiting with
    status 2.
- **Output on success.**
  - `project.summary()`.
  - The number of simulated labels.
  - For each labeller, `python -m laurium.labelling <shlex-quoted location>
    --labeller <id>`.
  - If marimo is missing, a hint to install `laurium[labelling]`, found with
    `importlib.util.find_spec`. Creating the demo never imports marimo.

### Notebook: `notebooks/marimo/labelling_demo.py`
A marimo app in the same style as the existing notebooks: markdown guidance
and progressive, form-gated cells.
1. **Introduction**, covering what the demo shows and that the data is
   fictional.
2. **Settings form** (`mo.ui.batch(...).form()`):
   - dataset dropdown;
   - labellers text, comma-separated;
   - sliders for overlap, simulated fraction and disagreement;
   - location text, defaulting to `labelling-demo`;
   - overwrite checkbox.

   Later cells call `mo.stop` until the form is submitted. Errors are shown
   with `mo.callout`.
3. **Project summary and launch commands.** One command per labeller,
   copyable, with a note that each labeller runs it in a terminal.
4. **Results.** A refresh button (`mo.ui.run_button`) re-runs
   `open_project(location)` and then shows:
   - `progress()`;
   - `consolidated()`;
   - `agreement()`;
   - `compare_to_reference(...)`.

**Why not launch the interface from the notebook:** the notebook does not
start the interface itself. A nested marimo server from inside a marimo app
is fragile, and the printed commands are what users will run with real data.

### Documentation
- In the README Human Labelling section, a short **"Try the demo"**
  subsection at the top, with the CLI command, the launch command and the
  Python equivalent.
- In the Notebooks section, a **"Labelling demo notebook"** entry.

## Risks / Trade-offs

- **[Repeatability across numpy versions].** numpy can change the stream
  behind `default_rng` → Repeatability is promised only for the same
  environment. Tests assert run-to-run equality, not fixed golden values.
- **[Too few disagreements in small runs].** Spread over few shared items,
  the default rate might yield no disagreement → The defaults give 8 shared
  tickets × 4 fields × 3 labellers (96 draws at 0.15). A test pins the
  default-configuration case to show at least one disagreement.
- **[Demo left on S3 holding the demo labellers].** Users may create a demo
  at a real bucket prefix → The data is fictional and the same access
  guidance applies. The README recommends a local folder.
- **[Notebook coverage].** Marimo UI flows are hard to unit test →
  - The logic lives in `demo.py`, which is unit tested.
  - The notebook is checked with `marimo check`, plus an import/run smoke
    test.
  - It is exercised manually or with a browser once.
- **[Dummy text quality].** Hand-written texts can look artificial or
  one-sided → Include a mix of classes, including some ambiguous items, and
  write the reference labels deliberately.
