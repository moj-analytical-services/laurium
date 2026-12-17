# Proposal

## Why

Trying the human-labelling app today means first finding some data, writing a
schema and creating a project by hand. That gets in the way of a quick
evaluation by analysts, of demonstrations to non-technical labellers, and of
manual testing during development. A ready-made demo project with fictional
data lets anyone see the labelling interface, and the results and agreement
outputs, within a minute.

## What Changes

- Add two built-in fictional demo datasets, each with a schema, field
  descriptions and reference labels:
  - `reviews`: binary sentiment, `ai_label: Literal[0, 1]`.
  - `tickets`: multi-field support tickets with `sentiment`, `urgency`,
    `department` and `action_required`, plus a read-only `channel` context
    column.
- Add a Python function that creates a demo labelling project from either
  dataset at a given location. It takes configurable labellers, an overlap
  fraction and a seed.
- Add optional simulated labelling. Demo labellers can have some or all of
  their assigned items pre-labelled, with a controllable rate of deliberate
  disagreement. Progress, labels, consolidated results and inter-rater
  agreement then have something to show without anyone labelling by hand.
- Add a command, `python -m laurium.labelling.demo <location>`. It creates the
  demo project and prints the command each labeller uses to open the
  interface.
- Add a marimo notebook, `notebooks/marimo/labelling_demo.py`. It walks
  through creating a demo project with the same function, launching the
  interface, and then reviewing progress, consolidated labels, agreement and
  a comparison with the reference labels.
- Document the demo in the README: in the Human Labelling section and in the
  Notebooks section.

## Capabilities

### New Capabilities
- `labelling-demo`: Built-in fictional datasets and tooling that create a
  ready-to-use demonstration labelling project, optionally with simulated
  labels. Available from Python, the command line and a notebook.

### Modified Capabilities
<!-- None: the demo uses the existing project, assignment, interface, results
     and agreement behaviour without changing their requirements. -->

## Impact

- **New code:**
  - `src/laurium/labelling/demo.py`: datasets API, demo-project creation,
    label simulation and the CLI entry point.
  - A private module holding the fictional demo data as Python literals, so
    no package-data configuration or network access is needed.
- **New notebook:** `notebooks/marimo/labelling_demo.py`. It needs marimo
  (the `labelling` or `notebooks` extra).
- **Tests:** a new `tests/test_labelling_demo.py`.
- **Docs:** `README.md`.
- **Dependencies:** no new ones. Creating the demo project, simulating labels
  and running the CLI do not need marimo; only the interface and the notebook
  do.
- **APIs:** additive only. No change to existing labelling functions or to
  the storage layout.
