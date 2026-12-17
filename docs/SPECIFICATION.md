# Feature specification: human labelling interface

> **Status: built.** The package is `src/laurium/labelling/`. Unit tests
> cover the logic behind AC1–AC30. The parts that live only in the app
> (showing saved labels in AC16, and the name handling and "not in the
> allocation" message in AC20–AC22) and AC31–AC33 have been checked by hand
> on one machine with a local labelling location, but not yet in Analytical
> Platform workspaces.

## Problem statement

Laurium extracts structured labels from free text using a schema of field
names and allowed values. Checking those labels, and building evaluation sets,
needs people to label the same text by hand against the same schema. People
without a technical background can't easily do that today. Large datasets
also need several people labelling different rows, with some rows labelled
by everyone so that agreement between labellers can be measured.

## User story

As an analyst, I want to give non-technical colleagues a simple interface
that shows each text and asks for a value for every field in my Laurium
schema, so that I get a table of human labels in the same shape as Laurium's
output, and a measure of how well labellers agree.

## Scope

**In:**

- A labelling package, `src/laurium/labelling/`, holding all logic, and a
  marimo app on top of it.
- Each labeller runs the app in their own Analytical Platform workspace.
- Label fields read from the same `schema` and `descriptions` dictionaries
  passed to
  `src/laurium/decoder_models/pydantic_models.py::make_dynamic_example_model`.
- Supported field types: `Literal[...]`, `str`, `int`, `float`, `bool` and
  `list[Literal[...]]` (multi-select).
- Setting up a labelling job: the analyst writes the rows to label, the
  field definitions and the allocation to a shared labelling location.
- Allocating rows to labellers: most rows go to one labeller, and a set
  fraction goes to every labeller.
- The labeller identified by their platform username.
- Labellers can skip a row, mark it "unsure" and edit earlier labels.
- Labels saved as you go to the labelling location, with resume.
- Export of a wide table (one column per schema field) and a long table of
  the shared rows.
- Agreement scores (Cohen's or Fleiss' kappa) for each field on the shared
  rows.

**Out (later work or done elsewhere):**

- Deployment as a hosted Analytical Platform app.
- Granting S3 bucket access, which is done through the Analytical Platform
  Control Panel.
- Reassigning rows after labelling has started.
- Agreement scores for free-text and numeric fields.
- Moving the existing flat test files into folders that mirror `src/`.

## Definitions

- **Labelling location:** where a job's files live. It is an S3 prefix
  (`s3://bucket/prefix`) shared by the analyst and every labeller, or a local
  directory for tests and single-user runs.
- **Shared rows:** rows every labeller labels, used to measure agreement.
- **Overlap fraction:** the share of all rows that are shared rows, from 0
  to 1.
- **Status:** each saved label has the status `labelled`, `skipped` or
  `unsure`.

## Acceptance criteria

### Schema

- AC1: Given a schema whose fields all use supported types, when it is
  loaded, then each field has its name, description, type and (for
  `Literal`, `bool` and `list[Literal]`) its allowed options.
- AC2: Given a schema with an unsupported type (for example `dict`), when it
  is loaded, then a `ValueError` names the field and its type.
- AC3: Given a field with no entry in `descriptions`, when the schema is
  loaded, then the field's description is an empty string.
- AC4: Given a submitted value, when it is checked against the schema, then
  it is converted to the field's type (`"1"` becomes `1` for
  `Literal[0, 1]`), or rejected with a `ValueError` if it isn't allowed.

### Setting up a job

- AC5: Given a `DataFrame`, its text column, a schema, labeller names, an
  overlap fraction, a seed and a labelling location, when a job is set up,
  then the location holds the rows to label, the field definitions and the
  allocation.
- AC6: Given a `DataFrame` with columns other than the ID and text, when a
  job is set up, then only the row ID and text are written.
- AC7: Given field definitions read back from the location, when they are
  loaded, then they match the original schema, including option types.

### Allocation

- AC8: Given the same rows, labeller names, overlap fraction and seed, when
  rows are allocated, then the allocation is always the same.
- AC9: Given an overlap fraction `f` and `n` rows, when rows are allocated,
  then `round(f * n)` rows go to every labeller and every other row goes to
  exactly one labeller.
- AC10: Given the rows that aren't shared, when they are split, then each
  labeller's count differs from every other labeller's by at most 1.
- AC11: Given an overlap fraction outside 0 to 1, no labellers, duplicate
  labeller names or duplicate row IDs, when rows are allocated, then a
  `ValueError` explains the problem.
- AC12: Given no ID column name, when rows are allocated, then each row's ID
  is its position in the input.
- AC13: Given a location that already holds a job or saved labels, when a
  job is set up there, then a `ValueError` is raised rather than the job
  being overwritten or old labels being attached to the new job.

### Saving labels

- AC14: Given a labeller saves, skips or marks a row "unsure", when the save
  completes, then a new record exists under that labeller's part of the
  location. It holds the row ID, labeller name, how the name was obtained,
  UTC time, status and field values. Existing records are never changed.
- AC15: Given a labeller has saved more than one record for a row, when
  labels are read back, then the latest record is used and earlier records
  are kept.
- AC16: Given a labeller reopens the app, when their rows are loaded, then
  rows with no saved record come first and their saved labels are shown.
- AC17: Given values read back from the location, when they are loaded,
  then they have the schema's types (an `int` option comes back as `int`).
- AC18: Given a local directory or an S3 prefix, when labels are saved and
  read back, then the results are the same.
- AC19: Given two labellers saving at the same time, when both saves
  complete, then no record from either is lost.

### Identity

- AC20: Given the app runs in an Analytical Platform workspace, when it
  starts, then the labeller is the platform username and can't be changed
  in the app.
- AC21: Given the platform username can't be found, or the lookup fails
  for any reason, when the app starts, then it asks the labeller to type
  their name and records that the name was typed. No error stops the app.
- AC22: Given a labeller who isn't in the allocation, when the app starts,
  then it says so and shows no rows.

### Export

- AC23: Given saved labels, when the wide table is exported, then it has the
  row ID, the text and one column per schema field, using the schema field
  names. It matches the shape of the README examples.
- AC24: Given a shared row labelled by several people, when the wide table
  is exported, then the row appears once per labeller and a `labeller`
  column says whose labels they are.
- AC25: Given shared rows, when the long table is exported, then there is
  one row per row ID, labeller and field, with the value and status.

### Agreement

- AC26: Given two labellers, when agreement is calculated, then each
  `Literal` and `bool` field has a Cohen's kappa. With three or more
  labellers, each field has a Fleiss' kappa.
- AC27: Given a `list[Literal]` field, when agreement is calculated, then
  each option is scored as a separate yes/no answer.
- AC28: Given shared rows that a labeller skipped or marked "unsure" for a
  field, when agreement is calculated, then those rows are left out of that
  field's score and the number left out is reported.
- AC29: Given a field with fewer than two rows every labeller answered,
  when agreement is calculated, then its score is missing and the reason is
  reported, with no error raised.
- AC30: Given `str`, `int` and `float` fields, when agreement is calculated,
  then they have no score.

### App

- AC31: Given a labeller and their allocation, when the app runs, then it
  shows one text at a time with each field's description and an input that
  suits its type: a dropdown or radio buttons for `Literal`, a checkbox for
  `bool`, a multi-select for `list[Literal]`, and a text or number box
  otherwise.
- AC32: Given a labeller uses save, skip or "unsure", when they click it,
  then the record is written immediately and the next unlabelled row is
  shown.
- AC33: Given the app is open, when a labeller looks at it, then it shows
  how many of their rows are done.

## Interfaces and constraints

- **Package:** `src/laurium/labelling/`, made up of `schema.py`,
  `allocation.py`, `storage.py`, `store.py`, `identity.py`, `export.py`,
  `agreement.py`, `app.py` and `__main__.py`. Only `app.py` imports marimo.
  `app.py` is excluded from the coverage floor because it is checked by
  hand.
- **Inputs:** a pandas `DataFrame`, the name of its text column, an optional
  ID column, the schema and descriptions, labeller names, the overlap
  fraction, a seed and a labelling location.
- **Storage:** a job's location holds `job.json`, which contains the rows to
  label, the field definitions and the allocation. It also holds one small
  JSON record per saved label, at
  `labels/<labeller>/<UTC time>-<random id>.json`. Plain S3 can't append to
  a file, so each save writes a new object with a unique name. S3 writes
  use `If-None-Match`, and local writes link a complete temporary file into
  place, so an existing object is never overwritten and a reader never sees
  a half-written record. S3 access uses `boto3`, which is already a
  dependency, and the standard AWS credential chain.
- **Running the app:** `python -m laurium.labelling LOCATION` serves the
  app with `marimo run` on `127.0.0.1:8081`, and `--port` and `--host`
  change that. The Analytical Platform's JupyterLab guidance says a
  workspace app must listen on port 8081. The app is then reached at the
  user's own tunnel address, which only that user can open. Whether the
  app works through that tunnel, and how it runs in other workspace types
  such as Visual Studio Code, isn't yet confirmed.
- **Access:** every labeller needs read and write access to the job's S3
  prefix, granted through the Control Panel. Every labeller can read every
  row in the job, not only their own allocation. Every labeller can also
  write anywhere under the prefix, so the labeller name on a record shows
  who labelled it but can't prove it. That is accepted because labellers are
  trusted colleagues.
- **Dependencies:** a new `labelling` extra holding `marimo`,
  `scikit-learn` and `statsmodels`, and also included in `all`. The core
  package gains no dependencies.
- **Privacy:** the text and labels may be sensitive. A job stores only the
  row ID and text from the input. Logs hold row IDs and counts, never the
  text or label values. Each module logs through
  `logging.getLogger(__name__)`, and otherwise follows
  [LOGGING.md](LOGGING.md).
- **Standards:** code follows [CODING_STANDARDS.md](CODING_STANDARDS.md).

## Validation plan

Tests follow [TESTING.md](TESTING.md) and live in `tests/test_labelling/`,
with one test file per module. S3 is mocked at the `boto3` client; no test
uses AWS.

| Criteria | Evidence |
| --- | --- |
| AC1–AC4 | Unit tests, using both README schemas |
| AC5–AC7 | Unit tests writing under `tmp_path` |
| AC8–AC13 | Unit tests over several labeller counts and seeds |
| AC14–AC19 | Unit tests under `tmp_path` and with a mocked S3 client; the app showing saved labels (AC16) by hand |
| AC20–AC22 | Unit tests with the platform lookup mocked; the app's name handling by hand |
| AC23–AC25 | Unit tests comparing with the README tables |
| AC26–AC30 | Unit tests against published worked examples |
| AC31–AC33 | Manual run in two Analytical Platform workspaces sharing one S3 prefix, with screenshots |

CI runs Ruff and pytest with coverage on Python 3.13 and 3.14.

## Open questions

- Does the platform username lookup work in a real workspace?
  `identity.py::platform_username` reads it from the AWS identity returned
  by `sts.get_caller_identity`, expecting a role named
  `alpha_user_<username>`. That role name hasn't been confirmed in a
  workspace. If the lookup fails, the app asks for a typed name (AC21).
- Does the app run the same way in Visual Studio Code workspaces as in
  JupyterLab?
