# Quickstart: Validating the Human Labelling Interface

Runnable scenarios that prove the feature works end to end. API details are in
[contracts/python-api.md](./contracts/python-api.md); file layout in
[contracts/storage-layout.md](./contracts/storage-layout.md); screen behaviour in
[contracts/labeller-app.md](./contracts/labeller-app.md). Use only synthetic data.

## Prerequisites

```bash
uv sync --all-extras --group dev
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

## 1. Automated checks (no network, no credentials)

```bash
uv run ruff check && uv run ruff format --check
uv run coverage run -m pytest tests && uv run coverage report
```

Expected: all tests pass, including the new `tests/test_labelling_*.py` files; total coverage
stays at or above 75%.

## 2. Coordinator: create a local project (US2)

In a Python session, build a 100-row synthetic DataFrame with a `text` column and the
four-field customer-feedback schema from the README, then call `LabellingProject.create(...)`
with `location="/tmp/laurium-label-demo"`, `labellers=["alice", "bob", "carol"]`,
`overlap=0.1`, `seed=42`.

Expected:

- `/tmp/laurium-label-demo` matches the storage layout contract.
- `project.assignments()` shows exactly 10 overlap records assigned to all three labellers and
  the other 90 assigned once, with per-labeller totals of 40, 40, 40 (30 + 10 each).
- Re-creating in a fresh directory with the same seed gives identical assignments.
- `labellers/alice/records.parquet` contains no records that are assigned only to bob or carol.
- Invalid inputs (`overlap=1.5`, missing text column, schema containing `list[str]`) raise
  `LabellingError` with a message naming the problem.

## 3. Labeller: label records in the app (US1)

```bash
uv run laurium-label /tmp/laurium-label-demo --labeller alice
```

Open the printed URL. Expected:

- Header shows `0 of 40`; record text is fully visible; each field shows its description and
  only its allowed values; `Save & next` stays disabled until all four fields are set.
- Label three records, flag one with a comment, stop the server, relaunch: the app opens on the
  first unlabelled record and earlier answers are pre-filled when navigating back.
- Change one saved answer; the new value is what the coordinator sees.

Repeat briefly as `bob` in a second terminal at the same time (use `--port 8082`), saving on
both; no labels are lost.

## 4. Coordinator: progress, results and agreement (US2, US3)

With `LabellingProject.open("/tmp/laurium-label-demo")`:

- `.progress()` reports alice's `labelled`/`flagged` counts matching what was done in step 3.
- `.collect()` returns one row per assignment; unlabelled rows have `status == "unlabelled"`;
  `urgency` values are integers, not strings.
- `.consensus()` returns one row per record with `__agreement` columns.
- `.agreement()` returns one row per field. With only partial labelling it reports counts and,
  where needed, a `note` explaining why kappa cannot be computed. For an automated check, the
  unit tests seed two labellers agreeing on 9 of 10 overlap records and expect 90% agreement.

## 5. Analytical Platform smoke test (manual, optional)

On AP JupyterLab with an S3 project location the coordinator owns:

1. Create a project at `s3://<bucket>/<prefix>/demo` with two labellers.
2. In Control Panel, grant each labeller read/write restricted to the path from
   `project.access_paths()`.
3. As a labeller, run `laurium-label s3://<bucket>/<prefix>/demo` and open
   `https://<username>-jupyter-lab-tunnel.tools.analytical-platform.service.justice.gov.uk`.

Expected: the labeller can label their records; attempting to open another labeller's prefix (e.g.
`--labeller <other>`) fails with the "ask your coordinator" access message and shows no data.
