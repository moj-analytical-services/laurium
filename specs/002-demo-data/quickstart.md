# Quickstart: Validating the Demo Data

These scenarios show the feature works end to end. The API is described in
[contracts/demo-api.md](./contracts/demo-api.md) and the dataset rules in
[data-model.md](./data-model.md).

## Prerequisites

```bash
uv sync --all-extras --group dev
```

No network access or cloud credentials are needed.

## 1. Automated checks

```bash
uv run ruff check && uv run ruff format --check
uv run pytest tests/test_labelling_demo.py
uv run coverage run -m pytest tests && uv run coverage report
```

Expected:

- `test_labelling_demo.py` passes, including the documentation test (SC-005);
- coverage stays at or above 75%.

## 2. Load the demo data (US1)

In a Python session, call `load_demo()` and `load_demo(20)`.

Expected:

- 200 rows with columns `feedback_id`, `text`, `channel`, `received_on` and nothing else;
- the schema and descriptions match the README;
- `load_demo(20).data` equals the first 20 rows of `load_demo().data`;
- `load_demo(0)` and `load_demo(201)` raise `LabellingError`.

## 3. Label demo records in the app (US1)

```bash
uv run python -c "from laurium.labelling.demo import create_demo_project; create_demo_project('/tmp/laurium-demo', prefill=False)"
uv run laurium-label /tmp/laurium-demo --labeller alice
```

Open the printed URL. Expected:

- the header shows `0 of 80`;
- the text reads as realistic, fictional customer feedback;
- records containing `<b>`-like text, `&`, `£` or `é` display literally;
- the long multi-paragraph record scrolls.

## 4. Pre-filled demo project (US2)

```bash
rm -rf /tmp/laurium-demo
uv run python -c "from laurium.labelling.demo import create_demo_project as c; p = c('/tmp/laurium-demo'); print(p.progress()); print(p.agreement())"
```

Expected:

- `progress()` shows alice 56, bob 40 and carol 28 records done out of 80 each, with at least
  one flagged per labeller;
- `agreement()` shows a kappa and no note for all four fields;
- `consensus()` contains both `agreed` and `disagreed`;
- relaunching the app as `bob` opens on bob's first unfinished record, with earlier answers
  filled in;
- running the same command again without `rm` fails with "already contains a labelling
  project", and the files are unchanged.

## 5. Privacy review (SC-002)

Read `src/laurium/labelling/data/demo_feedback.csv` in the PR diff. Expected: no names, contact
details, addresses or references. The automated pattern checks in scenario 1 back this up but
do not replace the human review.
