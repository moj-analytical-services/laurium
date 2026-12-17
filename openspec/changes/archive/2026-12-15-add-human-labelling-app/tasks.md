# Tasks

## 1. Package scaffolding and dependencies

- [x] 1.1 Add the optional extra `labelling = ["marimo>=0.26.0"]` to `pyproject.toml`, add marimo to `all` if not already there, run `uv lock`, and verify `uv sync --extra labelling` succeeds
- [x] 1.2 Create the `src/laurium/labelling/` package with an `__init__.py` docstring, and verify `uv run python -c "import laurium.labelling"` succeeds in an environment without marimo installed

## 2. Schema field mapping (`fields.py`)

- [x] 2.1 Implement `FieldSpec` and `fields_from_schema(schema, descriptions)`. Support `Literal` with str, int or bool values (as `choice`), `bool`, `int` and `str`. Raise errors that name the field for unsupported types and for description keys that are not schema fields. Treat missing descriptions as empty. Verify with new tests in `tests/test_labelling_fields.py`
- [x] 2.2 Implement JSON serialisation and deserialisation of FieldSpecs that keeps option value types, plus label validation via `make_dynamic_example_model`: reject unanswered non-text fields, allow an empty `str`, and report the failing field names. Verify with round-trip tests (`Literal[1..5]` stays int, `Literal["yes","no"]` stays str) and validation tests

## 3. Work assignment (`assignment.py`)

- [x] 3.1 Implement the pure `assign(item_ids, labellers, overlap_fraction, seed)` from design Decision 4 (shared count `floor(f*n + 0.5)`, round-robin remainder, seeded shuffled presentation order). Verify with tests in `tests/test_labelling_assignment.py` covering: 100 items, 4 labellers, f=0.1 gives 10 shared items and remainders of 23/23/22/22; f=0 gives no overlap; f=1 gives everyone everything; a single labeller gets everything; every item is covered; results are deterministic for the same seed; results do not depend on input row order
- [x] 3.2 Add an assignment summary (assigned and shared counts per labeller), and verify the totals in the 100/4/0.1 case are 32 or 33 per labeller with 10 shared each

## 4. Storage backends (`storage.py`)

- [x] 4.1 Implement the `Storage` protocol (`read_bytes`, `write_bytes`, `exists`, `list`, `delete_prefix`), `LocalStorage` (pathlib) and `S3Storage` (boto3, default credential chain), plus a `storage_from_uri` factory. Verify with tests in `tests/test_labelling_storage.py`: local tests use `tmp_path`, and S3 tests use a mocked boto3 client via pytest-mock, including AccessDenied and NoSuchKey mapped to Laurium access and not-found errors
- [x] 4.2 Implement safe path helpers: labeller-ID validation (`[A-Za-z0-9._@+-]`, rejects `.`, `..`, empty and separators), lowercased area names, and URL-safe base64 item keys. Verify that tests reject `../admin` and `a/b` and accept `alice@example.gov.uk`

## 5. Project creation and reopening (`project.py`)

- [x] 5.1 Implement `create_project(df, id_column, text_column, schema, descriptions, labellers, overlap_fraction, storage_uri, seed, context_columns=None, overwrite=False)`. Validate all inputs before writing anything (missing columns, duplicate or null IDs, labeller list rules including case-insensitive duplicates, overlap range, field types). Write the labeller areas, then `admin/items.jsonl` and `admin/assignment.json`, then `admin/project.json` last, following the design Decision 3 layout. Verify with tests in `tests/test_labelling_project.py` for each invalid-input scenario (asserting storage is untouched) and for the README binary and multi-field examples
- [x] 5.2 Implement the overwrite protection (an error when `admin/project.json` exists, unless `overwrite=True` is set, which deletes the prefix first) and `open_project(storage_uri)`, which restores typed fields. Verify with tests that an existing project with saved labels is unchanged after a refused create, and that reopened choice values keep their types
- [x] 5.3 Verify the isolation layout with a test: in a two-labeller project, each `labellers/<id>/` contains only that labeller's items plus their manifest, and no labeller area contains the full dataset, the assignment map or other labellers' IDs

## 6. Labeller session and identity (`session.py`, `identity.py`)

- [x] 6.1 Implement `LabellerSession.open(storage_uri, labeller_id)`, which reads only `labellers/<id>/`, with items in presentation order, `get_label`, `save_label` (validate, then write one object per item with `saved_at`, last write wins), `progress`, `first_unlabelled` and `next_unlabelled` (wrapping). Verify with tests in `tests/test_labelling_session.py`, including resume after reopening and revising a label, using a recording `Storage` wrapper to assert that no keys outside the labeller's area are read or written
- [x] 6.2 Implement identity resolution: personal mode (explicit ID or `LAURIUM_LABELLER`) and hosted mode (a trusted header name: validate, lowercase, check the manifest exists, refuse explicit ID and query overrides, deny when the header is missing). Map storage and unknown-labeller failures to generic access-denied or not-a-labeller errors. Verify with tests covering each access-control scenario, including mixed-case header matching and a spoofed query parameter being ignored
- [x] 6.3 Make sure error messages and logging from session and storage include only item IDs, never text or label values. Verify with a test that forces a storage write failure and checks the raised message and the `caplog` output contain no item text

## 7. Labelling app (`app.py`, `__main__.py`)

- [x] 7.1 Implement the packaged marimo app from design Decision 6: identity resolution, progress, `mo.plain_text` item rendering with a read-only context table, type-mapped controls with descriptions and no defaults, save with field-level error messages, previous, next and next-unlabelled navigation, and a completion message. Verify by labelling a temporary local project manually in `uv run python -m laurium.labelling <tmp-uri> --labeller alice`
- [x] 7.2 Implement the `python -m laurium.labelling` launcher (project URI, `--labeller`, `--identity-header`, plus pass-through of marimo host and port options), with an actionable error when marimo is missing. Verify with a `--help` test and a missing-marimo test that patches the import
- [x] 7.3 Add a smoke test that runs the app programmatically (`app.run()`, with CLI arguments overridden) against a temporary project. It checks that the rendered control set matches the schema field kinds and that item text containing `<script>` is rendered as plain text

## 8. Results and agreement (`results.py`, `agreement.py`)

- [x] 8.1 Implement `LabellingProject.progress()`, `labels()` (the long table with typed field columns and `saved_at`) and `consolidated(include_unlabelled=False)` (ID, text, schema-named columns, `n_labellers`, majority vote with missing values on ties), with item IDs restored to their original dtype. Verify with tests in `tests/test_labelling_results.py` covering the majority, tie and unlabelled-inclusion scenarios, and that the columns join cleanly against a `BatchExtractor`-shaped DataFrame
- [x] 8.2 Implement percentage agreement, Cohen's kappa and Fleiss' kappa in numpy, plus `LabellingProject.agreement()` (one row per field: `n_items`, `n_excluded`, `percent_agreement`, `kappa`, `kappa_type`, `note`). Free-text fields are marked not applicable, there is a "no shared subset" note, and undefined kappa is reported as NaN with a note. Verify with tests in `tests/test_labelling_agreement.py` against published worked examples (Cohen's kappa 2x2 example; Fleiss 1971 or Wikipedia's Fleiss example) and the edge cases

## 9. Documentation and integration

- [x] 9.1 Add a "Human labelling" section to `README.md`. Cover: installing `laurium[labelling]`; creating a project for both issue examples (including renaming `ai_label` to `human_label`); the overlap fraction; launching in personal mode; the hosted mode trusted-header requirements; a per-labeller S3 prefix permission example (admin area only for admins); collecting results and agreement. Add `labelling` to the optional-dependencies list. Verify the README code runs as written against a local temporary directory
- [x] 9.2 Make sure the new public API has numpy-style docstrings, and verify `uv run --group docs mkdocs build` succeeds with `laurium.labelling` in the generated API nav
- [x] 9.3 Run the full checks (`uv run pre-commit run --all-files` and `uv run coverage run -m pytest tests && uv run coverage report`) and verify they pass with coverage at or above the 75% threshold
- [x] 9.4 Run an end-to-end check on a local project with 3 labellers and `overlap_fraction=0.2`: label all items through the app as each labeller in turn, then verify that `consolidated()` has one row per item and `agreement()` reports kappa for every non-text field
