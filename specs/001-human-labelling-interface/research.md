# Research: Human Labelling Interface

**Feature**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md) | **Date**: 2026-12-17

All Technical Context unknowns are resolved below. Each entry records the decision, rationale and
alternatives considered.

## R1. Labeller user interface technology

- **Decision**: Build the labeller interface as a marimo app run in "app" mode (`marimo run`),
  shipped inside the Laurium package and exposed through a `laurium-label` console command.
- **Rationale**:
  - marimo is already used by the project (`notebooks` extra, `notebooks/marimo/*.py`), so it
    adds no new framework for maintainers to learn.
  - App mode hides all code; labellers only see widgets (radio buttons, dropdowns, text boxes,
    buttons), satisfying the "no code" part of FR-011.
  - A marimo app is a plain Python file, so it is testable and reviewable like any other module,
    and its UI logic can be kept thin over a pure-Python session object.
  - marimo apps can later be served as an ASGI app, which keeps the planned hosted phase (B)
    open without a rewrite.
- **Alternatives considered**:
  - *Streamlit / Dash*: well supported on the Analytical Platform, but adds a new heavy dependency
    and a second UI paradigm to the project.
  - *ipywidgets inside a Jupyter notebook*: labellers would see notebook cells and code; fails
    FR-011.
  - *Separate web front end (JS) + API*: far larger scope, needs hosting and auth; this is the
    shape of phase B, explicitly deferred.

## R2. Where the app runs and how labellers reach it (deployment model "A")

- **Decision**: Each labeller runs their own app instance in their Analytical Platform (AP)
  JupyterLab, listening on port 8081, and opens it via their personal AP tunnel URL
  (`https://<username>-jupyter-lab-tunnel.tools.analytical-platform.service.justice.gov.uk`).
  Launch is a single documented step: `laurium-label <project-location>`.
- **Rationale**: AP guidance states locally running apps must use port 8081 and that the tunnel
  "cannot be accessed by anyone other than yourself as it uses the same authentication method as
  your tooling". This gives authenticated, per-user access with no new sign-in system (FR-021).
- **Consequence / known tension**: Because tunnels are owner-only, a coordinator cannot host one
  shared instance for everyone. Each labeller must start the app once per session. This is one
  copy-paste command (or one "run" click on a provided launcher notebook) and involves no code
  editing, but it is a command-line step. FR-011 is interpreted as covering the act of labelling;
  the launch step is documented in a one-page labeller guide (SC-001). The hosted phase (B)
  removes this step.
- **Alternatives considered**:
  - *Coordinator hosts one instance*: blocked by owner-only tunnels.
  - *AP Control Panel web app deployment now*: that is option B (hosted, own sign-in), deferred
    by the user.
  - *marimo JupyterLab extension (launcher tile)*: would remove the command, but depends on AP
    installing the extension into its JupyterLab image, which the project does not control.
    Recorded as a follow-up to raise with the AP team.

## R3. Shared project storage and per-labeller access control

- **Decision**: A labelling project is a directory tree under one root location, either an S3
  prefix (`s3://bucket/path/project`) or a local directory (development and tests). Each labeller
  has a dedicated sub-prefix containing only their task configuration, assigned records and
  labels. Coordinator-only material sits outside labeller prefixes. See
  [contracts/storage-layout.md](./contracts/storage-layout.md).
- **Rationale**:
  - AP Control Panel lets bucket admins grant a user access restricted to specific paths in a
    bucket. Granting each labeller only `<project>/labellers/<labeller_id>/` makes FR-020 ("only
    see records assigned to them") enforced by the platform's IAM, not just by the app.
  - A single shared root is the single source of truth (FR-022): the coordinator reads every
    labeller's labels directly; no manual merge.
  - Local-directory support allows fast, network-free tests (constitution IV) and offline demos.
- **Alternatives considered**:
  - *Database (Postgres/Athena tables)*: needs provisioning and row-level security; overkill for
    ≤10k records and harder to restrict per labeller on AP.
  - *Single shared labels file*: every save would rewrite a shared object, causing lost updates
    and exposing other labellers' work.

## R4. Concurrent saves without lost updates (FR-023)

- **Decision**: Store each label as its own small JSON object at
  `labellers/<labeller_id>/labels/<encoded_record_id>.json`, written with a single whole-object
  PUT. Re-labelling overwrites that object (latest wins).
- **Rationale**: Different labellers never write the same key, so concurrent saves cannot
  conflict by construction. S3 PUTs are atomic per object and strongly read-after-write
  consistent. Same-labeller, two-tab edits resolve to "latest save wins" for that record only,
  exactly as the spec's edge case requires. Saving one record per PUT also bounds data loss to
  the record being edited (FR-008, SC-006).
- **Performance check**: Progress uses LIST (1,000 keys per call). Collecting results for the
  maximum scale (10k records, 20 labellers, 10% overlap ≈ 30k label objects) uses parallel GETs
  (thread pool); at ~20–50 ms per GET with 16 workers this is roughly 40–90 s, within SC-005's
  5-minute budget.
- **Alternatives considered**: append-only per-labeller log files (S3 has no append; would need
  read-modify-write); S3 conditional writes / optimistic locking (unnecessary because keys never
  collide across labellers).

## R5. Storage access library

- **Decision**: Implement a minimal internal `ProjectStore` interface (read/write bytes, list,
  exists) with two backends: local filesystem (`pathlib`) and S3 (`boto3`). Tabular files are
  Parquet via `pandas`/`pyarrow`.
- **Rationale**: `boto3`, `pandas` and `pyarrow` are already core dependencies (pyarrow arrives
  via `pydbtools`/`awswrangler`), so no new runtime dependency is added (constitution V). A tiny
  interface is easy to fake in tests with `pytest-mock`. Parquet preserves column types, so
  integers stay integers on export (US1 scenario 4).
- **Alternatives considered**: `s3fs`/`fsspec` URLs (s3fs is not installed; would be a new
  dependency); `awswrangler` (heavier API surface than needed for simple object I/O).

## R6. Labeller identity

- **Decision**: In the app, resolve the labeller identifier from the AWS caller identity on AP
  (role name `alpha_user_<username>` → `<username>`), with an explicit `--labeller` override for
  local use. Labeller identifiers in a project are AP usernames.
- **Rationale**: Uses the identity the platform already authenticated; avoids a new sign-in. The
  identifier only chooses which prefix to open; actual protection comes from storage path
  permissions (R3), so a wrong or spoofed identifier yields "access denied", never other
  labellers' data.
- **Alternatives considered**: free-text name entry in the app (easy to mistype, no assurance);
  environment variables (not documented as stable on AP).
- **Residual risk**: the exact AP role-naming convention must be confirmed during
  implementation; the override flag provides a fallback.

## R7. Representing the Laurium schema for labelling

- **Decision**: Convert the Laurium schema (`dict[str, type]`, e.g. `Literal[...]`, `str`, `int`,
  `float`, `bool`) plus `descriptions` into a JSON-serialisable list of `FieldSpec` records
  (`name`, `kind`, `allowed_values`, `description`). Validate submitted labels with the existing
  `laurium.decoder_models.pydantic_models.make_dynamic_example_model` built from the same schema.
- **Rationale**: One schema drives the LLM prompt, the LLM parser and now human labelling
  (constitution II), so human labels are directly comparable with LLM output. JSON keeps
  `allowed_values` typed (`1` vs `"1"`). Reusing the existing Pydantic helper avoids duplicate
  validation logic.
- **Supported kinds**: `choice` (Literal of str/int/float/bool), `text` (str), `integer` (int),
  `number` (float), `boolean` (bool). Lists, nested models and Optionals are rejected with a
  clear error (multi-select is out of scope).
- **Schema change detection**: store a SHA-256 hash of the canonical FieldSpec JSON in the
  project and in each label; mismatches are reported instead of silently reinterpreted.

## R8. Assignment algorithm

- **Decision**: With a `numpy.random.default_rng(seed)` permutation of record ids: the first
  `round(p × N)` records form the overlap set (assigned to all labellers); the remainder are dealt
  round-robin across labellers in a seeded shuffled labeller order.
- **Rationale**: Deterministic for a given seed (FR-014), exactly `round(p × N)` overlap
  (SC-004), and round-robin dealing guarantees per-labeller totals differ by at most one
  (FR-013). Python's `round` uses banker's rounding; the plan uses `math.floor(p × N + 0.5)` to
  match the spec's "nearest whole record" expectation.
- **Alternatives considered**: independent random assignment per record (unbalanced workloads);
  stratified sampling of overlap (needs labels that do not yet exist).

## R9. Inter-rater agreement statistics

- **Decision**: Implement in `numpy` (no new dependency):
  - Percentage agreement per field: mean pairwise agreement across records with ≥2 non-flagged
    labels.
  - Two labellers: Cohen's kappa on records labelled by both.
  - Three or more labellers: Fleiss' kappa on records labelled by every labeller.
  - Report record counts used for each statistic, and return a clear "cannot compute" result when
    overlap is 0, fewer than two labellers, or no qualifying records (US3 scenario 3).
- **Rationale**: Matches the spec's stated defaults; both formulas are short and well known, and
  `scikit-learn` (which has Cohen's kappa) is only in the optional `encoder` extra.
- **Notes**: Flagged ("unsure/unlabellable") responses count as missing. Ordinal-weighted kappa
  and Krippendorff's alpha are possible future additions.

## R10. Packaging and optional dependencies

- **Decision**: Coordinator API (create, progress, collect, consensus, agreement) lives in a new
  `laurium.labelling` sub-package using only core dependencies. The marimo app and console command
  require a new optional extra `labelling = ["marimo>=0.14.11"]`, also added to `all`. marimo is
  imported lazily inside the app/launcher only.
- **Rationale**: Constitution V (lean core). Coordinators can prepare and analyse projects
  without installing UI dependencies.

## R11. Testing approach

- **Decision**: pytest unit tests using the local-directory store and `tmp_path`; S3 backend tested
  against a mocked `boto3` client (`pytest-mock`); labeller workflow tested through a pure-Python
  `LabellingSession` class that the marimo app wraps; one smoke test that imports the marimo app
  module, skipped if marimo is not installed. All test data is synthetic.
- **Rationale**: Constitution IV (no network, no credentials, deterministic) and III (no real
  data).
