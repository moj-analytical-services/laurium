# Design

## Context

See proposal.md for the motivation and specs/ for the required behaviour.

Relevant current state:

- Laurium is a Python library (Python 3.13 or later, built with uv and hatchling). Schemas are plain `dict[str, type]` objects, mostly using `typing.Literal`. They become Pydantic models through `laurium.decoder_models.pydantic_models.make_dynamic_example_model`, and `prompts.format_type_for_prompt` already unpacks `Literal` arguments.
- `BatchExtractor.process_chunk` returns the input DataFrame plus one column per schema field. Human-label outputs should match that shape.
- Data usually comes from Athena/S3 through `pydbtools`, and `boto3` is already a core dependency. The repo already ships marimo notebooks (marimo 0.26.x locked, in the `notebooks` extra).
- There is no existing user, auth or persistence layer. Users mainly work on the MoJ Analytical Platform, where S3 access is controlled by per-user IAM roles and hosted apps can sit behind an authenticating proxy.

## Goals / Non-Goals

**Goals:**

- A small, testable Python API for analysts (create project, summary, progress, collect, consolidate, agreement), with most logic kept out of the UI.
- A marimo labelling app that is a thin layer over that API and can run in personal mode (`marimo run` locally) or hosted mode (behind a proxy).
- A storage layout that lets admins enforce isolation with ordinary prefix-level S3 permissions.
- No new core dependencies.

**Non-Goals:**

- Laurium managing IAM policies, proxy configuration or deployment infrastructure. These are documented, not automated.
- Changing assignments after creation (adding items or labellers, or reassigning work). Analysts create a new project instead.
- Ordinal or weighted agreement metrics, adjudication workflows and active learning or sampling strategies.
- Float, list, optional or nested schema field types.
- Real-time multi-user coordination beyond last-write-wins per item per labeller.

## Decisions

### 1. Package layout: `laurium.labelling`

```
src/laurium/labelling/
  __init__.py      # public API re-exports
  fields.py        # schema type -> FieldSpec (kind, options, description), (de)serialisation
  assignment.py    # pure assignment algorithm
  storage.py       # Storage protocol + LocalStorage + S3Storage (boto3)
  project.py       # create_project / open_project / LabellingProject (admin API)
  session.py       # LabellerSession: load own area, list items, save/get labels (UI-free)
  identity.py      # personal/hosted identity resolution
  results.py       # label tables, majority consolidation, progress
  agreement.py     # percent agreement, Cohen's & Fleiss' kappa (numpy)
  app.py           # marimo app (imports marimo; only module needing the extra)
  __main__.py      # `python -m laurium.labelling` launcher -> marimo run app.py
```

**Rationale:** keeping the logic outside `app.py` means it can be tested with plain pytest, without marimo. Only `app.py` and `__main__.py` import marimo. **Alternative considered:** putting everything in a marimo notebook, as the existing notebooks do. That was rejected because it cannot be unit tested or reused from analyst code.

### 2. Field model: serialisable `FieldSpec`

Each schema entry becomes a `FieldSpec(name, kind, options, description)`, where `kind` is one of `choice | boolean | integer | text`. For `choice`, `options` keeps the original Python values, and the JSON form stores each option with its type tag (`str`, `int` or `bool`) so `Literal[1, 2]` reopens as integers. `bool` maps to `boolean`, not to `choice[True, False]`, so the UI can show explicit Yes/No labels with no default.

Validation on save rebuilds the Pydantic model with `make_dynamic_example_model` from the restored types. `str` fields accept an empty string, which matches the Pydantic behaviour. "Unanswered" (`None`) is rejected for every other kind.

**Alternatives considered:** pickling the schema (unsafe and not language-neutral) and storing Pydantic JSON Schema (it loses the distinction between `int` and `bool` literals, and the round trip is awkward).

### 3. Storage layout and format

```
<project-uri>/
  admin/project.json        # config: fields, labellers, overlap, seed, id/text/context cols, version
  admin/items.jsonl         # full dataset subset used (id, text, context)
  admin/assignment.json     # {labeller: [item_id, ... in presentation order]}, shared ids
  labellers/<id>/manifest.json   # fields + labeller id + project version (no other labellers); <id> is lowercased
  labellers/<id>/items.jsonl     # only this labeller's items, in presentation order
  labellers/<id>/labels/<item-key>.json  # one object per labelled item: values + saved_at
```

- JSON and JSONL avoid any pyarrow or parquet dependency and are easy to inspect. Expected projects have hundreds to tens of thousands of items, which JSON handles comfortably.
- **One label object per item** makes saves atomic single-object PUTs on S3 (S3 has no append) with natural last-write-wins revision. Listing `labels/` gives progress. `<item-key>` is a filesystem- and S3-safe encoding of the item ID (URL-safe base64 of its string form), so arbitrary IDs cannot escape the prefix.
- Item IDs are stored as strings and mapped back to the original dtype through `project.json` when results are collected.
- A `Storage` protocol (`read_bytes`, `write_bytes`, `exists`, `list`) has `LocalStorage` (pathlib) and `S3Storage` (boto3) implementations, chosen by URI scheme. Credentials come from the standard boto3 chain, so they are always the caller's own.
- Creation writes all labeller areas first and `admin/project.json` last. That file is the "project exists" marker for the overwrite check, so a half-written project is never treated as complete. Overwriting deletes existing objects under the URI first.

**Alternative considered:** a single shared labels file, or SQLite. A shared file needs read-modify-write, which loses concurrent edits on S3 and breaks per-prefix isolation. SQLite on S3 is not viable, and a database server is out of scope (option B was rejected).

### 4. Assignment algorithm

With `n` items, labellers `L` (in the given order), overlap fraction `f` and seed `s`:

1. `rng = numpy.random.default_rng(s)`, then shuffle the item IDs, sorted by their string form first so the input row order does not matter.
2. `k = floor(f*n + 0.5)`. The first `k` shuffled IDs are shared.
3. The remaining IDs are dealt round-robin across `L`, which guarantees sizes differ by at most one.
4. Each labeller's list (shared plus their own) is shuffled again with the same `rng`, in labeller order, to give the presentation order.

This is a pure function, `assign(item_ids, labellers, overlap_fraction, seed) -> Assignment`, so it is easy to property-test (coverage, exclusivity, counts, determinism).

### 5. Identity and access model

- **Personal mode (default):** `python -m laurium.labelling <project-uri> --labeller <id>` (or the `LAURIUM_LABELLER` environment variable). Each person runs the app with their own AWS credentials, so S3/IAM is the hard boundary. Admins grant each labeller read/write access to `labellers/<id>/*` only. The app checks the labeller is listed in their own `manifest.json`. A failed read (AccessDenied or NoSuchKey) shows a generic access-denied or not-a-labeller message.
- **Hosted mode:** the launcher option `--identity-header <name>` (for example `X-Auth-Request-Email`) switches to hosted mode. Each session reads `mo.app_meta().request.headers[name]`, validates it with the labeller-ID rules, lowercases it and opens `labellers/<lowercased>/manifest.json`. If that file is missing, access is denied. The admin area is never read, which matches the spec. In hosted mode `--labeller` and any query parameters are refused. The proxy must strip any client-supplied copy of the header, and this is documented as a deployment requirement.
- **Labeller IDs:** allowed characters are `[A-Za-z0-9._@+-]`, so email addresses are valid. `.` and `..` are rejected. Area directory names are the lowercased ID, which gives case-insensitive matching and duplicate detection. The original casing is kept in `manifest.json` for display.
- The app never offers a labeller picker, so the identity shown in the UI is always the resolved one.
- **Leak prevention:** item text is shown with `mo.plain_text`, never `mo.md` or HTML. Exceptions are wrapped so messages carry only item IDs. Laurium does not cache anything to disk.

**Alternative considered:** deriving identity from the AWS STS caller ARN in personal mode. This is attractive on the Analytical Platform (`alpha_user_<name>`) but platform-specific. It could be added later as an identity resolver without changing the specs.

### 6. marimo app structure

A single packaged `app.py` (marimo `App`). Its cells:

1. Resolve identity and open `LabellerSession`.
2. Hold the navigation state (`mo.state`, current index) and compute progress.
3. Render the item (`mo.plain_text`, plus a context table).
4. Build a `mo.ui.form`/`mo.ui.dictionary` of controls from the FieldSpecs. Mapping:
   - `choice`: `mo.ui.radio` when there are 7 or fewer options, otherwise `mo.ui.dropdown`.
   - `boolean`: `mo.ui.radio(["Yes", "No"])`.
   - `integer`: `mo.ui.number(step=1)` plus an integer check.
   - `text`: `mo.ui.text_area`.
   - Every control starts at `value=None` for unanswered items, or at the saved values on revisit.
5. On submit, validate through `LabellerSession.save` and then advance. Buttons provide previous, next and next-unlabelled navigation.

`__main__.py` passes arguments through to `marimo run <packaged app.py> -- ...`, and the app reads them with `mo.cli_args()`. `marimo run` serves the app read-only, so labellers cannot edit code.

### 7. Results and agreement

`LabellingProject` (opened from the admin URI with admin credentials) exposes:

- `summary()`: assigned and shared counts per labeller.
- `progress()`: assigned and labelled counts per labeller.
- `labels()`: the long per-labeller table.
- `consolidated(include_unlabelled=False)`: one row per item, with the text, the schema-named columns and `n_labellers`. Uses majority voting with `None` on ties.
- `agreement()`: one row per field with `n_items`, `n_excluded`, `percent_agreement`, `kappa`, `kappa_type` (`cohen`/`fleiss`) and `note`.

Cohen's and Fleiss' kappa are implemented directly in numpy, about 30 lines, and tested against known textbook values. This avoids depending on scikit-learn, which is only in the `encoder` extra. When expected agreement is 1 the result is `NaN`, with the note "undefined (no variation)".

**Column naming:** consolidated columns use the schema field names exactly, so human labels can be joined against `BatchExtractor` output on the ID. Issue example 1's `human_label` column is a one-line `DataFrame.rename` and is documented in the README example. No renaming API is added.

### 8. Packaging

Add the extra `labelling = ["marimo>=0.26.0"]` and add it to `all`. `import laurium.labelling` works without marimo installed. Launching the app without marimo raises an actionable `ImportError` (`pip install 'laurium[labelling]'`). Update `uv.lock` with `uv lock`.

## Risks / Trade-offs

- [Isolation in personal mode depends on admins configuring S3 permissions correctly] → Document the exact per-labeller prefix policy in the README, and have `create_project` return or log the list of per-labeller prefixes to grant. The admin area should never be granted to labellers.
- [Hosted mode trusts a header] → Document that the proxy must authenticate and overwrite the header. The mode is opt-in, and a missing header denies access.
- [The hosted app's server role can read every area] → This is inherent to a shared server. Isolation is enforced in the app (Decision 5) and covered by tests that assert no storage calls are made outside the resolved area.
- [Many small S3 objects (one per label)] → Acceptable for expected volumes. Progress uses a single list call, and collection reads label objects in parallel in a thread pool.
- [The same labeller in two tabs] → Last write wins per item. This is acceptable and documented.
- [marimo API drift] → The app is a thin layer pinned to `>=0.26`, with a smoke test that runs the app against a temporary local project.
- [Free text can contain personal data that appears in admin outputs] → It stays in project storage and in-memory DataFrames only. Laurium does not log label values.

## Migration Plan

This is purely additive. Nothing to migrate. Rollback means removing the `laurium.labelling` subpackage and the `labelling` extra.

## Open Questions

- Which header name does the Analytical Platform's hosted-app proxy set for user email? This only affects documentation and examples. The header name is configurable.
