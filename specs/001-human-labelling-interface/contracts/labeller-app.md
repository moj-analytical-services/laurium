# Contract: Labeller App and Launch Command

Requires the optional extra `laurium[labelling]` (marimo). See research R1, R2, R6.

## Launch command

```text
laurium-label PROJECT_LOCATION [--labeller ID] [--port 8081] [--host 127.0.0.1]
```

| Argument | Default | Meaning |
|----------|---------|---------|
| `PROJECT_LOCATION` | required | Project root (`s3://…` or local path). |
| `--labeller` | from AWS identity (`alpha_user_<name>` → `<name>`) | Override for local use. |
| `--port` | `8081` | AP JupyterLab tunnel port. |
| `--host` | `127.0.0.1` | Bind address. |

Behaviour:

- Starts the marimo app in run (read-only, code hidden) mode and prints the URL to open, including
  the AP tunnel URL when running on AP.
- Exit code 0 on clean shutdown; 2 for usage errors; 1 with a plain-English message if the
  project cannot be opened (not found, no permission, labeller not in project) — no stack trace
  by default.
- If marimo is not installed, exits 1 with: install `laurium[labelling]`.

## Screen contract

Single page, top to bottom:

1. **Header**: project name/id, labeller id, progress "`completed` of `total`" and a progress bar.
2. **Record panel**: record position (e.g. "Record 12 of 340"), full text in a scrollable panel,
   never truncated; empty text shown as "(no text)".
3. **Field inputs**, in schema order, each showing field name and description:
   - `choice` → radio buttons (≤ 6 values) or dropdown (> 6), no default selection;
   - `text` → text box; `integer`/`number` → numeric input; `boolean` → yes/no radio.
   - Existing label values pre-fill inputs when revisiting a record. No model predictions are ever
     shown (FR-006).
4. **Actions**: `Save & next` (disabled until every field has a value), `Flag as unsure /
   unlabellable` with optional comment box, `Previous`, `Next`, `Next unlabelled`, and a "go to
   record #" input.
5. **Messages**: validation errors name the offending fields; storage errors show a plain message
   (e.g. "You don't have access to this project — ask your coordinator") and never show other
   records.

Completion: when all records are labelled or flagged, show "All records done — thank you" while
still allowing navigation and edits.
