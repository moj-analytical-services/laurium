# Contract: Project Storage Layout (format_version 1)

A project lives under one root `<root>` (`s3://bucket/prefix/project-name` or a local directory).
This layout is a contract: the coordinator API, the labeller app and AP access grants all depend
on it.

```text
<root>/
├── project.json                      # coordinator only
├── records.parquet                   # coordinator only: record_id, text, passthrough columns
├── assignments.parquet               # coordinator only: full assignment table
└── labellers/
    └── <labeller_id>/                # the ONLY path granted to that labeller
        ├── task.json                 # schema + labeller's own config (no other labeller names)
        ├── records.parquet           # only this labeller's records: record_id, text, position, is_overlap
        └── labels/
            └── <encoded_record_id>.json
```

## `project.json`

```json
{
  "format_version": 1,
  "project_id": "uuid",
  "created_at": "2026-12-17T15:00:00Z",
  "text_column": "text",
  "id_column": null,
  "labellers": ["alice", "bob"],
  "overlap": 0.1,
  "seed": 0,
  "schema": [{"name": "sentiment", "kind": "choice",
              "allowed_values": ["positive", "negative", "neutral"],
              "description": "Customer's emotional tone"}],
  "schema_hash": "sha256-hex"
}
```

## `labellers/<labeller_id>/task.json`

```json
{
  "format_version": 1,
  "project_id": "uuid",
  "labeller_id": "alice",
  "schema": [ ...same as project.json... ],
  "schema_hash": "sha256-hex"
}
```

## `labels/<encoded_record_id>.json`

`<encoded_record_id>` is `urllib.parse.quote(record_id, safe="")` so any id is a single safe path
segment.

```json
{
  "record_id": "000123",
  "labeller_id": "alice",
  "status": "labelled",
  "values": {"sentiment": "negative", "urgency": 5},
  "comment": null,
  "saved_at": "2026-12-17T15:05:00Z",
  "schema_hash": "sha256-hex"
}
```

## Rules

- Each label file is written with one whole-object write; there is no partial update or append.
- Only the owning labeller writes under `labellers/<labeller_id>/labels/`; the coordinator only
  reads there. Concurrent saves by different labellers never target the same key (FR-023).
- Labeller-visible files never contain other labellers' ids, records or labels (FR-020).
- Record text and labels are written only under `<root>` (FR-024). Nothing is logged with text.
- `format_version` changes require a migration note and a MINOR or MAJOR package version bump.

## AP access grants

For each labeller, the bucket admin grants read/write access with *Paths* restricted to
`<prefix>/labellers/<labeller_id>` (value returned by `LabellingProject.access_paths()`).
The coordinator needs read/write on the whole `<root>`.
