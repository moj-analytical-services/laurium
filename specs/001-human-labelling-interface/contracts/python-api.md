# Contract: Coordinator Python API

Public API of the new `laurium.labelling` sub-package. Requires only core Laurium dependencies.
Entities referenced are defined in [data-model.md](../data-model.md). All public objects carry
NumPy-style docstrings and type hints (constitution, Engineering Standards).

```python
from laurium.labelling import LabellingProject, LabellingError
```

## `LabellingProject.create`

```python
LabellingProject.create(
    data: pd.DataFrame,
    schema: dict[str, Any],
    location: str,
    labellers: list[str],
    *,
    descriptions: dict[str, str] | None = None,
    text_column: str = "text",
    id_column: str | None = None,
    overlap: float = 0.0,
    seed: int = 0,
) -> LabellingProject
```

- Validates inputs; raises `LabellingError` with an actionable message for: empty data, missing
  text/id column, duplicate or null ids, empty or unsupported schema, reserved field names,
  invalid labeller ids, overlap outside [0, 1], or a non-empty `location` that already contains a
  project.
- Writes the project to `location` following [storage-layout.md](./storage-layout.md).
- Emits a `UserWarning` if some labellers receive only overlap records.
- `schema` and `descriptions` use exactly the same format as
  `laurium.decoder_models.prompts.create_prompt` / `pydantic_models.make_dynamic_example_model`.

## `LabellingProject.open`

```python
LabellingProject.open(location: str) -> LabellingProject
```

Loads an existing project (coordinator access required). Raises `LabellingError` if no project
exists or `format_version` is unsupported.

## Instance members

| Member | Returns | Behaviour |
|--------|---------|-----------|
| `.location`, `.labellers`, `.overlap`, `.seed`, `.schema` | as data model | Read-only. |
| `.assignments()` | `pd.DataFrame` | Columns: `record_id`, `labeller_id`, `is_overlap`, `position`. |
| `.progress()` | `pd.DataFrame` | See data model *Progress*. |
| `.collect()` | `pd.DataFrame` | Combined long results (FR-017). Warns if any label's `schema_hash` differs. |
| `.consensus()` | `pd.DataFrame` | One row per record (FR-018). |
| `.agreement()` | `pd.DataFrame` | AgreementReport (FR-019); never raises for "cannot compute", returns rows with `note`. |
| `.access_paths()` | `dict[str, str]` | Labeller id → storage path to grant in AP Control Panel. |

## Labeller-side API (used by the app; public for testing and scripting)

```python
from laurium.labelling import LabellingSession

session = LabellingSession.open(location: str, labeller_id: str)
```

| Member | Behaviour |
|--------|-----------|
| `.fields` | List of `FieldSpec` (name, kind, allowed values, description). |
| `.total`, `.completed` | Counts of assigned and labelled-or-flagged records. |
| `.current` | Current record (`record_id`, `text`, existing label or `None`). |
| `.go_next()`, `.go_previous()`, `.go_to(index)`, `.go_next_unlabelled()` | Navigation; on open, positioned at first unlabelled record (US1 scenario 3). |
| `.save(values: dict)` | Validates every field (FR-005); raises `LabellingError` listing invalid/missing fields; persists immediately (FR-008). |
| `.flag(comment: str \| None)` | Saves a `flagged` label (FR-010). |

`LabellingSession` only reads/writes inside `labellers/<labeller_id>/`; it never touches
coordinator-only paths or other labellers' prefixes.

## Errors

`LabellingError(ValueError)` for all validation and project-state problems. Storage permission
failures are re-raised as `LabellingError` with a message telling the user to request access from
the coordinator (spec edge case), without echoing record text.
