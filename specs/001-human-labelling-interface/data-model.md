# Data Model: Human Labelling Interface

**Feature**: [spec.md](./spec.md) | **Research**: [research.md](./research.md)

Entities map to the spec's Key Entities. Physical locations are defined in
[contracts/storage-layout.md](./contracts/storage-layout.md).

## FieldSpec

One labellable field, derived from a Laurium schema entry plus its description (R7).

| Attribute | Type | Rules |
|-----------|------|-------|
| `name` | str | Non-empty; unique within schema; MUST NOT collide with reserved output columns (`record_id`, `text`, `labeller_id`, `status`, `comment`, `saved_at`, `schema_hash`). |
| `kind` | `"choice" \| "text" \| "integer" \| "number" \| "boolean"` | Derived from the Python type; unsupported types are rejected (FR-003). |
| `allowed_values` | list[str \| int \| float \| bool] \| null | Required and non-empty for `choice`; null otherwise. Values keep their JSON types. |
| `description` | str | Defaults to `""` when absent from `descriptions`. |

## LabellingSchema

Ordered list of `FieldSpec` plus `schema_hash` (SHA-256 of canonical JSON). Field order follows
the schema dict order and is the order shown to labellers. Must contain at least one field.

## Record

| Attribute | Type | Rules |
|-----------|------|-------|
| `record_id` | str | Unique within project. Taken from the coordinator's id column (cast to str), or generated as zero-padded row position (`"000001"`) when none is given (FR-002). |
| `text` | str \| null | From the designated text column; null/empty allowed and displayed as empty (edge case). |
| passthrough columns | any | Other source columns; kept only in coordinator-only data, never sent to labellers. |

Validation: text column must exist; ids must be unique and non-null; dataset must be non-empty.

## Labeller

| Attribute | Type | Rules |
|-----------|------|-------|
| `labeller_id` | str | Unique; matches the labeller's AP username; safe as a storage path segment (`[A-Za-z0-9._-]+`). At least one labeller per project. |

## LabellingProject

| Attribute | Type | Rules |
|-----------|------|-------|
| `project_id` | str | Generated UUID. |
| `location` | str | Root URI: `s3://bucket/prefix` or local path. |
| `schema` | LabellingSchema | Immutable after creation. |
| `text_column`, `id_column` | str, str \| null | As supplied by coordinator. |
| `labellers` | list[Labeller] | Fixed at creation for this version. |
| `overlap` | float | 0 ≤ overlap ≤ 1, else rejected (FR-003). |
| `seed` | int | Default 0; recorded for reproducibility (FR-014). |
| `created_at` | ISO-8601 UTC timestamp | |
| `format_version` | int | Storage layout version, starts at 1. |

Relationships: one project → many records, many labellers, many assignments, many labels.

## Assignment

Link between a record and a labeller.

| Attribute | Type | Rules |
|-----------|------|-------|
| `record_id` | str | Must exist in the project. |
| `labeller_id` | str | Must be a project labeller. |
| `is_overlap` | bool | True for records in the overlap set. |
| `position` | int | Display order for that labeller (seeded shuffle). |

Invariants (FR-013, SC-004), with N records, L labellers, k = floor(overlap × N + 0.5):

- Exactly k records have `is_overlap = True` and each has exactly L assignments.
- Each of the other N − k records has exactly one assignment.
- Per-labeller assignment counts differ by at most 1.
- Same inputs + seed ⇒ identical assignments.
- If L > N − k, some labellers receive only overlap records; this is reported as a warning at
  creation.

## Label

A labeller's latest response for one assigned record.

| Attribute | Type | Rules |
|-----------|------|-------|
| `record_id` | str | Must be assigned to `labeller_id`. |
| `labeller_id` | str | |
| `status` | `"labelled" \| "flagged"` | |
| `values` | dict[str, value] | When `labelled`: one valid value per field, validated by the Pydantic model built from the schema (R7). When `flagged`: empty. |
| `comment` | str \| null | Optional; allowed for both statuses. |
| `saved_at` | ISO-8601 UTC timestamp | Set on each save. |
| `schema_hash` | str | Must equal the project's `schema_hash`; mismatches are reported when collecting. |

### Label state transitions (per record, per labeller)

```text
unlabelled ──save(values)──▶ labelled ──save(values)──▶ labelled (overwritten, latest wins)
     │                          │  ▲
     └──flag(comment)──▶ flagged ─┘  └──save(values)── flagged
```

There is no delete; an assignment with no Label object is "unlabelled".

## Derived outputs

### Progress (FR-016)

One row per labeller: `labeller_id`, `assigned`, `labelled`, `flagged`, `remaining`.

### Combined results (FR-017), long format

One row per assignment: `record_id`, `text`, `labeller_id`, `is_overlap`, `status`
(`unlabelled | labelled | flagged`), one column per schema field (null unless labelled),
`comment`, `saved_at`, then any passthrough columns (input column names must not clash with these
output names or with field names). Choice/integer/boolean columns use pandas nullable dtypes so original types
survive nulls.

### Consensus results (FR-018), one row per record

`record_id`, `text`, one column per field, plus per-field `<field>__agreement` column with
values:

- `single` — exactly one non-flagged label (a non-overlap record, or an overlap record whose
  other labellers have flagged it or not labelled it yet);
- `agreed` — two or more non-flagged labels, all equal;
- `disagreed` — two or more non-flagged labels that differ (field value is null);
- `missing` — no non-flagged label yet.

### AgreementReport (FR-019)

One row per field: `field`, `n_records_pairwise`, `percent_agreement`, `statistic`
(`cohen_kappa | fleiss_kappa`), `n_records_kappa`, `kappa`, `note` (e.g. "fewer than two
labellers", "no overlap records labelled"). Flagged responses count as missing.
