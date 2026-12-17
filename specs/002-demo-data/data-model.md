# Data Model: Demo Data for Human Labelling

This feature adds no new storage format. A demo project is an ordinary labelling project; see
[../001-human-labelling-interface/data-model.md](../001-human-labelling-interface/data-model.md).
The entities below describe the shipped demo dataset and how a demo project is pre-filled.

## DemoRecord (one row of `demo_feedback.csv`)

| Field | Type | Rules |
|-------|------|-------|
| `feedback_id` | str | `FB-0001` … `FB-0200`; unique; returned to callers |
| `text` | str | Fictional customer feedback in UK English; 1 to about 300 words; may contain line breaks, `<`, `>`, `&` and non-ASCII characters; may be a single word; never empty; returned to callers |
| `channel` | str | One of `web form`, `email`, `phone`, `app review`; returned to callers |
| `received_on` | str | ISO date between 2026-01-01 and 2026-06-30; returned to callers |
| `sim_sentiment` | str | An allowed `sentiment` value; base answer for simulation only; never returned |
| `sim_urgency` | int | 1–5; never returned |
| `sim_department` | str | An allowed `department` value; never returned |
| `sim_action_required` | str | `yes` or `no`; never returned |

**Dataset rules**

- Exactly 200 rows, and the file is under 1 MB (FR-013).
- Every allowed value of every field appears as the `sim_*` base answer for at least five rows
  (FR-004).
- The dataset must contain at least:
  - one record over 150 words with two or more paragraphs;
  - one record of a single word;
  - one record containing `<`, `>` or `&`;
  - one record with a non-ASCII character such as `é` or `£`.
- No personal names, email addresses, phone numbers, postcodes, URLs to real sites, or account
  or case references (FR-005).
- The row order is fixed. The first 20 rows include every `sentiment` value and at least three
  `department` values (research R4).

## DemoData (returned by `load_demo`)

| Attribute | Type | Content |
|-----------|------|---------|
| `data` | `pandas.DataFrame` | `feedback_id`, `text`, `channel`, `received_on` for the first `n` rows (all 200 by default), all as string dtype |
| `schema` | `dict[str, Any]` | `sentiment: Literal["positive","negative","neutral"]`, `urgency: Literal[1,2,3,4,5]`, `department: Literal["IT","Support","Product","Sales","Other"]`, `action_required: Literal["yes","no"]`. These match the README exactly. |
| `descriptions` | `dict[str, str]` | The README's plain-English descriptions for the four fields |

Every call returns new objects (research R3).

## SimulatedLabeller (internal, built-in)

| `labeller_id` | `completion_target` (share of own assignments) | `flags` |
|---------------|-----------------------------------------------|-------|
| `alice` | 70% | 2 |
| `bob` | 50% | 2 |
| `carol` | 35% | 2 |

**Pre-fill rules** (research R5)

1. Each built-in labeller labels every overlap record assigned to them.
2. They then label non-overlap records in assignment-position order until they reach the target,
   rounded half up. The total is never more than their number of assignments.
3. Each answer is the record's `sim_*` value. For each field, with probability 0.15, it is
   replaced by a different plausible value: urgency moves ±1 within 1–5; other fields take a
   different allowed value. Draws come from `numpy.random.default_rng(seed)` in a fixed order:
   labeller order, then position, then field order. The first overlap record in dataset order
   is never changed.
4. Each labeller then flags two of their labelled non-overlap records, in place of the label,
   using a comment from a fixed list. Flagged records are chosen with the same random generator,
   after all value draws. If they have fewer than two, they flag as many as they
   have.
5. After pre-filling, at least one overlap record is `agreed` and at least one is `disagreed`.
   If not, the fallback in research R5 is applied.

Labellers that are not built in are never pre-filled.

## DemoProject

A `LabellingProject` created from `load_demo(n)` at the caller's location with:

- labellers `["alice", "bob", "carol"]`;
- `overlap=0.1`;
- `seed=42`;
- `id_column="feedback_id"`;
- the demo schema and descriptions.

It has the pre-filled labels above unless `prefill=False`.

State: it is created once at an empty location. It is never overwritten: if the location already
holds a project, creation fails (FR-011).
