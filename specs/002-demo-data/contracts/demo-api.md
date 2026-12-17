# Contract: `laurium.labelling.demo` Python API

The module is importable with the core install, because it only needs pandas, numpy and the
standard library. Opening the app on a demo project still needs `laurium[labelling]`.

## `load_demo(n: int | None = None) -> DemoData`

Returns the fictional customer-feedback dataset with its schema and descriptions. See
[data-model.md](../data-model.md) *DemoData*.

- `n=None` returns all 200 records. `n` from 1 to 200 returns the first `n` records, the same
  rows on every call.
- Any other `n` (zero, negative, over 200, not an integer, or a bool) raises `LabellingError`,
  for example "n must be between 1 and 200".
- The result unpacks into project creation:

  ```python
  data, schema, descriptions = load_demo()
  LabellingProject.create(
      data,
      schema,
      location,
      labellers,
      descriptions=descriptions,
      id_column="feedback_id",
  )
  ```

- Hidden `sim_*` columns are never included.
- The function needs no network access and does no file I/O outside the installed package.

## `DemoData`

A `typing.NamedTuple` with the fields `data`, `schema` and `descriptions`.

## `create_demo_project(location, labellers=None, *, n=None, overlap=0.1, seed=42, prefill=True) -> LabellingProject`

Creates a labelling project from `load_demo(n)` and, by default, pre-fills labels for the
built-in fictional labellers.

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `location` | required | Local folder or `s3://` prefix. It must not already hold a project. |
| `labellers` | `None`, meaning `["alice", "bob", "carol"]` | Labeller ids. Validated like `LabellingProject.create`. |
| `n` | `None` (200) | Number of demo records, as in `load_demo`. |
| `overlap` | `0.1` | As in `LabellingProject.create`. |
| `seed` | `42` | Used for both assignment and simulation. |
| `prefill` | `True` | Pre-fill labels for any of `alice`, `bob` and `carol` that are in `labellers`. |

**Behaviour**

- The project is created with `id_column="feedback_id"` and the demo descriptions, and is
  returned already opened.
- Pre-fill follows [data-model.md](../data-model.md) *SimulatedLabeller*. All labels are written
  through `LabellingSession.save` and `LabellingSession.flag`.
- Two calls with the same arguments at two empty locations give identical:
  - `assignments()`;
  - label values, statuses and comments.

  Only `saved_at` differs.
- With the defaults, straight after creation (SC-004):
  - every built-in labeller has `(labelled + flagged) / assigned` between 0.2 and 0.8;
  - `consensus()` contains at least one `agreed` and one `disagreed` value;
  - `progress()` shows `flagged >= 1` for each labeller;
  - `agreement()` has a non-null `kappa` and a null `note` for every field.
- An existing project at `location` raises the same `LabellingError` as
  `LabellingProject.create` ("already contains a labelling project"). Nothing is written in that
  case.
- Errors from storage (for example access denied) propagate unchanged as `LabellingError`.

## Documentation contract (FR-012, SC-005)

- Each fenced `python` block in `README.md` under `## Human labelling`, and in
  `docs/labelling.md`, runs unchanged:
  - in order, block by block;
  - in a fresh temporary working directory;
  - with a fresh namespace per document;
  - with no network access or credentials.
- The coordinator walkthrough uses `load_demo()` and the local location `"labelling-demo"`, with
  a comment showing the S3 equivalent. The one-step pre-filled demo uses
  `"labelling-demo-prefilled"`, so the blocks don't collide when run in sequence.
- The README's labeller command example is `laurium-label labelling-demo --labeller alice`.
