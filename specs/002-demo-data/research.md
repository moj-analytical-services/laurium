# Research: Demo Data for Human Labelling

The spec had no open questions after clarification (Q1 = B). The decisions below settle the
technical choices that the spec leaves open.

## R1. Where the demo data lives and how it ships

- **Decision**: A UTF-8 CSV file inside the package at
  `src/laurium/labelling/data/demo_feedback.csv`, read with `importlib.resources`.
- **Rationale**:
  - FR-007 requires the data offline after `pip install`, with no clone. A probe build confirmed
    that hatchling's default wheel includes non-Python files under `src/laurium/`, so no
    packaging config is needed.
  - CSV renders as a table on GitHub, which makes the 100% privacy review (SC-002) practical.
  - pandas reads quoted multi-line fields and non-ASCII text from CSV reliably.
- **Alternatives considered**:
  - A repo-only `examples/` folder fails FR-007, because labellers install from PyPI.
  - Parquet is binary and can't be reviewed in a PR.
  - JSON Lines is fine technically but harder to review.
  - Downloading from a URL fails the offline requirement.

## R2. How the text is produced

- **Decision**: 200 records written by hand (with a one-off drafting aid allowed) and committed
  as fixed text. Nothing is generated at run time and no LLM is used. All records concern a
  fictional organisation's online service, in UK English. They contain no personal names,
  email addresses, phone numbers, postcodes, or account or case references.
- **Rationale**:
  - Fixed text is identical on every machine and version (SC-003, FR-008).
  - It can be reviewed line by line (FR-005, SC-002).
  - Leaving out names entirely is simpler and safer than "obviously fake" ones.
- **Alternatives considered**:
  - Generating with Faker or templates at run time depends on library versions and could
    produce realistic-looking personal data.
  - LLM generation is not reproducible and needs a model.

## R3. Public API shape

- **Decision**: a new module, `laurium.labelling.demo`, with two functions:
  - `load_demo(n=None)` returns a small named tuple, `DemoData(data, schema, descriptions)`.
    Each call returns fresh copies.
  - `create_demo_project(location, ...)` builds a `LabellingProject` and pre-fills labels.

  Full detail is in [contracts/demo-api.md](./contracts/demo-api.md).
- **Rationale**:
  - The tuple unpacks straight into `LabellingProject.create(data, schema, ...)`, which meets
    the "no edits" acceptance scenario.
  - Fresh copies stop one caller's changes leaking into another's.
  - A single module keeps the demo out of the core API surface.
- **Alternatives considered**:
  - Module-level constants could be mutated.
  - Separate `load_demo_data()` and `demo_schema()` functions mean more calls for no benefit.
  - A CLI command for the demo is not needed, because the coordinator already works in Python.

## R4. Subsets

- **Decision**: `load_demo(n)` returns the first `n` rows of the file, and 1 ≤ n ≤ 200. The
  file's row order is shuffled once when it is written, so any prefix is varied. The first 20
  rows cover every sentiment and at least three departments.
- **Rationale**: Taking a prefix of a fixed file is trivially repeatable (FR-008) and needs no
  random number generator.
- **Alternatives considered**: A seeded random sample is also repeatable, but adds a parameter
  and is harder to explain.

## R5. How pre-filled labels are simulated

- **Decision**: Each record carries hidden "base answers" in `sim_*` columns. The public loader
  drops these columns, so they are never presented as reference answers (spec, Clarifications).
  `create_demo_project` writes labels through the normal `LabellingSession.save` and `flag`, so
  every simulated label passes the same validation as a real one.
- With the defaults (200 records, `alice`/`bob`/`carol`, overlap 0.1, seed 42) the result is:
  - **Overlap records (20)**: every built-in labeller labels all of them, which guarantees kappa
    for every field (SC-004).
  - **Completion targets**: alice 70%, bob 50% and carol 35% of their assignments. Overlap
    records count towards these targets, and the rest are filled in assignment-position order,
    so every labeller is between 20% and 80% complete and still has unfinished records.
  - **Disagreement**: for each labeller, each field and each label, there is a 15% chance (from
    the seeded random generator) of replacing the base answer with a different plausible value.
    For urgency this is ±1, clipped to 1–5. For other fields it is a different allowed value.
    The first overlap record (in dataset order) is never changed, so it always agrees. If no
    other overlap record ends up disagreed, the last built-in labeller's urgency on the last
    overlap record is changed. This guarantees at least one `agreed` and one `disagreed`
    record.
  - **Flags**: each labeller flags two of their labelled non-overlap records, using a comment
    from a fixed list (for example "Not sure which department this belongs to"). Keeping flags
    off overlap records keeps the kappa sample complete.
- **Custom settings**: only labellers named `alice`, `bob` or `carol` get pre-filled labels.
  Other names start empty, and `prefill=False` turns pre-filling off. With small `n` or
  `overlap=0`, the same rules apply proportionally. SC-004 is only promised for the defaults.
- **Timestamps**: `saved_at` records the real time of the demo run. SC-003 covers records and
  assignments, not timestamps.
- **Rationale**: Writing through the public session API avoids a second label-writing path and
  shows the storage format exactly as real use produces it.
- **Alternatives considered**:
  - Committing pre-built label JSON files would tie them to one project location and storage
    format version.
  - Deriving labels purely at random would give implausible answers.

## R6. Making the documentation runnable (FR-012, SC-005)

- **Decision**: Every Python example in the README's "Human labelling" section and in
  `docs/labelling.md` will:
  - use `load_demo()` for its data;
  - use a local folder, `"labelling-demo"`, as the location;
  - carry a comment showing the S3 form for the Analytical Platform.

  A test pulls out the fenced `python` blocks from those two places and runs them in order, in
  a temporary working directory, with a fresh namespace per document. The labeller command
  example becomes `laurium-label labelling-demo --labeller alice`.
- **Rationale**: This keeps the docs honest automatically and needs no network access or
  credentials (Principle IV).
- **Alternatives considered**:
  - Running examples by hand doesn't scale and drifts.
  - mkdocs or Sybil doctest plugins would add a new dev dependency for one test.

## R7. Version

- **Decision**: Keep `0.7.0`. This branch already bumps 0.6.0 → 0.7.0 for the unreleased
  labelling feature, and the demo data ships in the same MINOR release.
- **Rationale**: Semantic Versioning counts released versions, and 0.7.0 has not been published.
  If this feature merges after 0.7.0 is released, bump to 0.8.0.
