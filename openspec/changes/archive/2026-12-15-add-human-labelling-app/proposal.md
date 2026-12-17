# Proposal

## Why

Laurium's LLM and encoder pipelines need human-labelled data, both as ground truth for evaluating extraction quality and as training data for fine-tuning. Today, teams have no consistent way to put raw text in front of non-technical reviewers and capture labels in the same shape as Laurium's `schema`/`descriptions`. They also have no way to split the work across several labellers safely or to measure how far those labellers agree.

## What Changes

- Add a labelling project concept. An analyst supplies a DataFrame (an ID column, a text column and optional read-only context columns), a Laurium `schema` and `descriptions`, a list of labellers, an overlap fraction and a random seed. Laurium validates these inputs and writes a project to local storage or S3.
- Add reproducible work assignment. A configurable fraction of items (for example `0.1` = 10%) is assigned to **every** labeller for inter-rater reliability. All remaining items are split as evenly as possible, with each going to exactly one labeller.
- Add a no-code labelling interface, delivered as a marimo app. It shows each assigned item's text with one input control per schema field, generated from the field type: `Literal` choices, `bool`, `int` and free-text `str`. Field descriptions appear as guidance. Labellers can save, navigate, revisit and resume their work.
- Add labeller isolation. Each labeller's items and labels live under their own storage prefix, so access can be enforced by storage permissions (for example S3/IAM). The app only ever loads the current labeller's assignment. In hosted mode, it takes the labeller's identity from an authenticating proxy, not from user input.
- Add label collection and export: one row per labeller per item, and one row per item with the text and one column per schema field (matching the `BatchExtractor` output shape, so LLM and human labels can be compared directly). Overlapping items are resolved by majority vote.
- Add inter-rater agreement reporting on the shared subset: percentage agreement plus Cohen's kappa (2 labellers) or Fleiss' kappa (3 or more), for each categorical field.
- Add a new optional dependency extra `labelling` (marimo), included in `all`. The core project, collection and agreement APIs use only existing core dependencies.
- No breaking changes to existing APIs.

## Capabilities

### New Capabilities

- `labelling-projects`: Creating and validating a labelling project from a dataset, a Laurium schema/descriptions, labellers and an overlap fraction, and persisting it to local or S3 storage.
- `labelling-assignment`: Reproducibly assigning items to labellers, with an overlap subset that every labeller labels and a non-overlapping remainder.
- `labelling-interface`: The no-code interface that presents a labeller's assigned items and records schema-valid labels using type-appropriate controls.
- `labelling-access-control`: Resolving a labeller's identity and making sure each labeller can only see their own assigned data and labels.
- `labelling-results`: Collecting labels into analysis-ready tables, resolving overlapping labels and reporting inter-rater agreement.

### Modified Capabilities

None.

## Impact

- **New code**: a `laurium.labelling` subpackage (project and storage, assignment, schema-to-field mapping, results and agreement) plus a packaged marimo app with a command-line launcher.
- **Reused code**: `laurium.decoder_models.pydantic_models.make_dynamic_example_model` is used to validate submitted labels against the schema. There are no changes to its behaviour.
- **Dependencies**: a new optional extra `labelling = ["marimo"]`, also added to `all`. S3 access uses the existing `boto3` core dependency. No new core dependencies.
- **Security and operations**: projects hold raw (possibly sensitive) text. Security relies on per-labeller storage prefixes plus platform permissions (IAM, or an authenticating proxy for hosted deployments), and this needs documenting for admins.
- **Docs and tests**: a new README section and API docstrings (picked up by mkdocs auto-nav), plus new unit tests under `tests/`.
