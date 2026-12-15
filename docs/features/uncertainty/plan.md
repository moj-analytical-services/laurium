# Implementation plan: multi-run extraction agreement

**Status:** Implemented and independently reviewed. Labelled evaluation and
calibration (AC3) remain deferred. The [feature specification](SPECIFICATION.md)
records the acceptance criteria.


## Goal and scope



Laurium's structured decoder extraction supports opt-in uncertainty scoring.

Run the same configured model, prompt and parser over the same inputs an

explicit number of times. Keep the first run's extracted values, measure

agreement with those values for selected fields, and use the highest field

uncertainty for each row. This is a stability signal, not a probability that

the extraction is correct.



Confirmed: one configured model; retain first-run values; exclude failed

runs from agreement; flag insufficient observations; assign maximum

uncertainty when the reference run fails or the selected reference value is

missing. Defer labelled evaluation and calibration. Also out of scope:

multi-model ensembles, semantic matching, provider-specific changes, the

encoder extra, and automatic review routing.



## Current state



- `src/laurium/decoder_models/extract.py::BatchExtractor` uses

  `prompt | llm | parser`, batching and bounded concurrency. Parse failures

  can trigger individual retries. The legacy output collapses exhausted

  failures to all-`None` rows; those cannot be identified reliably by

  comparing public DataFrames, because a parsed null can be a valid value.
  The shared batch path retains parsed results and distinguishes exhausted
  failures before flattening the output.

- The legacy `process_chunk` concatenates results with a fresh positional
  index. The opt-in `process_chunk_with_uncertainty` attaches results by row
  position and preserves the original index, including repeated labels.

- `src/laurium/decoder_models/llm.py::create_llm` defaults to temperature zero.

  Meaningful sampling depends on the caller's model

  configuration, including avoiding response caching for repeated samples.

- `src/laurium/components/eval_metrics.py::compute_metrics` evaluates
  classifier logits against labels

  through Hugging Face `evaluate`. This release needs neither that path nor

  any new dependency.



## Implemented contract



- `BatchExtractor.process_chunk_with_uncertainty` takes the chunk, text column,
  `n_runs >= 2`, and a non-empty selection of schema fields.
  `process_chunk` remains the single-run interface. The opt-in path validates
  the text column, run count, field selection and diagnostic column names
  before calling the model.

- The first logical run is the reference. For each selected field with

  a valid reference value, score `1 - matching_comparisons / usable_comparisons`

  over subsequent runs only. Use exact equality of validated values, with

  no semantic or order normalisation (list order matters). An explicitly

  returned, schema-valid null is comparable; an omitted field is missing,

  even if Pydantic filled a default. Other valid falsy values count normally.

- Exclude failed later runs and omitted later field values from the

  denominator. If the reference run fails, a selected reference field is

  missing, or no usable comparison remains, emit `1.0` and a diagnostic

  identifying why. Do not silently substitute a later extraction. Include

  usable comparison counts per field and failed logical-run counts per row

  so that one match does not look like the same evidence as many.

- Return the input and reference extraction columns plus per-selected-field

  uncertainty and diagnostics, and one row uncertainty column. Keep input

  order, index and row count. Empty chunks return the same output layout

  without model calls. The method docstring lists the exact column names.

- Run passes sequentially, using existing batch size, concurrency and retry

  limits within a pass. A retry is not another vote. Budget `n_runs` primary

  model invocations per input row on the normal uncached path, plus existing

  fallback attempts. Reuse fallback handling; do not suppress provider or

  configuration errors that already propagate. Do not log prompts, outputs

  or exception text that may contain them.



## Completed tasks and acceptance checks



1. **Preserve extraction outcomes internally.** In `extract.py`, carry

   parsed field presence and exhausted-failure status through the shared

   batch path before flattening to the legacy output. Read Pydantic's

   explicit-field metadata before discarding the parsed object. Add mirrored

   `tests/decoder_models/test_extract.py` coverage for a legitimate all-null

   result versus failure, successful fallback, exhausted fallback, and

   legacy single-run output and fatal-error behaviour.

2. **Implement and test agreement scoring.** Keep scoring local and pure.

   Check unanimous and mixed comparisons, scores within `[0, 1]`, explicit

   null versus omitted/defaulted fields, failed comparisons excluded, no

   usable comparisons, failed or missing reference, and the maximum across

   selected fields. Example: reference `A`, then `A`, `B`, and failure

   yields `0.5` with two usable comparisons, not `1/3` or `2/3`.

3. **Wire the opt-in DataFrame method.** Use scripted LLM responses with the

   real parser to verify logical-run count, batch boundaries, retries not

   adding votes, retained first-run values even when later values agree

   against them, preserved row alignment with repeated/non-default indices,

   selected-field diagnostics, and no calls for empty or invalid inputs.

4. **Document and verify.** Update the feature spec to mark this slice and

   explicitly defer its labelled-evaluation criterion (AC3). Document the

   opt-in interface in its docstring and the architecture overview; explain

   that AC4 requires no provider capability check in this slice beyond

   the existing model interface and local input validation; for AC5,

   demonstrate deterministic scoring of fixed outputs without promising

   reproducible provider samples. Tasks 1–3 cover field/row uncertainty and

   missing results (AC1/AC2).

   Run `uv run --no-sync pytest -q tests/decoder_models/test_extract.py`,

   `uv run --no-sync ruff check` and `uv run --no-sync ruff format --check`

   on touched Python files. Run the full suite if it can be run without

   unauthorised live provider calls or installing unrequested dependencies.

   Distinguish the previously observed missing spaCy model from any new

   failures. Verify that `uv.lock` and unrelated user files remain untouched.



## Risks and follow-up



- Models can agree on the wrong answer. Deterministic settings, caching,

  small sample counts and varying failure rates can also give misleadingly

  high agreement. Document these limitations; do not represent agreement

  as calibrated confidence.

- Exact equality counts paraphrases and reordered lists as disagreement.

  Start by selecting fields whose literal values carry the meaning;

  rationale and explanation fields can be left unscored.

- Later work can evaluate error detection and review-rate trade-offs on an

  approved labelled dataset. No thresholds, calibration claims or empirical

  gains are part of this release.

## Verification and review

- `uv run --no-sync pytest -q tests/decoder_models/test_extract.py` passed all
  33 tests. `uv run --no-sync ruff check` and
  `uv run --no-sync ruff format --check` passed on the extractor and its
  mirrored tests. The dependency lockfile is unchanged.
- `uv run --no-sync pytest -q --ignore=tests/decoder_models/test_llm.py`
  reported 104 passes, 1 expected failure and 21 failures from the missing
  `en_core_web_sm` spaCy model. Live provider integration tests were excluded.
- The API reference renders with a temporary MkDocs configuration that omits
  the incompatible inventory setting. The standard configuration does not
  build with the locked documentation tooling.
- Independent review found no blockers. Empty chunks preserve column names
  but may not preserve diagnostic dtypes. Under exact equality, `NaN` does
  not match itself. Input columns that share extraction field names can
  produce duplicate labels; diagnostic collisions are rejected.
