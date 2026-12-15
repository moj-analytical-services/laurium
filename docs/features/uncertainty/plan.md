# Implementation plan: multi-run extraction agreement

**Status:** The opt-in workflow, tests and user documentation are in place.
Independent review found no blockers. Labelled evaluation and calibration
(AC3) remain deferred. See the [feature specification](SPECIFICATION.md) for
the acceptance criteria and the [user guide](../../extraction-uncertainty.md)
for usage.

## Work completed

1. **Shared extraction path.** `src/laurium/decoder_models/extract.py::BatchExtractor`
   retains Pydantic's explicit field-presence metadata and distinguishes
   exhausted failures from parsed nulls. The legacy `process_chunk` retains
   its single-pass result and fatal-error behaviour.
2. **Opt-in DataFrame API.** `process_chunk_with_uncertainty` preserves
   first-run values, input row order and index, including repeated labels.
   It returns field scores, usable comparison counts, field statuses, a
   failed-run count and the maximum selected field score for each row.
   Invalid arguments fail before model calls; empty chunks return the same
   column layout without calling the model.
3. **Tests.** `tests/decoder_models/test_extract.py` covers agreement,
   omission and null handling, retries, row alignment, invalid inputs and
   deterministic scoring of fixed outputs. Integration cases use a scripted
   model and the real parser.
4. **Documentation.** The method docstring, [architecture overview](
   ../../ARCHITECTURE.md#opt-in-decoder-uncertainty), and user guide describe
   the API and its limits. The repository README and documentation homepage
   link to the guide. The guide's example runs against a scripted model.

## Questions answered

| Question | Decision |
| --- | --- |
| Which uncertainty method is in scope? | Exact agreement against the first run of one configured model, prompt and parser. No ensembles, semantic matching, other scoring methods or encoder dependencies. |
| Which extracted values are returned? | First-run values only. Later runs contribute evidence; they never replace the first run, even if they agree with each other. |
| What gets scored? | Caller-selected schema fields and each row. A field scores `1 - matches / usable comparisons`; the row takes the largest selected field score. List order matters. |
| How are missing data and failures handled? | Explicit schema-valid nulls count; omitted fields and failed later runs do not. A failed reference, an omitted reference field or zero usable comparisons gives `1.0` and a reason. Comparison counts expose how much evidence supports a score. |
| Who chooses the run count and model settings? | The caller supplies `n_runs >= 2` and configures the model. Passes reuse the existing batch, concurrency and retry settings. An uncached run costs one primary call per row per pass plus any fallback attempts; retries are not votes. |
| Are provider-specific changes or checks needed? | No. Agreement scoring uses the existing chat model interface and validates local arguments before calls. The default temperature and provider clients are unchanged. |
| Are scores reproducible or calibrated? | Fixed parsed outputs produce deterministic scores. Live samples may vary, while deterministic settings and caching can inflate agreement. The score measures stability, not correctness or calibrated confidence. |
| Does the feature route records for review? | No. Thresholds, automatic review routing and labelled evaluation are outside this slice. |

## Verification and review

- `uv run --no-sync pytest -q tests/decoder_models/test_extract.py` passed all
  33 tests. `uv run --no-sync ruff check` and
  `uv run --no-sync ruff format --check` passed on the extractor and its
  tests. The dependency lockfile is unchanged.
- `uv run --no-sync pytest -q --ignore=tests/decoder_models/test_llm.py`
  reported 104 passes, 1 expected failure and 21 failures from the missing
  `en_core_web_sm` spaCy model. Live provider integration tests were excluded.
- The API reference renders with a temporary MkDocs configuration that omits
  the incompatible inventory setting. The standard configuration does not
  build with the locked documentation tooling.
- Review noted three non-blocking behaviours: diagnostic dtypes can differ
  on empty chunks, `NaN` does not match itself under exact equality, and
  input names that overlap extracted fields can produce duplicate labels.
  Diagnostic column collisions are rejected.

## Open question

Which approved labelled dataset can support AC3? Until one is selected,
AUROC, calibration error and review-rate versus accuracy remain unverified.
