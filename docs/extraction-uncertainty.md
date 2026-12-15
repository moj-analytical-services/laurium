
# Measure extraction uncertainty

Use multi-run agreement to find extracted values that vary across runs.
It measures stability, not the probability that a value is correct. The
same model can give the same wrong answer repeatedly.

## Run an extraction with uncertainty scores

Use the configured `BatchExtractor` and customer feedback DataFrame from the
[multi-field extraction example](index.md#multi-field-extraction).
Call the opt-in method instead of `process_chunk`:

```python
results = extractor.process_chunk_with_uncertainty(
    feedback_data,
    text_column="text",
    n_runs=4,
    fields=["sentiment", "urgency"],
)
```

Set `n_runs` to at least two and select one or more distinct Pydantic schema
fields. The method retains all schema values from the first run, even if the
later runs agree on a different value. Input order and index are preserved.

## Read the results

For each selected field, the result includes three columns. For example:

| Column                            | Meaning                                                                                                                                                           |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `sentiment__uncertainty`        | `1 - matches / usable comparisons`. `0.0` means all usable comparisons match; `1.0` means none match or there is not enough information to score the field. |
| `sentiment__usable_comparisons` | Number of later runs used to score the field.                                                                                                                     |
| `sentiment__status`             | `ok`, `reference_failed`, `reference_missing`, or `no_usable_comparisons`. Any status other than `ok` has a score of `1.0`.                           |

`row_uncertainty` is the highest selected field score. `failed_runs` counts
runs that fail after fallback attempts, including the first run if it fails.

For example, if the first sentiment is `negative` and the later runs return
`negative`, `positive`, and a failed extraction, the output keeps `negative`
and reports `0.5` uncertainty with two usable comparisons. Read the score
alongside the comparison count and status: one match and ten matches both
score `0.0`, but do not provide the same evidence.

Comparisons use exact equality of validated values: list order matters and
paraphrases can disagree. A schema-valid, explicitly returned null is
comparable. An omitted field is not, even when the schema supplies a default.
If the first run fails or omits a selected field, later runs do not replace
that value.

## Cost and limitations

Without caching, `n_runs=4` makes four primary model calls per row, plus any
fallback attempts. Retries do not add comparisons. Use model settings that
allow sampling variation where supported, and avoid response caching when
you want a fresh model response on each pass. Deterministic settings,
caching, and few usable comparisons can all make agreement look higher
than it is.

For single-pass extraction without scores, continue to use `process_chunk`.
