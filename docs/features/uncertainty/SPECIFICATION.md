# Feature specification

Multi-run agreement is available as an opt-in decoder workflow. Labelled
evaluation and calibration (AC3) are deferred.

## Problem statement

Laurium's decoder models (`src/laurium/decoder_models/extract.py::BatchExtractor`)
return structured fields extracted by an LLM. A single extraction does not
show whether the model produces consistent values across repeated runs.

## User story

As an analyst using Laurium to extract structured data from free text, I want
an uncertainty score for selected fields and each record, so that I can
identify unstable extractions for review. Agreement does not show whether an
extraction is correct.

## Scope

**In:**

- Exact agreement against the first of a caller-specified number of runs of
  the same model, prompt and parser.
- Per-field scores and diagnostics for selected fields, with the highest
  field score as the row score. First-run values and input row alignment are
  preserved.

**Out:**

- Labelled evaluation, calibration, thresholds and automatic review routing.
- Multi-model ensembles, semantic matching and other uncertainty methods.
- Encoder models, provider-specific changes and new dependencies.

## Candidate methods

Laurium implements first-run agreement, a variant of multi-run agreement.
The other candidates are not implemented. Evidence strength is from the
cited literature, not from Laurium data.

1. Multi-run agreement (self-consistency): run the same extraction n times at
   non-zero temperature, optionally across different models, and score
   per-field agreement (modal-value share, entropy of the value distribution).
   Black-box, works with every provider. Costs n times the calls. Related:
   Manakul et al., SelfCheckGPT, EMNLP 2023.
2. Semantic-equivalence clustering: group differing free-text values by meaning
   before computing entropy, so paraphrases count as agreement. Kuhn et al.,
   ICLR 2023; Farquhar et al., Nature 2024 (semantic entropy, about 0.78 to
   0.81 AUROC for detecting confabulations). Relevant to free-text fields only;
   categorical fields need exact matching.
3. Token log-probabilities: use the probability of the tokens that form each
   field value as confidence. One call, no extra cost. Needs provider support
   for log-probabilities and a way to align tokens to schema fields. Kadavath
   et al. 2022 report good calibration for pre-trained models; calibration
   degrades after RLHF.
4. Verbalised confidence: add a confidence field to the output schema. One
   call, works with every provider. Tian et al., EMNLP 2023, find it can be
   better calibrated than log-probabilities for RLHF-tuned models, but Xiong
   et al., ICLR 2024, find models are overconfident and it separates correct
   from incorrect answers weakly.
5. Conformal prediction: wrap any score above to give calibrated prediction
   sets or an abstention threshold with a coverage guarantee, using a labelled
   calibration set. Quach et al., ICLR 2024; scoping review in Phil. Trans. R.
   Soc. A 2026.
6. Combined score: fuse several signals in a small classifier trained on
   labelled data. Recent work on document field extraction reports that single
   signals separate good and bad extractions poorly at practical thresholds
   (arXiv 2606.24420, preprint, not peer reviewed).

General survey: Geng et al., "A Survey of Confidence Estimation and
Calibration in Large Language Models", NAACL 2024.

## Acceptance criteria

- AC1: Each selected field scores between 0 and 1 inclusive; each row scores
  the maximum of its selected field scores.
- AC2: A failed first run, an omitted reference field or no usable later
  comparisons gives the field a score of 1.0 and an explanatory status.
  An explicit schema-valid null is comparable.
- AC3 (deferred): Given labelled ground truth, report AUROC, expected
  calibration error and a review-rate versus accuracy table per method.
- AC4: Invalid local arguments are rejected before model calls. First-run
  agreement needs only the existing chat model interface; it does not
  require a provider capability check.
- AC5: Fixed parsed outputs produce deterministic scores. Repeated provider
  samples are not guaranteed to be reproducible.

## Interfaces and constraints

See [Architecture](../../ARCHITECTURE.md#opt-in-decoder-uncertainty) for the
interface, cost and limitations. The method uses only the configured LLM
provider and does not log prompts or model outputs.

## Validation plan

- `tests/decoder_models/test_extract.py` uses scripted model outputs and the
  real parser to check AC1, AC2, AC4 and AC5 without live provider calls.
- Evidence against labelled data (AC3) is unverified.

## Open questions

- Which approved labelled dataset can support evaluation and calibration?
