# Feature specification

> Draft. This is a proposed, unbuilt feature. Method choice, scope and
> acceptance criteria need a human decision (see Open questions) before the
> planner runs.

## Problem statement

Laurium's decoder models (`src/laurium/decoder_models/extract.py::BatchExtractor`)
return structured fields extracted by an LLM, with no indication of how far
each value can be trusted. Analysts cannot tell which extractions need human
review, so they either review everything or trust everything. The package
needs per-field and per-record uncertainty metrics, with evidence that those
metrics track actual error.

## User story

As an analyst using Laurium to extract structured data from free text, I want
an uncertainty score for each extracted field, so that I can route
low-confidence records to manual review and report the reliability of the rest.

## Scope

**In:**

- Research note comparing candidate uncertainty methods for structured
  extraction, with sources (see Candidate methods).
- One or more uncertainty metrics computed per field and per record, selected
  after the research.
- An evaluation of each metric against labelled data: discrimination (AUROC of
  uncertainty against field error) and calibration (expected calibration
  error), plus a review-rate versus accuracy curve.
- Placement under `src/laurium/decoder_models/` (generation) and
  `src/laurium/components/eval_metrics.py` (scoring), following
  `docs/ARCHITECTURE.md`.

**Out:**

- Fine-tuning or changing models to improve calibration.
- Encoder models (SetFit, NLI classification).
- A user interface for review routing.
- Changes to how provider clients are created beyond what a chosen method
  strictly needs (`decoder_models/llm.py` stays the only place that creates
  them).

## Candidate methods

Proposed, none built. Evidence strength is from the cited literature, not from
Laurium data.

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

- AC1: Given an extraction run and its per-field uncertainty method, when
  scores are computed, then every extracted field has a score in a documented
  range and every record has an aggregate score.
- AC2: Given a field where the model fails to return a value, when scores are
  computed, then the field is flagged as missing and carries the maximum
  uncertainty, not a silent default.
- AC3: Given labelled ground truth, when the evaluation runs, then it reports
  AUROC, expected calibration error and a review-rate versus accuracy table
  per method.
- AC4: Given a provider that does not support a method's requirement (for
  example log-probabilities), when that method is requested, then it raises a
  clear error before any model call is made.
- AC5: Given the same inputs and a fixed random seed where the provider
  supports one, when scores are computed twice, then results are reproducible
  or the doc states which methods are not.

## Interfaces and constraints

- Inputs: texts, a prompt and Pydantic schema as used by `BatchExtractor`, and
  for evaluation a labelled dataframe.
- Outputs: dataframe columns alongside the extracted fields, one score column
  per field plus a record-level score. Exact naming to be decided.
- Dependencies: base install only. No torch, transformers or setfit imports
  outside the `encoder` extra. Semantic clustering with an NLI model would
  need that extra, so it is optional or uses an embedding or string-match
  alternative. See Open questions.
- Cost: multi-run methods multiply LLM calls by n. The design states the call
  count and exposes n.
- Privacy: texts may be sensitive. No new network dependencies and no
  third-party services beyond the configured LLM provider.
- Standards: `docs/CODING_STANDARDS.md`, `docs/LOGGING.md`, `docs/TESTING.md`.

## Validation plan

- Unit tests mirroring each new module under `tests/`, using fake LLM chains
  with scripted outputs (no real provider calls) for AC1, AC2, AC4, AC5.
- Metric functions tested against hand-computed AUROC, calibration error and
  review-rate values for AC3.
- Evidence on real data: run the evaluation on a labelled Laurium dataset and
  record results in the research note. Unverified until a dataset is chosen.
- `uv run pytest -q <paths>`, `ruff check` and `ruff format --check` on touched
  files. The baseline has 21 failures in
  `tests/components/test_extract_context.py` because the spaCy model is not
  installed.

## Open questions

- Which methods are in the first release? Suggested: multi-run agreement plus
  verbalised confidence, with log-probabilities as a stretch goal, evaluated
  head to head.
- Which providers must be supported (Bedrock, Ollama, Anthropic, OpenAI)? This
  decides whether log-probabilities are viable.
- Is a labelled dataset available for calibration and evaluation, and how many
  records?
- Is the unit of uncertainty the field, the record, or both? Are fields
  categorical, free text, or mixed?
- Is extra cost of n runs acceptable, and what n and models?
- Is the NLI-based semantic clustering allowed given it needs the `encoder`
  extra?
- Is the deliverable a research note only, a library feature, or both?
