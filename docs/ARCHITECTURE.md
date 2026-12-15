# Architecture overview

## Purpose

Laurium extracts structured data from free text and generates synthetic text
data. A user defines a schema of fields, builds a prompt and runs an LLM over a
dataset to get one row of attributes per text. Encoder models (SetFit,
transformer fine-tuning, NLI) provide a trainable alternative to LLM
extraction.

## Components

Source lives in `src/laurium/`:

- `decoder_models/`: LLM extraction. Part of the base install.
- `encoder_models/`: trainable encoder classifiers. Needs the optional
  `encoder` extra.
- `components/`: helpers shared by both.

`decoder_models/`:

- `src/laurium/decoder_models/llm.py::create_llm` builds a LangChain chat model
  for Ollama, Bedrock, Anthropic or OpenAI.
  `list_bedrock_models` lists the Bedrock models in a region.
- `src/laurium/decoder_models/pydantic_models.py` builds the output schema
  dynamically (`create_label_model`, `make_dynamic_example_model`).
- `src/laurium/decoder_models/prompts.py::create_prompt` builds the few-shot
  chat prompt, embedding the schema and field descriptions.
- `src/laurium/decoder_models/extract.py::BatchExtractor` runs
  `prompt | llm | parser` over a DataFrame column in batches.

`encoder_models/`:

- `src/laurium/encoder_models/setfit/setfit.py::SetFit` wraps SetFit training.
- `src/laurium/encoder_models/transformers/fine_tune.py::FineTuner` fine-tunes
  a transformer.
- `src/laurium/encoder_models/transformers/preprocess.py::Preprocessor`
  tokenises text and hypothesis pairs into dataloaders.
- `src/laurium/encoder_models/transformers/nli.py::NLIModelPL` scores
  entailment between text pairs.

`components/`:

- `src/laurium/components/load.py::data_loader` yields DataFrame chunks from a
  templated SQL query through `pydbtools` (Athena).
- `src/laurium/components/extract_context.py::SpacyPipeline` finds keyword
  mentions and returns sentence-window context for each.
- `src/laurium/components/eval_metrics.py::compute_metrics` computes
  classification metrics with the Hugging Face `evaluate` library.
- `src/laurium/components/generate_pii.py` and
  `src/laurium/components/utils.py` provide synthetic names and small text and
  tensor helpers.

## Data flow

```mermaid
flowchart LR
    A[data_loader chunk] --> B[BatchExtractor.process_chunk]
    P[create_prompt] --> B
    L[create_llm] --> B
    S[create_label_model] --> B
    B --> C[DataFrame plus one column per field]
```

1. `data_loader` yields chunks of free text, or the caller supplies a
   DataFrame.
2. The caller builds an output model, a prompt and an LLM.
3. `BatchExtractor.process_chunk` sends the text column through the chain in
   batches of `batch_size`, with up to `max_concurrency` concurrent calls.
4. If a batch raises `OutputParserException` or returns an empty result, the
   failed items are retried individually, up to `max_retries` times. Items that
   still fail get `None` in every field.
5. The result is the input DataFrame with one added column per schema field.

The encoder path starts from `SpacyPipeline.generate_df_context`.
`Preprocessor.df_context_to_dataloader` turns the context into a dataloader,
which `NLIModelPL` scores. `FineTuner` and `SetFit` train models on tokenised
data, and `compute_metrics` evaluates predictions.

External systems: the LLM providers, AWS Athena through `pydbtools`, and
Hugging Face for model downloads.

## Opt-in decoder uncertainty

`src/laurium/decoder_models/extract.py::BatchExtractor.process_chunk_with_uncertainty`
takes a chunk, its text column, `n_runs` (at least two), and a non-empty
selection of distinct schema fields. It preserves the input index and keeps
the first run's extracted values. Later runs contribute only to the scores.
`process_chunk` remains the single-run interface.

For each selected field, `<field>__uncertainty` is one minus the share of
usable later comparisons that exactly match the first value. List order
matters. Explicit nulls count; omitted fields (even those with defaults) and
failed runs do not. `<field>__usable_comparisons` reports the number used.
`<field>__status` is `ok` for a scored comparison, or `reference_failed`,
`reference_missing` or `no_usable_comparisons` when uncertainty is set to
1.0. `failed_runs` counts exhausted logical runs, and `row_uncertainty` is the
largest selected field score.

Without caching, each input row needs `n_runs` primary model calls plus any
fallback attempts. Retries do not add votes. This measures stability, not
calibrated confidence: a model can repeatedly give the wrong answer, and
deterministic settings, caching and few usable comparisons can inflate
agreement. Fixed outputs give deterministic scores; provider samples may vary.

## Operational constraints

- Python 3.13 or later.
- Torch, transformers, setfit, datasets and optuna are only in the `encoder`
  extra, so base-install modules do not import them.
- `create_llm` takes `api_key` for Anthropic and OpenAI. Bedrock uses the
  standard boto3 credential chain. Credentials are never committed.
- Ollama must be running (`ollama serve`). `BatchExtractor` raises
  `RuntimeError` when it cannot connect.
- Logging follows [LOGGING.md](LOGGING.md). Testing follows
  [TESTING.md](TESTING.md).
- CI (`.github/workflows/pull-request.yml`) runs Ruff and
  `uv run coverage run -m pytest tests`. Coverage must be at least 75%
  (`fail_under` in `pyproject.toml`).
- mkdocs builds the API reference from the NumPy docstrings, so public
  docstrings are part of the documentation.

## Key trade-offs

- **Dynamic Pydantic schemas:** one extractor serves any field set and the
  parser validates the output. Schemas are built at runtime, so they are not
  checked statically.
- **Batch first, individual fallback:** one malformed response does not lose a
  batch. Failures are returned as `None` rather than raised, so callers must
  handle missing values.
- **LangChain provider abstraction:** one `create_llm` entry point for every
  provider, at the cost of depending on LangChain's provider packages.
- **Optional `encoder` extra:** keeps the base install light for LLM-only
  users. Encoder modules fail to import without the extra.
