# Architecture overview

## Purpose

Laurium turns free text into structured data. An analyst describes the fields
they want as a schema, for example `{"sentiment": Literal["positive",
"negative"]}`. Laurium uses that schema to prompt a language model, and parses
the answer into one column per field. Laurium also provides tools for
keyword context extraction, fine-tuning smaller encoder models and generating
synthetic data.

`src/laurium/labelling/` lets people label text by hand against the same
schema, as described under [Labelling](#labelling) and specified in
[SPECIFICATION.md](SPECIFICATION.md).

## Components

All code lives in `src/laurium/`.

### `decoder_models`: extraction with LLMs

- `llm.py::create_llm` returns a LangChain chat model for Ollama, AWS
  Bedrock, Anthropic or OpenAI (including OpenAI-compatible endpoints). Any
  other provider raises `NotImplementedError`.
  `llm.py::list_bedrock_models` lists the Bedrock models in a region.
- `prompts.py::create_prompt` builds a few-shot `ChatPromptTemplate`. Given
  a schema, `prompts.py::format_schema_for_prompt` adds each field's type,
  allowed values and description to the system message.
- `pydantic_models.py::make_dynamic_example_model` builds a Pydantic model
  from the same schema and descriptions, with every field required and extra
  fields forbidden. `pydantic_models.py::create_label_model` builds a
  `label` and `explanation` model from a list of labels.
- `extract.py::BatchExtractor` chains prompt, model and parser. It runs
  texts in batches, retries failed texts one at a time, and fills fields
  with `None` for texts that still fail. `BatchExtractor.process_chunk`
  returns the input `DataFrame` with one column added per schema field.

### `components`: shared helpers

- `load.py::data_loader` renders a SQL template with `pydbtools` and yields
  Athena query results in chunks.
- `extract_context.py::SpacyPipeline` finds keyword mentions with spaCy's
  `en_core_web_sm` model and returns the sentences around each mention.
- `eval_metrics.py::compute_metrics` scores predictions with Hugging Face
  `evaluate`.
- `generate_pii.py::add_unique_names` adds fake names from Faker to inputs
  for synthetic data.
- `utils.py` holds text and tensor helpers.

### `encoder_models`: fine-tuning (optional `encoder` extra)

- `transformers/fine_tune.py::FineTuner` fine-tunes a Hugging Face model
  for classification or natural language inference, with optional LoRA via
  `peft`. `DataConfig` describes the input columns.
- `transformers/preprocess.py::Preprocessor` and
  `transformers/nli.py::NLIModelPL` prepare data for, and run, zero-shot
  classification by entailment.
- `setfit/setfit.py::SetFit` trains few-shot SetFit classifiers.

### Notebooks

`notebooks/marimo/` holds interactive marimo notebooks for prompt
engineering and fine-tuning, and `notebooks/jupyter/` holds worked
examples. They use the package and are not part of it.

### Dependencies and extras

| Install | Adds |
| --- | --- |
| `laurium` | LLM extraction, loading, spaCy, metrics |
| `laurium[encoder]` | `torch`, `transformers`, `peft`, `setfit` and others |
| `laurium[notebooks]` | `marimo`, `altair` |
| `laurium[labelling]` | `marimo`, `scikit-learn`, `statsmodels` |
| `laurium[all]` | All of the above |

The spaCy `en_core_web_sm` model is installed separately, as the README
describes.

## Data flow

The schema is the single source of truth for both the prompt and the parser,
so the model is told the same fields that are then checked.

```mermaid
flowchart LR
    athena[(Athena)] -->|data_loader| df[DataFrame chunk]
    df -.->|optional| spacy[SpacyPipeline context]
    spacy -.-> df
    schema[schema + descriptions] --> prompt[create_prompt]
    schema --> model[make_dynamic_example_model]
    model --> parser[PydanticOutputParser]
    llm[create_llm] --> be[BatchExtractor]
    prompt --> be
    parser --> be
    df --> be
    be --> out[DataFrame + one column per field]
```

External systems:

- **LLM providers:** a local Ollama server, AWS Bedrock, Anthropic or
  OpenAI.
- **AWS:** Athena (through `pydbtools`) for input data, and Bedrock for
  models.
- **Hugging Face:** model weights, datasets and metrics for the encoder
  models and `compute_metrics`.

## Labelling

`src/laurium/labelling/` lets people label text by hand against the same
schema used for extraction. All logic sits in plain modules. A marimo app is
a thin layer on top, so the logic can be tested without a browser.

The analyst sets up a job at a shared S3 prefix. Each labeller runs the app
in their own Analytical Platform workspace, where workspaces are private, so
the shared prefix is how rows reach labellers and labels come back. A local
directory works the same way for tests and single-user runs.

| Module | Responsibility |
| --- | --- |
| `schema.py` | Read fields from the schema; check and convert values |
| `allocation.py` | Assign rows to labellers, with shared rows for all |
| `storage.py` | Read and write objects in a local folder or S3 prefix |
| `store.py` | Set up jobs; save, read and validate label records |
| `identity.py` | Find the labeller's platform username |
| `export.py` | Wide and long label tables |
| `agreement.py` | Cohen's or Fleiss' kappa per field |
| `app.py` | marimo interface; the only module importing marimo |
| `__main__.py` | `python -m laurium.labelling`, which serves `app.py` |

```mermaid
flowchart LR
    subgraph analyst[Analyst workspace]
        df[DataFrame] --> setup[create_job]
        schema[schema + descriptions] --> setup
        exp[read_labels] --> wide[wide_table]
        exp --> long[long_table]
        exp --> agree[agreement]
    end
    subgraph s3[Shared S3 prefix]
        job[(job.json: rows, fields, allocation)]
        recs[(labels/: one record per save)]
    end
    subgraph labeller[Each labeller's workspace]
        app[marimo app]
        id[platform username or typed name] --> app
    end
    setup --> job
    job --> app
    app -->|save_label| recs
    recs --> exp
    job --> exp
```

Each save writes a new object, so labellers never overwrite each other and
the full history is kept. The latest record for each labeller and row is
the one used. Hosting the app centrally is later work.

`scripts/labelling_demo.py` sets up a demo job from the made-up comments in
`data/labelling_demo/customer_feedback.csv` and saves simulated labels, so
the app and agreement can be tried without real data.

## Operational constraints

- **Runtime:** Python 3.13 or later, managed with `uv`.
- **Secrets:** API keys for Anthropic and OpenAI are passed to
  `create_llm` by the caller. AWS access for Bedrock and Athena uses the
  standard AWS credential chain through `boto3`. The package reads no
  environment variables or config files of its own.
- **Data:** MoJ data is never committed, as
  [CODING_STANDARDS.md](CODING_STANDARDS.md) sets out. Free text may be
  sensitive, so logs must not contain it.
- **Logging:** `extract.py::BatchExtractor` and the `labelling` modules
  log through module-level loggers. Labelling logs hold row IDs and counts,
  never text or label values. Conventions are in [LOGGING.md](LOGGING.md).
- **Testing:** tests run without network, credentials or real models, as
  [TESTING.md](TESTING.md) describes. Pull requests run Ruff format and
  lint checks, and pytest with coverage on Python 3.13 and 3.14. Coverage
  of `src/` must be at least 75%.
- **Documentation:** the docs site is built with MkDocs on pushes to
  `main`. The API reference is generated from docstrings in
  `src/laurium/`. `mkdocs.yaml` excludes `ARCHITECTURE.md` and
  `SPECIFICATION.md` from the site.

## Key trade-offs

- **LangChain for providers.** One interface covers local and cloud models,
  at the cost of a large dependency set and LangChain's release pace.
- **One schema for prompt and parser.** Prompt and output checks can't drift
  apart. The schema is a plain dictionary, so it is easy to write. The
  prompt shows `Literal` options in full, but only the outer name of other
  types, so `list[Literal["a", "b"]]` appears as `<list>`.
- **Batch first, then retry one at a time.** Batches are fast. Single
  retries stop one bad answer failing a whole batch, and failures appear as
  `None` rather than errors.
- **Heavy machine learning dependencies are optional.** Most users only
  need LLM extraction, so `torch` and `transformers` stay in the `encoder`
  extra.
- **Labelling: logic separate from the interface.** This keeps the logic
  testable and allows the interface to change later.
- **Labelling: one S3 object per label.** Plain S3 can't append, and a
  shared file would let labellers overwrite each other. Separate objects
  need no database or locking. Reading many small objects is slower, but
  jobs are sized for human labelling, so this is acceptable.
