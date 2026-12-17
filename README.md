# Laurium

A Python package for extracting structured data from text and generating
synthetic data using language models.

Organisations collect vast amounts of free text data containing untapped
information that could provide decision makers with valuable insights.
Laurium addresses this by providing tools for converting unstructured text into
structured data using Large Language Models. Through prompt engineering, the
package can be adapted to different use cases and data extraction requirements,
unlocking the value hidden in text data.

For example, customer feedback stating "The login system crashed and I lost all
my work!" contains information about the sentiment of the review, how urgently
it needs to be addressed, what department is responsible for addressing the
complaints and if action is required. Laurium provides the tools to extract and
structure this information enabling quantitative analysis and data-driven
decision making:

```
                                            text sentiment  urgency department action_required
The login system crashed and I lost all my work!  negative        5         IT             yes
```

This can be scaled to datasets which would be impossible to manually review and
label.

This package started from work done by the BOLD Families project on [estimating
the number of children who have a parent in prison](
    https://www.gov.uk/government/statistics/estimates-of-children-with-a-parent-in-prison
).

## Install Laurium

You can install Laurium either from PyPI or from GitHub directly.

Laurium comes with two installation options:
- **Standard Installation** (default): LLM-based text extraction and analysis
- **Advanced Installation**: Includes spaCy language models and fine-tuning capabilities

### Standard Installation

For most users who want LLM-based text extraction and analysis:

#### From PyPI
```bash
# using uv (recommended)
uv add laurium

# using pip
pip install laurium
```

#### From GitHub
```bash
# using uv
uv add git+https://github.com/moj-analytical-services/laurium.git

# using pip
pip install git+https://github.com/moj-analytical-services/laurium.git
```

### Advanced Installation

For users who need spaCy-based context extraction, keyword matching, and/or model fine-tuning and training:

#### Step 1: Install Laurium with all extras

From PyPI:
```bash
# using uv (recommended)
uv add "laurium[all]"

# using pip
pip install "laurium[all]"
```

From GitHub:
```bash
# using uv
uv add "laurium[all] @ git+https://github.com/moj-analytical-services/laurium.git"

# using pip
pip install "laurium[all] @ git+https://github.com/moj-analytical-services/laurium.git"
```

#### Step 2: Manually install the spaCy language model

**⚠️ Important:** The spaCy English language model (v3.8.0) must be installed separately due to dependency management constraints. Without this, spaCy-based features will not work.

Using uv (recommended):
```bash
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

Using pip:
```bash
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
```

Verify the installation:
```bash
python -c "import spacy; nlp = spacy.load('en_core_web_sm'); print('✓ spaCy model loaded successfully')"
```

**What's included with `laurium[all]`:**
- Encoder-based models for fine-tuning and training
- Notebook dependencies (marimo, altair) for interactive notebooks
- The human labelling interface (marimo)
- All advanced ML features (excluding spaCy model - see Step 2 above)

Individual extras can also be installed on their own: `encoder` (fine-tuning
and training), `notebooks` (notebook dependencies) and `labelling` (the
[human labelling](#human-labelling) interface).

#### Installation Quick Reference

| Use Case | Installation Steps |
|----------|-------------------|
| **LLM text extraction (most users)** | `uv add laurium` |
| **Human labelling interface** | `uv add "laurium[labelling]"` |
| **Advanced features (spaCy + fine-tuning + notebooks)** | 1. `uv add laurium[all]`<br>2. Install spaCy model manually (see Step 2 above) |

#### For Development/Testing

If you're contributing to Laurium or running the test suite locally:

```bash
# Step 1: Install development dependencies
uv sync --group dev

# Step 2: Manually install the spaCy model (required for tests to pass)
uv pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl

# Step 3: Run tests
uv run pytest tests
```

**Note:** The spaCy model is not included in the dependency groups and must be installed separately even for development work.

## LLM Provider Setup
Laurium works with both local and cloud-based language models:

### Local Models with Ollama
For running models locally without API costs:

1. Install Ollama from [ollama.ai](https://ollama.ai)
2. Spin up a local ollama server by running in your terminal: `ollama serve`
3. Pull a model by running in your terminal: `ollama pull qwen2.5:7b`

**Benefits:**

- No API costs or rate limits

- Data stays local for privacy

- Works offline

**Requirements:**

- Sufficient disk space for model storage

- GPU recommended for faster processing

### AWS Bedrock Models
For cloud-based models like Claude:

1. **AWS Account** with Bedrock service enabled

2. **Configure AWS credentials** via AWS CLI, environment variables, or IAM
   roles

3. **Bedrock permissions** for your AWS user/role

## Basic Usage

### Text Classification Pipeline

Laurium specializes in structured data extraction from text. Here's how to
build a classification pipeline:


#### Using Ollama (Local)
```python
from laurium.decoder_models import llm, prompts, pydantic_models, extract
from langchain_core.output_parsers import PydanticOutputParser
import pandas as pd
from typing import Literal

# 1. Create LLM instance
sentiment_llm = llm.create_llm(
    llm_platform="ollama", model_name="qwen2.5:7b", temperature=0.0
)

# 2. Define output schema
schema = {"ai_label": Literal[0, 1]}  # 1 for positive, 0 for negative
descriptions = {
    "ai_label": "Sentiment classification (1=positive, 0=negative)"
}

# 3. Build prompt with automatic schema integration
system_message = prompts.create_system_message(
    base_message="You are a sentiment analysis assistant. Use 1 for positive"
    "sentiment, 0 for negative sentiment.",
    keywords=["positive", "negative"],
)

extraction_prompt = prompts.create_prompt(
    system_message=system_message,
    examples=None,
    example_human_template=None,
    example_assistant_template=None,
    final_query="Analyze this text: {text}",
    schema=schema,  # Tell the LLM the output format we expect
    descriptions=descriptions,  # Provides field context to LLM
)

# 4. Create Pydantic model using same schema
OutputModel = pydantic_models.make_dynamic_example_model(
    schema=schema, descriptions=descriptions, model_name="SentimentOutput"
)

# 5. Create extractor and process data
parser = PydanticOutputParser(pydantic_object=OutputModel)
extractor = extract.BatchExtractor(
    llm=sentiment_llm, prompt=extraction_prompt, parser=parser
)

# Process your data
data = pd.DataFrame(
    {
        "text": [
            "I absolutely love this product!",
            "This is terrible, worst purchase ever.",
            "Great value for money, highly recommend!",
        ]
    }
)

results = extractor.process_chunk(data, text_column="text")
print(results.to_string(index=False))
```

This will output something like:
```
                                    text  ai_label
         I absolutely love this product!         1
  This is terrible, worst purchase ever.         0
Great value for money, highly recommend!         1
```

#### Using the AI Gateway (MoJ specific)

The AI Gateway provides an OpenAI-compatible API, therefore we can set the
platform to be `"openai"` with a custom base URL.

```python
# Same code as above, but for AI Gateway
sentiment_llm = llm.create_llm(
    llm_platform="openai",
    model_name="bedrock-claude-haiku-4-5",
    openai_api_base="https://llm-gateway.development.data-platform.service.justice.gov.uk/",
    api_key=os.getenv("AI_GATEWAY_API_KEY"),
)
# ... rest of the code remains the same
```


#### Using AWS Bedrock
```python
# Same code as above, but create LLM with Bedrock:
sentiment_llm = llm.create_llm(
    llm_platform="bedrock",
    model_name="anthropic.claude-3-haiku-20240307-v1:0",
    temperature=0.0,
    aws_region_name="eu-west-1",
)
# ... rest of the code remains the same
```

#### Other LLM providers

Laurium is also compatible with any of the [chat models provided by langchain](
https://docs.langchain.com/oss/python/integrations/chat). For example, to use
with llama.cpp,

```python
from langchain_community.chat_models import ChatLlamaCpp

# Same code as above, but create LLM with LangChain:
sentiment_llm = ChatLlamaCpp(
    temperature=0.0,
    model_path="path/to/a/local/model.gguf",
)
# ... rest of the code remains the same
```

### Multi-Field Extraction

#### Define Complex Output Schemas
Extract multiple pieces of structured data simultaneously:

```python
# Create LLM instance
feedback_llm = llm.create_llm(
    llm_platform="ollama", model_name="qwen2.5:7b", temperature=0.0
)

# Schema for analyzing customer feedback using Literal types for constraints
from typing import Literal

schema = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],  # 1-5 scale
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}

descriptions = {
    "sentiment": "Customer's emotional tone",
    "urgency": "How quickly this needs attention (1=low, 5=urgent)",
    "department": "Which department should handle this",
    "action_required": "Whether immediate action is needed",
}

# Build prompt with automatic schema integration
system_message = prompts.create_system_message(
    base_message="Analyze customer feedback and extract structured information.",
    keywords=["urgent", "complaint", "praise", "bug", "feature"],
)

# Schema automatically added to prompt - no manual JSON formatting needed!
extraction_prompt = prompts.create_prompt(
    system_message=system_message,
    examples=None,  # We'll add examples in the next section
    example_human_template=None,
    example_assistant_template=None,
    final_query="Feedback: {text}",
    schema=schema,  # Automatically shows allowed values and types
    descriptions=descriptions,  # Provides field context to LLM
)

FeedbackModel = pydantic_models.make_dynamic_example_model(
    schema=schema,
    descriptions=descriptions,
    model_name="CustomerFeedbackAnalysis",
)
```

#### Improve Accuracy with Examples
Add few-shot examples to guide the model:

```python
# Training examples for better extraction - JSON format must match schema
few_shot_examples = [
    {
        "text": "System is down, can't access anything!",
        "sentiment": "negative",
        "urgency": 5,
        "department": "IT",
        "action_required": "yes",
    },
    {
        "text": "Love the new interface design",
        "sentiment": "positive",
        "urgency": 1,
        "department": "Product",
        "action_required": "yes",
    },
]

extraction_prompt = prompts.create_prompt(
    system_message=system_message,
    examples=few_shot_examples,
    example_human_template="Feedback: {text}",
    example_assistant_template="""{{
        "sentiment": "{sentiment}",
        "urgency": {urgency},
        "department": "{department}",
        "action_required": "{action_required}"
    }}""",
    final_query="Feedback: {text}",
    schema=schema,  # Schema formatting still included with examples
    descriptions=descriptions,
)

# Create extractor and process sample data
parser = PydanticOutputParser(pydantic_object=FeedbackModel)
extractor = extract.BatchExtractor(
    llm=feedback_llm,  # your LLM instance
    prompt=extraction_prompt,
    parser=parser,
)

# Sample customer feedback data
feedback_data = pd.DataFrame(
    {
        "text": [
            "The login system crashed and I lost all my work!",
            "Really appreciate the new dark mode feature",
            "Can we get a mobile app version soon?",
            "Billing charged me twice this month, need help",
        ]
    }
)

results = extractor.process_chunk(feedback_data, text_column="text")
print(results.to_string(index=False))
```

This will output something like:
```
                                            text sentiment  urgency department action_required
The login system crashed and I lost all my work!  negative        5         IT             yes
     Really appreciate the new dark mode feature  positive        2    Product              no
           Can we get a mobile app version soon?   neutral        3    Product             yes
  Billing charged me twice this month, need help  negative        3    Support             yes
```

## Human Labelling

`laurium.labelling` lets people without coding experience label text against
the same `schema` used for LLM extraction, for example to build an evaluation
set or to check model output. It needs the `labelling` extra:

```bash
uv add "laurium[labelling]"     # or: pip install "laurium[labelling]"
```

Schema fields can be `Literal[...]` choices, `bool`, `int` or free-text `str`.

### Try the demo

To see the whole workflow without preparing any data, create a demo project
from one of two built-in fictional datasets: `tickets` (the default, with
four fields per support ticket) or `reviews` (binary sentiment). Use a local
folder:

```bash
python -m laurium.labelling.demo labelling-demo --simulate 0.5
```

This creates a project for the labellers `alice`, `bob` and `carol`, with 20%
of items shared by all of them. `--simulate 0.5` pre-labels half of each
labeller's items, shared items first, with occasional deliberate
disagreements, so the results below have something to show. The command
prints each labeller's command for opening the interface, for example:

```bash
python -m laurium.labelling labelling-demo --labeller alice
```

Run `python -m laurium.labelling.demo --help` for the other options:
dataset, labellers, overlap, seed, disagreement rate and overwrite. The same
is available from Python, and the human labels can be compared with the
demo's reference labels:

```python
from laurium.labelling.demo import compare_to_reference, create_demo_project

project = create_demo_project(
    "labelling-demo", dataset="reviews", simulate_fraction=1, overwrite=True
)
project.agreement()
compare_to_reference(project, "reviews")  # match rate per field
```

### 1. Create a labelling project

An analyst creates a project from a DataFrame. Items are split between the
labellers, and `overlap_fraction` of them are given to *every* labeller so
inter-rater agreement can be measured. With `overlap_fraction=0.1`, 10% of
items are labelled by everyone and the rest are split evenly, each labelled
by one person. The split is random but repeatable with `seed`.

Binary classification (the project location can be a local folder or an
`s3://bucket/prefix`):

```python
from typing import Literal

import pandas as pd
from laurium.labelling import create_project

reviews = pd.DataFrame(
    {
        "id": [1, 2, 3],
        "text": [
            "I absolutely love this product!",
            "This is terrible, worst purchase ever.",
            "Great value for money, highly recommend!",
        ],
    }
)

project = create_project(
    reviews,
    id_column="id",
    text_column="text",
    schema={"ai_label": Literal[0, 1]},  # 1 for positive, 0 for negative
    descriptions={
        "ai_label": "Sentiment classification (1=positive, 0=negative)"
    },
    labellers=["alice@example.gov.uk", "bob@example.gov.uk"],
    storage_uri="labelling/reviews",
)
```

Several fields per item, with 25% of items labelled by all three labellers.
Other DataFrame columns can be shown to labellers as read-only context:

```python
feedback = pd.DataFrame(
    {
        "id": [101, 102, 103, 104],
        "text": [
            "The login system crashed and I lost all my work!",
            "Really appreciate the new dark mode feature",
            "Can we get a mobile app version soon?",
            "Billing charged me twice this month, need help",
        ],
        "channel": ["email", "web", "web", "phone"],
    }
)

project = create_project(
    feedback,
    id_column="id",
    text_column="text",
    schema={
        "sentiment": Literal["positive", "negative", "neutral"],
        "urgency": Literal[1, 2, 3, 4, 5],  # 1-5 scale
        "department": Literal["IT", "Support", "Product", "Sales", "Other"],
        "action_required": Literal["yes", "no"],
    },
    labellers=["alice", "bob", "carol"],
    storage_uri="labelling/feedback",
    overlap_fraction=0.25,
    context_columns=["channel"],
    seed=42,
)
print(project.summary())  # items assigned and shared per labeller
```

### 2. Label

Each labeller opens the interface in their browser, sees one item at a time
and picks a value for each field. Labels are saved as they go, so they can
stop and pick up later where they left off.

```bash
python -m laurium.labelling labelling/feedback --labeller alice
```

The labeller can also be set with the `LAURIUM_LABELLER` environment variable.

### 3. Collect results

```python
from laurium.labelling import open_project

project = open_project("labelling/feedback")
project.progress()  # items assigned and labelled per labeller
project.labels()  # one row per labeller and item
human = project.consolidated()  # one row per item
project.agreement()  # agreement and kappa on the shared items
```

`consolidated()` has the ID, the text, one column per schema field (named as
in the schema, so it joins to `BatchExtractor` output on the ID) and
`n_labellers`. Where several people labelled an item the most common value
is used, and ties are left missing. To get a `human_label` column for the
binary example, rename it:

```python
human = open_project("labelling/reviews").consolidated()
human = human.rename(columns={"ai_label": "human_label"})
```

`agreement()` gives, for each field, the number of shared items labelled by
everyone, the percentage on which everyone agreed, and Cohen's kappa (two
labellers) or Fleiss' kappa (three or more). Free-text fields are not
included in agreement.

### Keeping data secure

The project location holds an `admin/` area (the full dataset and who was
given what) and a `labellers/<id>/` area per labeller, holding only that
labeller's items and labels. Labeller areas are lowercased.

**Personal mode** (above): each labeller runs the interface with their own
AWS credentials, so S3 permissions control what they can see. Give each
labeller read and write access to their own area only, and never to `admin/`.
`project.labeller_prefixes()` lists each labeller's location. For example, an
IAM policy statement for `alice`:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:PutObject"],
      "Resource": "arn:aws:s3:::my-bucket/labelling/feedback/labellers/alice/*"
    },
    {
      "Effect": "Allow",
      "Action": "s3:ListBucket",
      "Resource": "arn:aws:s3:::my-bucket",
      "Condition": {
        "StringLike": {"s3:prefix": "labelling/feedback/labellers/alice/*"}
      }
    }
  ]
}
```

**Hosted mode**: one shared server, behind an authenticating proxy, serves
every labeller. Identity is taken only from a request header that the proxy
sets, matched case-insensitively against the labeller IDs (use email
addresses as IDs). URL parameters cannot change it.

```bash
python -m laurium.labelling s3://my-bucket/labelling/feedback \
    --identity-header X-Auth-Request-Email --host 0.0.0.0 --port 8080 --headless
```

Only use hosted mode behind a proxy that authenticates every request and
overwrites the identity header, so users cannot set it themselves. Requests
without the header are refused.

## Notebooks

The [`notebooks/` directory](
https://github.com/moj-analytical-services/laurium/tree/main/notebooks)
contains a combination of [Jupyter](https://jupyter.org/) and [marimo](
https://marimo.io/) notebooks for exploring Laurium. We recommend starting
with the Jupyter notebooks, especially if unfamiliar with marimo.

To run one of the marimo notebooks:

1. Clone the Laurium repo
2. Sync dependencies with [uv](https://docs.astral.sh/uv/) (`uv sync`)
3. Run the notebook of your choosing with the command

   ```bash
   uv run marimo run notebooks/[name of notebook].py
   ```
4. (**For more advanced users**) To get a deeper look at the code, you can
   open the notebook in "edit" mode, which allows you to view the code
   being run alongside the notebook itself.

   ```bash
   uv run marimo edit notebooks/[name of notebook].py
   ```

For more information about using marimo, check out [their documentation](
https://docs.marimo.io/getting_started/).

### Prompt engineering notebook

The [prompt engineering notebook](
https://github.com/moj-analytical-services/laurium/blob/main/notebooks/prompt_engineering.py)
provides a walkthrough of using Laurium's decoder-only methods to extract
custom information from [the Rotten Tomatoes dataset of movie reviews](
https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes).
Starting from configuring the LLM, the notebook steps through writing a prompt,
defining output fields and evaluating the results on this labelled dataset.

### Fine-tuning notebook

The [fine-tuning notebook](
https://github.com/moj-analytical-services/laurium/blob/main/notebooks/fine_tuner_howto.py)
illustrates a couple of different ways of fine-tuning transformer models using
Laurium's encoder-only methods. This notebook is best run in marimo's edit
mode, allowing the user to view both the code and the output at the same time.

### Labelling demo notebook

The [labelling demo notebook](
https://github.com/moj-analytical-services/laurium/blob/main/notebooks/marimo/labelling_demo.py)
walks through [human labelling](#human-labelling) with fictional data. It
creates a demo project, optionally with simulated labels, shows the command
each labeller uses to open the labelling interface, and then shows progress,
the combined labels, inter-rater agreement and a comparison with the demo's
reference labels. It needs the `labelling` or `notebooks` extra:

```bash
uv run marimo run notebooks/marimo/labelling_demo.py
```

## Supported Models

### Ollama (Local)
Use any model available in Ollama.

### AWS Bedrock (Cloud)
Supported Bedrock models:
- `claude-3-sonnet` - Best for complex extraction tasks
- `claude-3-haiku` - Faster, cost-effective option

## Modules Reference

| Module | Sub-module | Description |
|--------|------------|-------------|
| **decoder_models** | `llm` | Create and manage LLM instances from Ollama and AWS Bedrock |
| | `prompts` | Create and manage prompt templates with optional few-shot examples |
| | `extract` | Efficient batch processing of text using LLMs |
| | `pydantic_models` | Dynamic Pydantic models for structured LLM output |
| **components** | `extract_context` | Extract keyword mentions with configurable context windows |
| | `evaluate` | Compute evaluation metrics for model predictions |
| | `load` | Load and chunk data from various sources (CSV, SQL, etc.) |
| **encoder_models** | `nli` | Natural Language Inference models for text analysis |
| | `fine_tune` | Fine-tune transformer models for custom tasks |
| | `setfit` | SetFit architecture for few-shot classification |
| **labelling** | `project` | Create labelling projects and collect labels, consolidated results and agreement |
| | `app` | Browser interface for human labelling (`python -m laurium.labelling`) |

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Why 'Laurium'

[Laurium](https://en.wikipedia.org/wiki/Lavrio) was an ancient Greek mine,
famed for its rich silver veins that fueled the rise of Athens as a
Mediterranean powerhouse.

Just as Laurium’s silver generated immense wealth for ancient Athens, so modern
text mining (based on LLMs) holds the potential to unlock huge untapped value
from unstructured information.

## Package Versioning
We are using [semantic versioning](https://semver.org/) for the Laurium
package.

## Contact Us
Please reach out to the AI for Linked Data team at AI_for_linked_data@justice.gov.uk
or bold@justice.gov.uk.
