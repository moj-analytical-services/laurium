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
- All advanced ML features (excluding spaCy model - see Step 2 above)

#### Installation Quick Reference

| Use Case | Installation Steps |
|----------|-------------------|
| **LLM text extraction (most users)** | `uv add laurium` |
| **Human labelling app** | `uv add 'laurium[labelling]'` |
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

## Human labelling

Laurium includes a simple app for people to label your data by hand, using
the same Schema you give the LLM. Use the labels to check the LLM's output or
to train encoder models. Install it with the `labelling` extra:

```bash
uv add 'laurium[labelling]'
```

First, split the Records between your Labellers. Every Labeller labels a
shared Overlap Subset so you can measure how well they agree. The project
location can be a local directory or an `s3://` prefix.

```python
from typing import Literal

from laurium.labelling import create_assignments

schema = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "action_required": bool,
}
descriptions = {
    "sentiment": "Overall sentiment of the feedback",
    "action_required": "Whether the feedback needs a follow-up",
}

data = create_assignments(
    df,
    schema,
    descriptions,
    labellers=["alice", "bob"],
    location="s3://my-bucket/feedback-labelling",
    text_column="text",
    id_column="feedback_id",  # optional: random IDs are generated if omitted
    context_columns=["product"],  # optional: extra columns to show
    guidelines="Label **negative** if any complaint is made.",  # optional
    overlap=0.2,  # 20% of Records are labelled by everyone
    seed=42,
)
```

Each Labeller then opens their own Assignment in the browser. Responses are
saved as they go, so Labellers can stop, resume and change earlier
Responses. A Record can be skipped, with an optional reason, if it can't be
labelled.

```python
from laurium.labelling import launch

launch("s3://my-bucket/feedback-labelling", "alice")
```

The app doesn't show the LLM's predictions, so labels aren't biased by them;
don't add predictions to `context_columns`. At any point, combine the labels
done so far:

```python
from laurium.labelling import merge_assignments

merged = merge_assignments("s3://my-bucket/feedback-labelling")
merged.progress  # labelled, skipped and remaining Records per Labeller
merged.labels  # one row per Labeller per Record
merged.agreement()  # kappa and raw agreement per Field on the Overlap Subset
merged.to_wide(on_overlap="exclude")  # one row per Record, ready to join to df
```

Supported Field types are `Literal[...]`, `bool`, `str`, `int` and `float`
(optionally bounded, e.g. `Annotated[int, Field(ge=1, le=5)]`),
`list[Literal[...]]` for multi-select Fields, and `Optional` versions of any
of these. Every Field must be answered unless it is `Optional`; a required
multi-select Field needs at least one option, so add an option such as
`"none"` if that's a valid value. `agreement()` gives Cohen's kappa (two
Labellers) or Fleiss' kappa (three or more) for `Literal`, `bool` and `int`
Fields, and raw agreement for all Fields.

The app has no login of its own: anyone with access to the project location
can read and change every Assignment, so control access with your storage
permissions. See [ADR 0001](docs/adr/0001-local-file-based-labelling-first.md)
for why.

### Try it with demo data

To try the app on invented customer feedback, run:

```bash
python -m laurium.labelling.demo
```

This creates a project for alice, bob and carol, fills in Simulated Responses
for bob (all his Records) and carol (most of hers), and opens the app as
alice. It prints the project location; pass `--location` to choose it, and
run the command again with the same location to carry on where you left off.

To build your own demo, use the demo data with the rest of the API:

```python
from laurium.labelling import create_assignments, merge_assignments
from laurium.labelling.demo import (
    DEMO_DESCRIPTIONS,
    DEMO_GUIDELINES,
    DEMO_SCHEMA,
    load_demo_records,
    simulate_responses,
)

create_assignments(
    load_demo_records(),  # columns: feedback_id, text, channel
    DEMO_SCHEMA,
    DEMO_DESCRIPTIONS,
    labellers=["alice", "bob"],
    location="demo-labelling",
    text_column="text",
    id_column="feedback_id",
    context_columns=["channel"],
    guidelines=DEMO_GUIDELINES,
    overlap=0.25,
    seed=0,
)
simulate_responses("demo-labelling", ["bob"], completion=0.6, seed=0)
merge_assignments("demo-labelling").progress
```

Simulated Responses mostly match what the demo author intended, with
occasional disagreement. Simulated Labellers do the Overlap Subset first, so
once alice has labelled her share of it, `agreement()` has Records to compare
even for Labellers who are only part way through.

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
| **labelling** | `assignments` | Split Records between Labellers and record their Responses |
| | `launch` | Open the labelling app for one Labeller's Assignment |
| | `results` | Merge Responses, track progress and measure agreement |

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
