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
| **Human labelling app** | `uv add laurium[labelling]` |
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

Laurium includes a simple web app for people to label data by hand, using the
same schema you give the LLM. Human labels can be used to evaluate LLM
output, or as training data. Install it with the `labelling` extra:

```bash
uv add "laurium[labelling]"   # or: pip install "laurium[labelling]"
```

### Try it with demo data

To see how it works before using your own data, create a demo project of 200
pieces of made-up customer feedback:

```bash
python -m laurium.labelling.demo --root labelling-demo
laurium-label --project labelling-demo --labeller carol
```

The demo splits the feedback between three labellers (`alice`, `bob` and
`carol`) and fills in labels as if they had done some of the work. Labels on
shared items sometimes disagree, so there's something for
`agreement_report()` to measure, and `carol` is part-way through, so there's
still some labelling left to do in the app. Use `--no-simulate` to start with
no labels, or `--help` for other options.

### Create a labelling project

A project splits your data between labellers. Set `overlap_fraction` to have a
share of items labelled by *everyone* (e.g. `0.1` for 10%), so you can measure
how consistently people label (inter-rater reliability). The rest of the items
are divided evenly so each is labelled once.

```python
from typing import Literal

import pandas as pd

from laurium.labelling import LabellingProject

schema = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}
descriptions = {
    "sentiment": "Customer's emotional tone",
    "urgency": "How quickly this needs attention (1=low, 5=urgent)",
    "department": "Which department should handle this",
    "action_required": "Whether immediate action is needed",
}

project = LabellingProject.create(
    root="s3://my-bucket/labelling/feedback",  # or a local directory
    data=feedback_data,
    text_column="text",
    schema=schema,
    descriptions=descriptions,
    labellers=["alice", "bob", "carol"],
    overlap_fraction=0.1,
    seed=42,
    instructions="Read each piece of feedback and fill in every field.",
)
```

Supported field types are `Literal[...]` (choose one), `bool` (yes/no),
`list[Literal[...]]` (choose any), `str` (free text), and `int` / `float`
(numbers). Wrap a type in `Optional[...]` (or `... | None`) to let labellers
leave it blank. For `list[...]` fields, choosing nothing is always a valid
answer ("none apply"), so `Optional` makes no difference to them. Use
`id_column` to identify items by a column rather than the
DataFrame index, and `display_columns` to show extra context alongside the
text.

### Label the data

Each labeller opens the app in their browser by running:

```bash
laurium-label --project s3://my-bucket/labelling/feedback --labeller alice
```

The app shows one item at a time, with a form generated from the schema.
Labellers can save, skip (with a comment) and go back to edit earlier
items, and the app picks up where they left off. Labels are saved
straight away.

The app runs on the labeller's own machine and only accepts connections from
it (`localhost`). It isn't designed to be shared over a network: there is no
login, and anyone who can reach the app can label as that person.

### Keep data secure

Projects are stored as plain files, so access is controlled by your storage
permissions:

```
<root>/project.json                  # schema and settings (no data)
<root>/items.csv                     # all items       - project owner only
<root>/assignment.csv                # who labels what - project owner only
<root>/labellers/<name>/items.csv    # only the items assigned to <name>
<root>/labellers/<name>/labels.csv   # <name>'s labels
```

Each labeller only needs **read** access to `project.json` and
**read/write** access to `labellers/<their name>/`. Their folder holds only
the item IDs, text and `display_columns` assigned to them, so no other
columns are shared. On S3, grant each labeller's IAM role access to its own
prefix and nothing else. On a shared filesystem, use group permissions or
default ACLs on each folder in the same way: new files get your usual
permissions and saving keeps a file's existing permissions. Projects can't be
overwritten, so pick a new `root` to start again.

### Combine labels and measure agreement

```python
project = LabellingProject.load("s3://my-bucket/labelling/feedback")

project.progress()  # items assigned / labelled / skipped per person
project.agreement_report()  # % agreement, Fleiss' and Cohen's kappa per field
labels = project.export()  # one row per item; majority vote where shared
all_labels = project.export(long=True)  # every individual label
```

`export` keeps the schema's column names. Rename them with `column_map`, e.g.
`project.export(column_map={"ai_label": "human_label"})`, to compare against
LLM output. When labellers disagree and there's no majority, the field is left
empty and `agreed` is `False`; for `list[...]` fields, only options chosen by
a majority are kept. `n_assigned` and `n_labels` show how many labellers were
given each item and how many have labelled it, so use
`labels[labels.n_labels == labels.n_assigned]` to keep only items everyone
has finished.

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
| **labelling** | `project` | Create human labelling projects, split items between labellers and export labels |
| | `schema` | Turn Laurium schemas into labelling form fields |
| | `agreement` | Inter-rater reliability metrics and majority-vote consensus |
| | `app` | Streamlit app for labelling (`laurium-label`) |
| | `demo` | Demo project of synthetic customer feedback |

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
