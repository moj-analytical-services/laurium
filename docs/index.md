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
- The human labelling app (Streamlit)
- All advanced ML features (excluding spaCy model - see Step 2 above)

#### Installation Quick Reference

| Use Case | Installation Steps |
|----------|-------------------|
| **LLM text extraction (most users)** | `uv add laurium` |
| **Advanced features (spaCy + fine-tuning + notebooks)** | 1. `uv add laurium[all]`<br>2. Install spaCy model manually (see Step 2 above) |
| **Human labelling app** | `uv add "laurium[labelling]"` |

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

Laurium includes a small web app for labelling texts by hand. It uses the
same `schema` and `descriptions` as LLM extraction. Human labels can then be
compared with LLM labels, or used to check how much people agree with each
other.

Install the labelling tools with the `labelling` extra:

```bash
uv add "laurium[labelling]"
```

The labelling form supports these field types: `Literal[...]`, `bool`, `str`,
`int` and `float`. Each labeller can also choose "Unsure / skip" and add a
note.

### Try the demo

To try the app with made-up data, run:

```bash
laurium-label --demo
```

This creates a demo project in `./laurium-labelling-demo` (the first time
only) and opens the app as `demo_user`. The demo has 40 short customer
feedback texts. Three simulated labellers (`labeller_a`, `labeller_b` and
`labeller_c`) have already labelled their texts, so you can also try
combining labels and measuring agreement before you label anything. To
open the app as one of them, run:

```bash
laurium-label --demo --labeller labeller_a
```

The app prints a local address, for example `http://localhost:8501`. Open
it in your browser.

In Python, use `laurium.labelling.demo.create_demo_project` to make the same
project, and `laurium.labelling.demo.load_demo_data` to load the texts with
their reference labels. The [`examples/labelling/` folder](
https://github.com/moj-analytical-services/laurium/tree/main/examples/labelling)
has the same data as CSV files, and the [human labelling notebook](
#human-labelling-notebook) shows the full flow.

### 1. Create a labelling project

The project owner creates a project folder. This can be a local folder or an
Amazon S3 path. Laurium shares out the texts between the labellers.

```python
from typing import Literal

import pandas as pd

from laurium.labelling.storage import create_labelling_project

data = pd.DataFrame(
    {
        "ref": ["f1", "f2", "f3", "f4"],
        "text": [
            "The login system crashed and I lost all my work!",
            "Really appreciate the new dark mode feature",
            "Can we get a mobile app version soon?",
            "Billing charged me twice this month, need help",
        ],
        "channel": ["web", "app", "web", "phone"],
    }
)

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

create_labelling_project(
    data=data,
    schema=schema,
    descriptions=descriptions,
    labellers=["username-one", "username-two"],
    project_path="s3://my-bucket/labelling/feedback/",
    text_column="text",
    id_column="ref",
    context_columns=["channel"],
    overlap_fraction=0.5,
    seed=0,
)
```

- `labellers` are Analytical Platform usernames.
- `overlap_fraction=0.5` means that half of the texts are assigned to
  *every* labeller. You can use these texts to measure agreement between
  labellers. The number of shared texts is rounded to the nearest whole
  number, so with only a few texts a small fraction can give no shared
  texts. The other texts are shared out at random, so each labeller gets
  about the same number. The `seed` makes this repeatable.
- Integer ids must fit in a 64-bit signed integer. Use strings for larger
  ids.
- `context_columns` are shown to the labeller next to the text, but are not
  labelled.
- Laurium will not overwrite an existing project.

The project folder has this layout:

```
config.json                     # schema and project settings
assignments/<labeller>.parquet  # the texts for each labeller
labels/<labeller>.parquet       # the labels saved by each labeller
```

Each label file starts empty. So a labeller only needs permission to read
the config and their own assignment, and to read and write their own label
file. They do not need permission to list the folder.

Field names must not be `id`, `labeller`, `skipped`, `note`, `labelled_at`
or `n_labels`, because Laurium uses these names for its own columns.

### 2. Label the texts

Each labeller runs the app in their own Analytical Platform environment:

```bash
laurium-label s3://my-bucket/labelling/feedback/
```

The app finds the labeller from their AWS identity. On the Analytical
Platform this is the role `alpha_user_<username>`. A labeller can only open
the texts assigned to their username. The app saves after each label, so a
labeller can stop and continue later. They can also go back and change
earlier labels.

**Who can open the app.** The app labels as the person who started it. So
by default it only accepts connections from the same computer
(`--server.address 127.0.0.1`), and it does not try to open a browser
(`--server.headless true`). Do not change `--server.address` unless you
are sure that only you can reach the app.

**Access to data.** Laurium does not control who can read the project
folder. Access is controlled by the S3 bucket permissions. Only give access
to people who are allowed to see the texts. Laurium does not write texts or
labels to logs.

**Local projects.** For a project in a local folder, you can give the
labeller name by hand. Put `--labeller` before the project path:

```bash
laurium-label --labeller username-one ./my-local-project
```

This is not allowed for a project in S3. There, the labeller always comes
from the AWS identity.

### 3. Combine labels and measure agreement

```python
from laurium.labelling.results import (
    agreement_report,
    combine_labels,
    load_labels,
)
from laurium.labelling.storage import load_config

project = "s3://my-bucket/labelling/feedback/"
config = load_config(project)

labels = load_labels(project)  # one row per text and labeller
combined = combine_labels(labels, config.fields)  # one row per text
agreement = agreement_report(project)
```

- `combine_labels` uses a majority vote for each field. If two values are
  equally common, the result is a missing value. Skipped labels are not used.
  The `n_labels` column gives the number of labellers who did not skip.
- `agreement_report` gives, for each field and each pair of labellers, the
  number of shared texts, the percent agreement, and Cohen's kappa. Cohen's
  kappa measures agreement after allowing for agreement by chance. It is only
  given for `Literal` and `bool` fields.

To join the combined labels to the original texts, merge on the id column:

```python
result = data.merge(combined, left_on="ref", right_on="id")
```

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

### Human labelling notebook

The [human labelling notebook](
https://github.com/moj-analytical-services/laurium/blob/main/notebooks/marimo/human_labelling.py)
uses the made-up demo data to show the human labelling tools. It creates a
demo project, combines the simulated labels, measures agreement between
labellers, and compares the combined labels with reference labels. It does
not need AWS or an LLM.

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
| **labelling** | `storage` | Create labelling projects and read or write labels (local or S3) |
| | `results` | Combine human labels and measure agreement between labellers |
| | `app` | Web app for labelling texts by hand (`laurium-label`) |
| | `demo` | Made-up demo texts and a demo project with simulated labels |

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
