# Human labelling

Laurium's labelling tools let people label a sample of free-text records
against the same schema used for LLM extraction. Use the labels as a gold
standard to evaluate model output, or as training data for fine-tuning.

There are two roles:

- **Coordinator** – an analyst who sets up the project in Python, gives
  labellers access, and collects the results.
- **Labeller** – anyone who reads records and chooses answers in a simple web
  page. Labellers do not need to write code.

The app runs inside each labeller's own Analytical Platform (AP) JupyterLab
and uses their existing AP sign-in; it has no separate login. A hosted
version that labellers open without JupyterLab is planned as future work.

## Try it with demo data

Laurium includes 200 customer-feedback records for trying the tools without
your own data. They are **entirely synthetic**: written for Laurium about a
made-up organisation's online service, with no real people, contact details,
addresses or references. They work offline and are the same every time.

```python
from laurium.labelling import create_demo_project, load_demo

data, schema, descriptions = load_demo()  # records, schema and descriptions
small = load_demo(20).data  # the same 20 records every time

demo = create_demo_project("labelling-demo-prefilled")
demo.progress()
```

`load_demo()` returns the records (`feedback_id`, `text`, `channel`,
`received_on`) with the schema and descriptions used below, ready to pass to
`LabellingProject.create`.

`create_demo_project(location)` does that in one step and pre-fills labels
from three fictional labellers, `alice`, `bob` and `carol`. Their labels
include agreements, disagreements, flagged records with comments and
unfinished work, so progress, consensus and agreement all have something to
show. The labels are illustrative, not reference answers. Pass
`prefill=False` for an empty project, or your own `labellers` (only `alice`,
`bob` and `carol` are pre-filled). It never overwrites an existing project.

To see the app, run `laurium-label labelling-demo-prefilled --labeller bob`
and open the address it prints: it opens at `bob`'s first unfinished record.

## Coordinator guide

### 1. Install

```bash
pip install "laurium[labelling]"
```

### 2. Create the project

```python
from typing import Literal

from laurium.labelling import LabellingProject, load_demo

data = load_demo().data  # fictional demo records; use your own DataFrame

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
    data,
    schema,
    location="labelling-demo",  # on the AP: "s3://my-bucket/labelling/feedback"
    labellers=["alice", "bob", "carol"],
    descriptions=descriptions,
    id_column="feedback_id",
    overlap=0.1,
    seed=42,
)
```

- `data` needs a text column (`text` by default; change it with
  `text_column=`). Other columns are kept and returned with the results but
  are never shown to labellers.
- `schema` supports `Literal[...]` choices, `bool`, `int`, `float` and `str`
  fields. Use the descriptions to tell labellers what each field means.
- `id_column` names a column of unique record ids. If omitted, ids are
  generated from row positions.
- `labellers` are AP usernames. Labeller ids may contain letters, numbers,
  `.`, `_` and `-`.
- `overlap` is the share of records that **every** labeller labels, used to
  measure agreement. The remaining records are shared out evenly so each is
  labelled once. The same `seed` always gives the same assignments.
- `location` is an S3 prefix you can read and write, or a local folder for
  trying things out.

Labels are saved to the project location the moment a labeller presses
*Save*. The project location should only be used for one project.

### 3. Give labellers access

Each labeller can only see their own records. `project.access_paths()`
returns the path to grant each labeller, for example:

```text
{"alice": "s3://my-bucket/labelling/feedback/labellers/alice", ...}
```

In AP Control Panel, give each labeller read/write access to the bucket with
*Paths* restricted to their path (without the `s3://my-bucket/` part).
Do not give labellers access to the whole project location: the top-level
files contain every record and assignment.

Then send each labeller the [labeller guide](#labeller-guide) and the project
location.

### 4. Track progress

```python
project = LabellingProject.open("labelling-demo")  # or the s3:// location
project.progress()
```

returns `assigned`, `labelled`, `flagged` and `remaining` counts per
labeller. You can check at any time while labelling is under way.

### 5. Collect the results

```python
labels = project.collect()
```

returns one row per labeller per assigned record with `record_id`, `text`,
`labeller_id`, `is_overlap`, `status` (`unlabelled`, `labelled` or
`flagged`), one column per schema field (empty unless labelled), `comment`,
`saved_at` and any extra columns from your input data. Field values keep
their original types, so `urgency` is an integer column.

```python
consensus = project.consensus()
```

returns one row per record. For each field, `<field>__agreement` is:

- `single` – exactly one labeller gave an answer (flagged answers ignored);
- `agreed` – two or more answers, all the same;
- `disagreed` – two or more answers that differ (the field value is empty);
- `missing` – no answer yet.

Records that labellers flagged are worth reviewing: read their comments in
`labels.query("status == 'flagged'")`.

### 6. Measure agreement

```python
project.agreement()
```

returns one row per field, computed on the overlap records only:

- `percent_agreement` – average share of labeller pairs that gave the same
  answer, over records with two or more answers (`n_records_pairwise`);
- `kappa` – Cohen's kappa for two labellers or Fleiss' kappa for three or
  more (`statistic`), over records answered by every labeller
  (`n_records_kappa`). Kappa adjusts for agreement expected by chance;
- `note` – explains any statistic that cannot be computed, for example when
  there is no overlap or every answer is the same.

Flagged and unlabelled answers are treated as missing.

## Labeller guide

You have been asked to read some short pieces of text and answer a few
questions about each one. You do not need to write any code.

### Start the app

1. Open your Analytical Platform **JupyterLab**.
2. Open a **Terminal** (File → New → Terminal).
3. Type the command your coordinator gave you and press Enter. It looks like:

   ```bash
   laurium-label s3://my-bucket/labelling/feedback
   ```

   If it says the command is not found, run
   `pip install "laurium[labelling]"` first.

4. In a new browser tab, open the address it prints, which looks like
   `https://<your-username>-jupyter-lab-tunnel.tools.analytical-platform.service.justice.gov.uk`.

Keep the terminal open while you work.

### Label records

- The top of the page shows how many records you have done, for example
  **12 of 40**.
- Read the text, then answer every question. Each question explains what it
  means.
- Press **Save & next** to save and move on. It only becomes available once
  every question is answered.
- If you are unsure or a record cannot be labelled, add a comment and press
  **Flag as unsure / unlabellable**.
- Use **Previous**, **Next** and **Go to record** to go back and change an
  answer, then press **Save & next** again.
- **Next unlabelled** jumps to the next record you have not done.

Your answers are saved straight away. When you have finished every record
you will see **All records done – thank you!**

### Stop and resume

Close the browser tab and press `Ctrl+C` in the terminal. To carry on later,
run the same command again; the app opens at your first unfinished record.

### If something goes wrong

- *"...ask your coordinator to grant you access"* – you do not have access to
  this project yet. Contact your coordinator.
- *"...is not a labeller in the project"* – your username is not on the
  project. Contact your coordinator.
- *"Could not work out who you are..."* or *"...is not an Analytical
  Platform user role"* – run the command again with
  `--labeller <your-username>` on the end.
- If the page does not open, check the terminal is still running and that
  nothing else is using port 8081. You can pick another port with
  `--port 8082`, but the tunnel address only works for port 8081.
