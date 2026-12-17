# Demo data for human labelling

This folder has made-up data for trying and assessing the Laurium human
labelling tools (`laurium.labelling`). No text comes from a real person.

## Files

- `feedback.csv`: 40 short customer feedback texts.
  - `ref`: a unique id for each text.
  - `text`: the text to label.
  - `channel`: how the feedback arrived (web, app, email or phone). The app
    shows this next to the text as context.
  - `sentiment`, `urgency`, `department`, `action_required`: the
    *reference labels*. These are the labels that each text was written to
    have. Some texts are unclear on purpose, so people can reasonably
    disagree. The reference labels are for demonstration only. They are
    not a gold standard.
- `simulated_labels.csv`: labels from three simulated labellers,
  `labeller_a`, `labeller_b` and `labeller_c`. There is one row for each
  text and labeller. The simulated labellers start from the reference labels
  and make mistakes at random, at about 10%, 20% and 35% of values. They
  also skip some texts. A quarter of the texts are assigned to every
  labeller, so you can measure how much they agree.

The schema for these labels is:

```python
schema = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}
```

## Try the app

Install Laurium with the `labelling` extra, then run:

```bash
laurium-label --demo
```

This creates a demo project in `./laurium-labelling-demo` (the first time
only) and opens the app as `demo_user`. To see the simulated labels of
`labeller_a`, run:

```bash
laurium-label --demo --labeller labeller_a
```

## Use the data in Python

```python
from laurium.labelling.demo import create_demo_project, load_demo_data
from laurium.labelling.results import agreement_report

data = load_demo_data()  # the same data as feedback.csv
create_demo_project("./laurium-labelling-demo")
agreement_report("./laurium-labelling-demo")
```

The notebook `notebooks/marimo/human_labelling.py` shows the full flow.

## Keep these files up to date

The files in this folder are copies. The tests check that they match the
package.

- `feedback.csv` is a copy of `src/laurium/labelling/demo_data/feedback.csv`.
- `simulated_labels.csv` is made by the code in `laurium.labelling.demo`.

If you change the demo data or the simulation, make the files again:

```python
import shutil
import tempfile
from pathlib import Path

from laurium.labelling import demo, results

shutil.copy(demo.DEMO_DATA_FILE, "examples/labelling/feedback.csv")
with tempfile.TemporaryDirectory() as folder:
    demo.create_demo_project(folder + "/demo")
    Path("examples/labelling/simulated_labels.csv").write_text(
        demo.labels_to_csv(results.load_labels(folder + "/demo")),
        encoding="utf-8",
    )
```
