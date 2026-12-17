import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Human labelling with Laurium: a demo

    This notebook shows the Laurium human labelling tools with made-up
    data. You do not need AWS or an LLM to run it.

    It shows how to:

    1. load the demo texts and their *reference labels*;
    2. create a labelling project and share the texts between labellers;
    3. load the labels from several labellers;
    4. combine the labels into one label per text;
    5. measure how much the labellers agree;
    6. compare the combined labels with the reference labels.

    The demo project has four labellers. `labeller_a`, `labeller_b` and
    `labeller_c` already have simulated labels. They make mistakes at
    about 10%, 20% and 35% of values, and they skip some texts.
    `demo_user` has no labels, so you can try the app yourself (see the
    end of this notebook).
    """)


@app.cell
def _():
    import tempfile
    from pathlib import Path

    import pandas as pd

    from laurium.labelling import demo, results, storage

    return Path, demo, pd, results, storage, tempfile


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. The demo data

    There are 40 short customer feedback texts. `channel` is extra context
    that the app shows next to the text. The last four columns are the
    reference labels: the labels that each text was written to have. Some
    texts are unclear on purpose, so people can reasonably disagree.
    """)


@app.cell
def _(demo):
    demo_data = demo.load_demo_data()
    demo_data
    return (demo_data,)


@app.cell(hide_code=True)
def _(demo, mo):
    mo.md(
        f"""
    The schema for the labels is:

    ```python
    {demo.DEMO_SCHEMA}
    ```
    """
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Create the demo project

    `create_demo_project` calls `create_labelling_project` with the demo
    data and then saves the simulated labels. A quarter of the texts
    (`overlap_fraction=0.25`) go to every labeller. The other texts are
    shared out at random.

    Here the project is made in a temporary folder. In real work, the
    project is usually in Amazon S3.
    """)


@app.cell
def _(Path, demo, storage, tempfile):
    project = Path(tempfile.mkdtemp()) / "demo"
    config = demo.create_demo_project(project)
    assignment_sizes = {
        labeller: storage.load_assignment(project, config, labeller)[
            "is_overlap"
        ]
        .value_counts()
        .rename({True: "overlap", False: "own"})
        .to_dict()
        for labeller in config.labellers
    }
    assignment_sizes
    return config, project


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. Load the labels

    `load_labels` gives one row for each text and labeller. Skipped texts
    have `skipped=True` and no field values. `demo_user` has no rows yet.
    """)


@app.cell
def _(project, results):
    labels = results.load_labels(project)
    labels
    return (labels,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 4. Combine the labels

    `combine_labels` gives one row per text. For texts with more than one
    label, it uses a majority vote for each field. If two values are
    equally common, the result is a missing value. `n_labels` is the number
    of labellers who did not skip the text.

    Some texts were given only to `demo_user`. They have no labels yet, so
    they are not in this table.
    """)


@app.cell
def _(config, labels, results):
    combined = results.combine_labels(labels, config.fields)
    combined
    return (combined,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. Agreement between labellers

    `agreement_report` compares each pair of labellers on the texts they
    both labelled. `percent_agreement` is the share of texts with the same
    value. `cohen_kappa` is the agreement after allowing for agreement by
    chance: 1 is perfect agreement, and 0 is no better than chance.

    Pairs with `demo_user` have `n_shared` of 0 until you label some texts.
    """)


@app.cell
def _(project, results):
    agreement = results.agreement_report(project)
    agreement.loc[agreement["n_shared"] > 0].round(2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 6. Compare with the reference labels

    You can compare the combined human labels with other labels in the
    same way. In real work these might be labels from an LLM. Here we use
    the reference labels. `accuracy` is the share of texts where the
    combined label equals the reference label. Texts with no combined label
    are not counted. A text has no combined label if all its labellers
    skipped it, if there is a tie, or if it was given only to `demo_user`,
    who has not labelled anything yet.
    """)


@app.cell
def _(combined, demo, demo_data, pd):
    compared = combined.merge(
        demo_data.rename(columns={"ref": "id"}),
        on="id",
        suffixes=("", "_reference"),
    )
    accuracy = pd.DataFrame(
        [
            {
                "field": field,
                "n_texts": int(compared[field].notna().sum()),
                "accuracy": (
                    compared.loc[compared[field].notna(), field].astype(object)
                    == compared.loc[
                        compared[field].notna(), f"{field}_reference"
                    ].astype(object)
                ).mean(),
            }
            for field in demo.DEMO_SCHEMA
        ]
    )
    accuracy.round(2)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try the labelling app

    Install Laurium with the `labelling` extra, then run this command in a
    terminal:

    ```bash
    laurium-label --demo
    ```

    This creates the same demo project in `./laurium-labelling-demo` (the
    first time only) and opens the app as `demo_user`. Your labels are
    saved after each text. To see the work of a simulated labeller, run:

    ```bash
    laurium-label --demo --labeller labeller_a
    ```

    After you label some texts, load that project with
    `results.load_labels("./laurium-labelling-demo")` to see your labels
    next to the simulated ones.
    """)


if __name__ == "__main__":
    app.run()
