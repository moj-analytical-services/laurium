import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    from laurium.labelling import open_project
    from laurium.labelling.demo import (
        DEFAULT_DISAGREEMENT,
        DEFAULT_LABELLERS,
        DEFAULT_OVERLAP,
        available_datasets,
        compare_to_reference,
        create_demo_project,
        launch_command,
    )
    from laurium.labelling.errors import LabellingError

    return (
        DEFAULT_DISAGREEMENT,
        DEFAULT_LABELLERS,
        DEFAULT_OVERLAP,
        LabellingError,
        available_datasets,
        compare_to_reference,
        create_demo_project,
        launch_command,
        mo,
        open_project,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # 🏷️ Human labelling demo

    This notebook walks through Laurium's human-labelling workflow using
    **fictional** data, so there is nothing to prepare and no real or
    personal data involved.

    1. **Create** a demo labelling project: choose a dataset, the labellers
       and how much of the data everyone should label.
    2. **Label**: each labeller opens the labelling interface with the
       command shown below.
    3. **Review**: see progress, the combined labels, how much the
       labellers agree, and how the labels compare with the demo's
       reference answers.

    Two datasets are available:

    - **tickets**: customer support messages labelled for `sentiment`,
      `urgency` (1 to 5), `department` and `action_required`, with the
      message `channel` shown as context.
    - **reviews**: product reviews labelled `ai_label` 1 (positive) or
      0 (negative).

    Set **simulated labels** above 0 to pre-label some of each labeller's
    items, with a few deliberate disagreements, so the results have
    something to show straight away.
    """)
    return


@app.cell
def _(
    DEFAULT_DISAGREEMENT,
    DEFAULT_LABELLERS,
    DEFAULT_OVERLAP,
    available_datasets,
    mo,
):
    settings = (
        mo.md("""
        ## 1. Create a demo project

        {dataset}

        {labellers}

        {overlap}

        {simulate}

        {disagreement}

        {location}

        {overwrite}
        """)
        .batch(
            dataset=mo.ui.dropdown(
                options=available_datasets(),
                value="tickets",
                label="Dataset",
            ),
            labellers=mo.ui.text(
                value=", ".join(DEFAULT_LABELLERS),
                label="Labellers (comma-separated IDs)",
                full_width=True,
            ),
            overlap=mo.ui.slider(
                0,
                1,
                step=0.05,
                value=DEFAULT_OVERLAP,
                label="Share of items labelled by everyone",
                show_value=True,
            ),
            simulate=mo.ui.slider(
                0,
                1,
                step=0.05,
                value=0.5,
                label="Simulated labels (share of each labeller's items)",
                show_value=True,
            ),
            disagreement=mo.ui.slider(
                0,
                1,
                step=0.05,
                value=DEFAULT_DISAGREEMENT,
                label="Simulated disagreement rate",
                show_value=True,
            ),
            location=mo.ui.text(
                value="labelling-demo",
                label="Project folder",
                full_width=True,
            ),
            overwrite=mo.ui.checkbox(
                label="Replace an existing project in this folder"
            ),
        )
        .form(submit_button_label="Create demo project")
    )
    settings
    return (settings,)


@app.cell
def _(LabellingError, create_demo_project, mo, settings):
    mo.stop(
        settings.value is None,
        mo.md(
            "*Choose your settings above and press **Create demo project**.*"
        ),
    )
    config = dict(settings.value)
    config["labellers"] = [
        name.strip() for name in config["labellers"].split(",") if name.strip()
    ]
    try:
        project = create_demo_project(
            config["location"],
            dataset=config["dataset"],
            labellers=config["labellers"],
            overlap_fraction=config["overlap"],
            simulate_fraction=config["simulate"],
            disagreement=config["disagreement"],
            overwrite=config["overwrite"],
        )
        _message = mo.callout(
            mo.md(f"Created a **{config['dataset']}** demo project."),
            kind="success",
        )
    except (LabellingError, ValueError) as exc:
        project = None
        _message = mo.callout(
            mo.md(f"**The project could not be created.** {exc}"),
            kind="danger",
        )
    _message
    return config, project


@app.cell
def _(config, launch_command, mo, project):
    mo.stop(project is None)
    _commands = "\n".join(
        launch_command(config["location"], labeller)
        for labeller in project.labellers
    )
    mo.vstack(
        [
            mo.md("### Items per labeller"),
            mo.ui.table(project.summary(), selection=None),
            mo.md(
                "## 2. Label\n\n"
                "Each labeller runs their command in a terminal, from the "
                "folder this notebook was started in. The interface opens "
                "in their browser and saves labels as they go.\n\n"
                f"```bash\n{_commands}\n```"
            ),
        ]
    )
    return


@app.cell
def _(mo, project):
    mo.stop(project is None)
    refresh = mo.ui.run_button(label="Refresh results")
    mo.vstack(
        [
            mo.md(
                "## 3. Review results\n\n"
                "Press **Refresh results** after labelling to include the "
                "latest labels."
            ),
            refresh,
        ]
    )
    return (refresh,)


@app.cell
def _(compare_to_reference, config, mo, open_project, project, refresh):
    mo.stop(project is None)
    refresh.value
    current = open_project(config["location"])
    progress = current.progress()
    consolidated = current.consolidated()
    agreement = current.agreement()
    comparison = compare_to_reference(current, config["dataset"])
    mo.vstack(
        [
            mo.md(
                "### Progress\nItems assigned to and labelled by each labeller."
            ),
            mo.ui.table(progress, selection=None),
            mo.md(
                "### Combined labels\nOne row per labelled item. Where "
                "several people labelled an item the most common answer is "
                "used; ties are left blank."
            ),
            mo.ui.table(consolidated, selection=None),
            mo.md(
                "### Agreement\nHow often labellers agreed on the items "
                "everyone labelled, with Cohen's or Fleiss' kappa."
            ),
            mo.ui.table(agreement, selection=None),
            mo.md(
                "### Compared with the reference labels\nThe share of "
                "combined labels that match the demo's intended answers."
            ),
            mo.ui.table(comparison, selection=None),
        ]
    )
    return agreement, comparison, consolidated, progress


if __name__ == "__main__":
    app.run()
