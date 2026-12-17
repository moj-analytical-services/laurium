"""Label text against a Laurium schema, run with marimo.

Start it with ``python -m laurium.labelling LOCATION``.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Laurium labelling")


@app.cell
def _():
    import html
    import logging

    import botocore.exceptions as boto_errors
    import marimo as mo

    from laurium.labelling import store
    from laurium.labelling.identity import platform_username
    from laurium.labelling.storage import open_storage

    logger = logging.getLogger("laurium.labelling.app")
    return (
        boto_errors,
        html,
        logger,
        mo,
        open_storage,
        platform_username,
        store,
    )


@app.cell
def _(mo, open_storage, store):
    location = mo.cli_args().get("location")
    mo.stop(
        not location,
        mo.callout(
            mo.md(
                "Start the app with `python -m laurium.labelling LOCATION`."
            ),
            kind="danger",
        ),
    )
    storage = open_storage(str(location))
    job = store.load_job(storage)
    return job, storage


@app.cell
def _(mo, platform_username):
    platform_name = platform_username()
    name_form = mo.ui.text(label="Your name").form(
        submit_button_label="Start labelling"
    )
    return name_form, platform_name


@app.cell
def _(html, job, mo, name_form, platform_name):
    if platform_name:
        name, identity_source = platform_name, "platform"
    else:
        name, identity_source = (name_form.value or "").strip(), "typed"
    mo.stop(
        not name,
        mo.vstack(
            [
                mo.md(
                    "Your platform username couldn't be found. Type your "
                    "name as the analyst gave it."
                ),
                name_form,
            ]
        ),
    )
    labeller = job.allocation.find_labeller(name)
    _not_found = mo.callout(
        mo.md(
            f"**{html.escape(name)}** isn't a labeller on this job. Ask the "
            "analyst who set it up to add you."
        ),
        kind="warn",
    )
    mo.stop(
        labeller is None,
        _not_found if platform_name else mo.vstack([_not_found, name_form]),
    )
    return identity_source, labeller


@app.cell
def _(job, labeller, mo, storage, store):
    _latest = store.latest_labels(store.read_labels(storage, job, labeller))
    order = store.rows_to_label(job, labeller, _latest)
    mo.stop(not order, mo.md("You have no rows to label in this job."))
    get_latest, set_latest = mo.state(_latest)
    get_row, set_row = mo.state(order[0])
    get_message, set_message = mo.state("")
    return (
        get_latest,
        get_message,
        get_row,
        order,
        set_latest,
        set_message,
        set_row,
    )


@app.cell
def _(mo):
    def make_input(field, value):
        """Return an input that suits the field's kind."""
        label = f"**{field.name}**"
        if field.kind in ("literal", "multi_literal"):
            options = {str(option): option for option in field.options}
            if field.kind == "multi_literal":
                return mo.ui.multiselect(
                    options=options,
                    value=[str(option) for option in value or []],
                    label=label,
                )
            return mo.ui.dropdown(
                options=options,
                value=None if value is None else str(value),
                label=label,
            )
        if field.kind == "bool":
            return mo.ui.checkbox(value=bool(value), label=label)
        if field.kind == "str":
            return mo.ui.text_area(value=value or "", label=label)
        return mo.ui.number(
            value=value,
            step=1 if field.kind == "int" else None,
            label=label,
        )

    return (make_input,)


@app.cell
def _(get_latest, get_row, job, labeller, make_input, mo):
    _saved = get_latest().get((labeller, get_row()))
    _values = _saved.values if _saved else {}
    inputs = mo.ui.dictionary(
        {
            field.name: make_input(field, _values.get(field.name))
            for field in job.fields
        }
    )
    return (inputs,)


@app.cell
def _(
    boto_errors,
    get_latest,
    get_row,
    identity_source,
    inputs,
    job,
    labeller,
    logger,
    mo,
    order,
    set_latest,
    set_message,
    set_row,
    storage,
    store,
):
    def submit(status):
        """Return a click handler that saves the row with a status."""

        def on_click(count):
            row_id = get_row()
            values = {} if status == "skipped" else dict(inputs.value)
            try:
                record = store.save_label(
                    storage,
                    job,
                    labeller,
                    identity_source,
                    row_id,
                    status,
                    values,
                )
            except ValueError as exc:
                logger.warning(f"label not saved row_id={row_id} err={exc}")
                set_message(str(exc))
                return count
            except (
                boto_errors.BotoCoreError,
                boto_errors.ClientError,
                OSError,
            ) as exc:
                error = type(exc).__name__
                logger.warning(f"label not saved row_id={row_id} err={error}")
                set_message(
                    "This label wasn't saved because the labelling location "
                    "couldn't be reached. Check your access and try again."
                )
                return count
            latest = {**get_latest(), (labeller, row_id): record}
            set_latest(latest)
            set_message("")
            next_row = store.next_unlabelled(order, labeller, latest, row_id)
            set_row(next_row or row_id)
            return count + 1

        return on_click

    def move(step):
        """Return a click handler that moves through the rows."""

        def on_click(count):
            set_row(order[(order.index(get_row()) + step) % len(order)])
            set_message("")
            return count + 1

        return on_click

    save_button = mo.ui.button(
        value=0, on_click=submit("labelled"), label="Save", kind="success"
    )
    unsure_button = mo.ui.button(
        value=0, on_click=submit("unsure"), label="Unsure", kind="warn"
    )
    skip_button = mo.ui.button(
        value=0, on_click=submit("skipped"), label="Skip"
    )
    back_button = mo.ui.button(value=0, on_click=move(-1), label="Back")
    next_button = mo.ui.button(value=0, on_click=move(1), label="Next")
    return back_button, next_button, save_button, skip_button, unsure_button


@app.cell
def _(
    back_button,
    get_latest,
    get_message,
    get_row,
    html,
    inputs,
    job,
    labeller,
    mo,
    next_button,
    order,
    save_button,
    skip_button,
    unsure_button,
):
    _latest = get_latest()
    _row_id = get_row()
    _done = sum((labeller, row) in _latest for row in order)
    _saved = _latest.get((labeller, _row_id))
    _progress = f"{_done} of {len(order)} rows done"
    if _done == len(order):
        _progress += ". All your rows are done."
    _message = get_message()
    mo.vstack(
        [
            mo.md(f"Labelling as **{html.escape(labeller)}**. {_progress}"),
            mo.md(
                f"Row {order.index(_row_id) + 1} of {len(order)} "
                f"(ID `{_row_id}`): "
                + (f"saved as {_saved.status}" if _saved else "not labelled")
            ),
            mo.Html(
                '<div style="white-space: pre-wrap; padding: 1em; '
                'border: 1px solid #ccc; border-radius: 4px">'
                f"{html.escape(job.texts[_row_id])}</div>"
            ),
            *[
                mo.vstack(
                    [inputs[field.name], mo.md(html.escape(field.description))]
                )
                for field in job.fields
            ],
            mo.hstack(
                [save_button, unsure_button, skip_button], justify="start"
            ),
            mo.hstack([back_button, next_button], justify="start"),
            mo.callout(mo.md(html.escape(_message)), kind="danger")
            if _message
            else mo.md(""),
        ]
    )
    return


if __name__ == "__main__":
    app.run()
