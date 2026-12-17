"""marimo app in which a Labeller works through their Assignment.

Start it with :func:`laurium.labelling.launch`, which passes the location
and Labeller to this app in environment variables.
"""

import marimo

__generated_with = "0.26.1"

app = marimo.App(width="medium", app_title="Laurium labelling")


@app.cell
def _():
    import marimo as mo

    from laurium.labelling import LabelValidationError, open_assignment
    from laurium.labelling._widgets import (
        MISSING,
        field_input,
        record_view,
        to_value,
    )

    return (
        LabelValidationError,
        MISSING,
        field_input,
        mo,
        open_assignment,
        record_view,
        to_value,
    )


@app.cell
def _(mo, open_assignment):
    import os

    from laurium.labelling.launch import LABELLER_VARIABLE, LOCATION_VARIABLE

    _location = os.environ.get(LOCATION_VARIABLE)
    _labeller = os.environ.get(LABELLER_VARIABLE)
    mo.stop(
        not (_location and _labeller),
        mo.callout(
            mo.md(
                "Start this app with "
                "`laurium.labelling.launch(location, labeller)`."
            ),
            kind="danger",
        ),
    )
    assignment = open_assignment(_location, _labeller)
    return (assignment,)


@app.cell
def _(assignment, mo):
    _first = assignment.next_unlabelled()
    get_index, set_index = mo.state(
        assignment.records.index(_first) if _first else 0,
        allow_self_loops=True,
    )
    get_version, set_version = mo.state(0, allow_self_loops=True)
    get_message, set_message = mo.state(None, allow_self_loops=True)
    return (
        get_index,
        get_message,
        get_version,
        set_index,
        set_message,
        set_version,
    )


@app.cell
def _(assignment, get_version, mo):
    get_version()
    _total = len(assignment.records)
    _done = sum(
        assignment.response(r.id) is not None for r in assignment.records
    )
    _parts = [
        mo.md(f"# Labelling as **{assignment.labeller}**"),
        mo.md(
            f"**{_done} of {_total}** Records done."
            + (" All done, thank you!" if _done == _total else "")
        ),
    ]
    if assignment.guidelines:
        _parts.append(
            mo.accordion({"Guidelines": mo.md(assignment.guidelines)})
        )
    mo.vstack(_parts)
    return


@app.cell
def _(get_message, mo):
    _message = get_message()
    mo.callout(mo.md(_message[1]), kind=_message[0]) if _message else None
    return


@app.cell
def _(
    LabelValidationError,
    MISSING,
    assignment,
    field_input,
    get_index,
    get_version,
    mo,
    record_view,
    set_index,
    set_message,
    set_version,
    to_value,
):
    get_version()
    _index = get_index()
    _record = assignment.records[_index]
    _response = assignment.response(_record.id)
    _saved = (
        _response.values
        if _response is not None and not _response.skipped
        else {}
    )

    def _advance():
        _next = assignment.next_unlabelled()
        if _next is not None:
            set_index(assignment.records.index(_next))
        set_version(lambda v: v + 1)

    def _on_label(raw):
        if raw is None:
            return
        _values = {f.name: to_value(f, raw[f.name]) for f in assignment.fields}
        try:
            assignment.submit(_record.id, _values)
        except LabelValidationError as e:
            set_message(("danger", str(e)))
            return
        set_message(("success", f"Saved Record `{_record.id}`."))
        _advance()

    def _on_skip(raw):
        if raw is None:
            return
        assignment.skip(_record.id, reason=raw.strip() or None)
        set_message(("warn", f"Skipped Record `{_record.id}`."))
        _advance()

    _label_form = mo.ui.dictionary(
        {
            f.name: field_input(f, _saved.get(f.name, MISSING))
            for f in assignment.fields
        }
    ).form(submit_button_label="Save label", on_change=_on_label)
    _skip_form = mo.ui.text(
        placeholder="Reason (optional)", full_width=True
    ).form(submit_button_label="Skip this Record", on_change=_on_skip)

    if _response is None:
        _status = "Not yet labelled."
    elif _response.skipped:
        _status = "Skipped" + (
            f": {_response.skip_reason}" if _response.skip_reason else "."
        )
    else:
        _status = "Labelled. Saving again replaces the earlier label."

    _nav = mo.hstack(
        [
            mo.ui.button(
                label="Previous",
                disabled=_index == 0,
                on_click=lambda _: set_index(max(get_index() - 1, 0)),
            ),
            mo.ui.button(
                label="Next",
                disabled=_index == len(assignment.records) - 1,
                on_click=lambda _: set_index(
                    min(get_index() + 1, len(assignment.records) - 1)
                ),
            ),
        ],
        justify="start",
    )

    mo.vstack(
        [
            mo.md(
                f"### Record {_index + 1} of {len(assignment.records)}"
                f" &nbsp; <small>`{_record.id}`</small>"
            ),
            mo.md(f"_{_status}_"),
            record_view(_record),
            _label_form,
            mo.accordion({"Can't label this Record?": _skip_form}),
            _nav,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
