"""Marimo app that labellers use to label their assigned records.

Launch it with ``laurium-label PROJECT_LOCATION`` (see
:mod:`laurium.labelling.cli`), which runs this file with ``marimo run`` so
labellers only ever see widgets, never code. All reading and writing goes
through :class:`laurium.labelling.session.LabellingSession`. Model
predictions are never shown.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Laurium labelling")

with app.setup:
    import html
    from collections.abc import Sequence
    from typing import Any

    import marimo as mo

    from laurium.labelling import LabellingError
    from laurium.labelling.schema import FieldSpec
    from laurium.labelling.session import LabellingSession

    MAX_RADIO_OPTIONS = 6


@app.function
def widget_kind(field: FieldSpec) -> str:
    """Return the kind of input widget used for a field.

    Parameters
    ----------
    field : FieldSpec
        Field to display.

    Returns
    -------
    str
        ``radio`` for booleans and choices with up to six values,
        ``dropdown`` for larger choices, ``text`` or ``number``.
    """
    if field.kind == "choice":
        n_values = len(field.allowed_values or ())
        return "radio" if n_values <= MAX_RADIO_OPTIONS else "dropdown"
    if field.kind == "boolean":
        return "radio"
    if field.kind == "text":
        return "text"
    return "number"


@app.function
def option_labels(values: Sequence[Any]) -> list[str]:
    """Return a distinct display label for each choice value.

    Parameters
    ----------
    values : sequence
        Allowed values.

    Returns
    -------
    list[str]
        ``str(value)``, or ``repr(value)`` when plain labels would clash
        (for example ``1`` and ``"1"``).
    """
    labels = [str(v) for v in values]
    if len(set(labels)) != len(labels):
        labels = [repr(v) for v in values]
    return labels


@app.function
def make_widget(field: FieldSpec, value: Any = None) -> Any:
    """Create the input widget for a field.

    Parameters
    ----------
    field : FieldSpec
        Field to display.
    value : Any, optional
        Previously saved value to pre-fill; nothing is selected by default.

    Returns
    -------
    marimo UI element
        Radio buttons, dropdown, text area or number input.
    """
    if field.kind == "boolean":
        selected = None if value is None else ("Yes" if value else "No")
        return mo.ui.radio(
            options={"Yes": True, "No": False}, value=selected, inline=True
        )
    if field.kind == "choice":
        values = list(field.allowed_values or ())
        options = dict(zip(option_labels(values), values, strict=True))
        selected = next(
            (
                label
                for label, v in options.items()
                if type(v) is type(value) and v == value
            ),
            None,
        )
        if widget_kind(field) == "radio":
            return mo.ui.radio(options=options, value=selected)
        return mo.ui.dropdown(options=options, value=selected)
    if field.kind == "text":
        return mo.ui.text_area(
            value="" if value is None else str(value), full_width=True
        )
    step = 1 if field.kind == "integer" else None
    return mo.ui.number(value=value, step=step)


@app.function
def read_widget(field: FieldSpec, raw: Any) -> Any:
    """Convert a widget value into a field value.

    Parameters
    ----------
    field : FieldSpec
        Field the widget belongs to.
    raw : Any
        Widget value.

    Returns
    -------
    Any
        The value, or ``None`` when unanswered (including blank text).
    """
    if raw is None:
        return None
    if field.kind == "text":
        return raw if str(raw).strip() else None
    if field.kind == "integer" and isinstance(raw, float) and raw.is_integer():
        return int(raw)
    if field.kind == "number" and not isinstance(raw, bool):
        return float(raw)
    return raw


@app.function
def render_text(text: str) -> str:
    """Return HTML for a record's full text in a scrollable panel.

    Parameters
    ----------
    text : str
        Record text.

    Returns
    -------
    str
        Escaped HTML; ``(no text)`` when the text is empty.
    """
    body = html.escape(text) if text else "<em>(no text)</em>"
    return (
        '<div style="max-height: 45vh; overflow-y: auto; '
        "white-space: pre-wrap; border: 1px solid #ccc; "
        f'border-radius: 6px; padding: 0.75em;">{body}</div>'
    )


@app.cell
def _():
    _args = mo.cli_args()
    _location = _args.get("location")
    _labeller = _args.get("labeller")
    session = None
    _error = None
    try:
        if not _location or not _labeller:
            raise LabellingError(
                "Start this app with the laurium-label command."
            )
        session = LabellingSession.open(str(_location), str(_labeller))
    except LabellingError as _exc:
        _error = str(_exc)
    except Exception:
        _error = "The project could not be opened. Ask your coordinator."
    mo.stop(
        _error is not None,
        mo.callout(mo.md(html.escape(_error or "")), kind="danger"),
    )
    return (session,)


@app.cell
def _():
    get_version, set_version = mo.state(0)
    get_message, set_message = mo.state(None)
    return get_message, get_version, set_message, set_version


@app.cell
def _(get_version, session):
    get_version()
    record = session.current
    _saved = record.label or {}
    _values = (
        _saved.get("values", {}) if _saved.get("status") == "labelled" else {}
    )
    inputs = mo.ui.dictionary(
        {f.name: make_widget(f, _values.get(f.name)) for f in session.fields}
    )
    comment = mo.ui.text(
        value=_saved.get("comment") or "",
        placeholder="Optional comment (e.g. why you are unsure)",
        full_width=True,
    )
    goto = mo.ui.number(
        start=1, stop=session.total, step=1, value=session.index + 1
    )
    return comment, goto, inputs, record


@app.cell
def _(comment, goto, inputs, session, set_message, set_version):
    def _current_values():
        return {
            f.name: read_widget(f, inputs.value.get(f.name))
            for f in session.fields
        }

    def _act(action):
        def _handler(count):
            try:
                action()
                set_message(None)
            except LabellingError as exc:
                set_message(str(exc))
            set_version(lambda v: v + 1)
            return (count or 0) + 1

        return _handler

    def _save():
        session.save(_current_values(), comment.value or None)
        session.go_next()

    missing = [n for n, v in _current_values().items() if v is None]
    save_button = mo.ui.button(
        label="Save & next",
        kind="success",
        disabled=bool(missing),
        on_click=_act(_save),
    )
    flag_button = mo.ui.button(
        label="Flag as unsure / unlabellable",
        kind="warn",
        on_click=_act(lambda: session.flag(comment.value or None)),
    )
    previous_button = mo.ui.button(
        label="Previous", on_click=_act(session.go_previous)
    )
    next_button = mo.ui.button(label="Next", on_click=_act(session.go_next))
    unlabelled_button = mo.ui.button(
        label="Next unlabelled", on_click=_act(session.go_next_unlabelled)
    )
    goto_button = mo.ui.button(
        label="Go",
        on_click=_act(lambda: session.go_to(int(goto.value or 1) - 1)),
    )
    return (
        flag_button,
        goto_button,
        missing,
        next_button,
        previous_button,
        save_button,
        unlabelled_button,
    )


@app.cell
def _(
    comment,
    flag_button,
    get_message,
    goto,
    goto_button,
    inputs,
    missing,
    next_button,
    previous_button,
    record,
    save_button,
    session,
    unlabelled_button,
):
    _done, _total = session.completed, session.total
    _header = mo.vstack(
        [
            mo.md(f"### Labelling as **{html.escape(session.labeller_id)}**"),
            mo.md(f"**{_done} of {_total}** records done"),
            mo.Html(
                f'<progress value="{_done}" max="{_total}" '
                'style="width: 100%"></progress>'
            ),
        ]
    )
    _state = {
        "labelled": "You have saved a label for this record.",
        "flagged": "You flagged this record.",
    }.get((record.label or {}).get("status"), "Not labelled yet.")
    _record = mo.vstack(
        [
            mo.md(f"**Record {record.position + 1} of {_total}** - {_state}"),
            mo.Html(render_text(record.text)),
        ]
    )
    _fields = mo.vstack(
        [
            mo.vstack(
                [
                    mo.md(
                        f"**{html.escape(f.name)}**"
                        + (
                            f": {html.escape(f.description)}"
                            if f.description
                            else ""
                        )
                    ),
                    inputs[f.name],
                ]
            )
            for f in session.fields
        ],
        gap=1,
    )
    _hint = (
        mo.md(f"_Answer {html.escape(', '.join(missing))} to save._")
        if missing
        else mo.md("")
    )
    _actions = mo.vstack(
        [
            comment,
            mo.hstack([save_button, flag_button, _hint], justify="start"),
            mo.hstack(
                [
                    previous_button,
                    next_button,
                    unlabelled_button,
                    mo.md("Go to record"),
                    goto,
                    goto_button,
                ],
                justify="start",
            ),
        ]
    )
    _messages = []
    if get_message():
        _messages.append(
            mo.callout(mo.md(html.escape(get_message())), kind="danger")
        )
    if session.is_complete:
        _messages.append(
            mo.callout(
                "All records done – thank you! You can still go back and "
                "change your answers.",
                kind="success",
            )
        )
    mo.vstack([_header, *_messages, _record, _fields, _actions], gap=1.5)
    return


if __name__ == "__main__":
    app.run()
