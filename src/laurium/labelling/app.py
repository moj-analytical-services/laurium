"""Laurium human labelling interface (a marimo app).

Launch with ``python -m laurium.labelling <project-uri> --labeller <id>``.
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Laurium labelling")

with app.setup:
    import html

    import marimo as mo

    from laurium.labelling.errors import (
        AccessDeniedError,
        LabellingError,
        LabelSaveError,
        LabelValidationError,
    )
    from laurium.labelling.fields import FieldSpec
    from laurium.labelling.identity import session_for_request

    MAX_RADIO_OPTIONS = 7


@app.function
def option_label(options: dict, saved: object) -> str | None:
    """Return the label of the option matching a saved value."""
    if saved is None:
        return None
    return next(
        (
            label
            for label, value in options.items()
            if type(value) is type(saved) and value == saved
        ),
        None,
    )


@app.function
def build_control(field: FieldSpec, saved: object = None):
    """Return the input control for a field, showing any saved value."""
    label = f"**{field.name}**"
    if field.description:
        label += f": {field.description}"
    if field.kind in ("choice", "boolean"):
        options = field.option_labels()
        initial = option_label(options, saved)
        if field.kind == "boolean" or len(options) <= MAX_RADIO_OPTIONS:
            return mo.ui.radio(
                options=options,
                value=initial,
                inline=len(options) <= MAX_RADIO_OPTIONS,
                label=label,
            )
        return mo.ui.dropdown(
            options=options, value=initial, searchable=True, label=label
        )
    if field.kind == "integer":
        return mo.ui.number(step=1, value=saved, label=label)
    return mo.ui.text_area(
        value=saved or "", rows=3, full_width=True, label=label
    )


@app.function
def form_values(fields: list[FieldSpec], raw: dict) -> dict:
    """Convert control values to label values."""
    values = dict(raw)
    for field in fields:
        value = values.get(field.name)
        if (
            field.kind == "integer"
            and isinstance(value, float)
            and value.is_integer()
        ):
            values[field.name] = int(value)
    return values


@app.function
def plain_block(text: str):
    """Render text literally, preserving line breaks and wrapping.

    Like ``mo.plain_text`` the text is HTML-escaped, so it is never
    interpreted as Markdown, HTML or script, but long lines wrap.
    """
    return mo.Html(
        "<pre style='white-space:pre-wrap;overflow-wrap:anywhere;"
        "font-family:inherit;margin:0'>"
        f"{html.escape(str(text), quote=True)}</pre>"
    )


@app.cell
def _():
    _args = mo.cli_args()
    config = {
        "project": _args.get("project"),
        "labeller": _args.get("labeller"),
        "identity_header": _args.get("identity-header"),
    }
    return (config,)


@app.cell
def _(config):
    mo.stop(
        not config.get("project"),
        mo.callout("No labelling project was given.", kind="danger"),
    )
    session = None
    _error = None
    try:
        _request = mo.app_meta().request
        session = session_for_request(
            config["project"],
            _request,
            labeller=config.get("labeller"),
            identity_header=config.get("identity_header"),
        )
    except (AccessDeniedError, LabellingError, ValueError) as _exc:
        _error = str(_exc)
    mo.stop(
        session is None,
        mo.callout(plain_block(_error or "Access denied."), kind="danger"),
    )
    mo.stop(
        len(session) == 0,
        mo.callout("You have no items to label.", kind="info"),
    )
    get_index, set_index = mo.state(session.first_unlabelled() or 0)
    get_revision, set_revision = mo.state(0)
    get_message, set_message = mo.state(None)
    return (
        get_index,
        get_message,
        get_revision,
        session,
        set_index,
        set_message,
        set_revision,
    )


@app.cell
def _(get_index, get_revision, session):
    get_revision()
    _done, _total = session.progress()
    _header = mo.md(
        f"## Labelling\n\nSigned in as `{session.labeller_id}` · "
        f"**{_done} of {_total}** items labelled"
    )
    _complete = (
        mo.callout(
            f"All {_total} of your items are labelled. You can still "
            "review and change your labels.",
            kind="success",
        )
        if session.is_complete
        else None
    )
    _position = mo.md(f"Item {get_index() + 1} of {_total}")
    mo.vstack([x for x in (_header, _complete, _position) if x is not None])
    return


@app.cell
def _(get_index, session, set_index, set_message):
    _last = len(session) - 1

    def _go(index):
        set_message(None)
        set_index(index)

    def _next_unlabelled():
        target = session.next_unlabelled(get_index())
        if target is None:
            set_message(("info", "Every item is labelled."))
        else:
            _go(target)

    previous_button = mo.ui.button(
        label="← Previous", on_click=lambda _: _go(max(get_index() - 1, 0))
    )
    next_button = mo.ui.button(
        label="Next →", on_click=lambda _: _go(min(get_index() + 1, _last))
    )
    next_unlabelled_button = mo.ui.button(
        label="Next unlabelled ⇥", on_click=lambda _: _next_unlabelled()
    )
    mo.hstack(
        [previous_button, next_button, next_unlabelled_button],
        justify="start",
    )
    return


@app.cell
def _(get_index, get_revision, session):
    get_revision()
    current = get_index()
    item = session.items[current]
    _saved = session.get_label(item.id) or {}
    _parts = [
        mo.md("**Item ID**"),
        plain_block(item.id),
        mo.md("**Text**"),
        plain_block(item.text),
    ]
    if session.context_columns:
        _parts.append(mo.md("**Context**"))
        _lines = []
        for _name in session.context_columns:
            _value = item.context.get(_name)
            _lines.append(f"{_name}: {'' if _value is None else _value}")
        _parts.append(plain_block("\n".join(_lines)))
    _parts.append(
        mo.md(
            "_You have labelled this item. Saving again replaces your label._"
        )
        if _saved
        else mo.md("_Not labelled yet._")
    )
    controls = {
        field.name: build_control(field, _saved.get(field.name))
        for field in session.fields
    }
    form = (
        mo.md("\n\n".join(f"{{{name}}}" for name in controls))
        .batch(**controls)
        .form(submit_button_label="Save label", bordered=True)
    )
    mo.vstack([*_parts, form])
    return controls, current, form, item


@app.cell
def _(
    current,
    form,
    item,
    session,
    set_index,
    set_message,
    set_revision,
):
    if form.value is not None:
        try:
            session.save_label(
                item.id, form_values(session.fields, form.value)
            )
        except LabelValidationError as _exc:
            set_message(
                (
                    "danger",
                    "Not saved. Please fix: "
                    + "; ".join(f"{k} {v}" for k, v in _exc.errors.items()),
                )
            )
        except LabelSaveError as _exc:
            set_message(("danger", str(_exc)))
        else:
            if session.is_complete:
                _target = current
            elif current + 1 < len(session):
                _target = current + 1
            else:
                _target = session.next_unlabelled(current)
            set_message(("success", f"Saved label for item {item.id}."))
            set_index(current if _target is None else _target)
            set_revision(lambda r: r + 1)
    return


@app.cell
def _(get_message):
    _message = get_message()
    (
        mo.callout(plain_block(_message[1]), kind=_message[0])
        if _message
        else None
    )
    return


if __name__ == "__main__":
    app.run()
