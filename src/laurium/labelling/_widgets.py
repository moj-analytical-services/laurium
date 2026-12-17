"""Build marimo inputs for Fields and turn their values into Field values."""

import html
from typing import Any

import marimo as mo

from laurium.labelling._fields import FieldSpec
from laurium.labelling.assignments import Record

NO_VALUE = "(no value)"
MISSING = object()


def field_input(spec: FieldSpec, current: Any = MISSING) -> Any:
    """Return a marimo input for a Field, pre-filled with `current`.

    Pass :data:`MISSING` (the default) when there is no saved Response, so
    that nothing is pre-selected, not even "no value".
    """
    label = f"**{spec.name}**" + (
        f": {spec.description}" if spec.description else ""
    )
    if spec.kind in ("choice", "bool"):
        options: dict[str, Any] = (
            {"Yes": True, "No": False}
            if spec.kind == "bool"
            else _option_labels(spec.options)
        )
        if spec.optional:
            options[NO_VALUE] = None
        return mo.ui.radio(
            options=options,
            value=_label_for(options, current),
            label=label,
        )
    if spec.kind == "multi_choice":
        options = _option_labels(spec.options)
        return mo.ui.multiselect(
            options=options,
            value=[
                lbl
                for v in (current if isinstance(current, list) else [])
                if (lbl := _label_for(options, v)) is not None
            ],
            label=label,
        )
    if spec.kind == "text":
        return mo.ui.text_area(
            value=current if isinstance(current, str) else "",
            label=label,
            full_width=True,
        )
    # A text box, not mo.ui.number, which pre-fills its minimum and so
    # would let an unanswered Field pass as answered.
    return mo.ui.text(
        value="" if current is MISSING or current is None else str(current),
        placeholder=_number_hint(spec),
        label=label,
    )


def to_value(spec: FieldSpec, raw: Any) -> Any:
    """Convert an input's raw value into the Field's value."""
    if spec.kind == "text":
        text = (raw or "").strip()
        return text if text or not spec.optional else None
    if spec.kind in ("int", "float"):
        return _parse_number(spec, raw)
    if spec.kind == "multi_choice":
        # An empty selection is "no value"; validation decides if that's OK.
        return list(raw or []) or None
    return raw


def record_view(record: Record) -> Any:
    """Show a Record's text and context, escaped so it displays verbatim."""
    context = "".join(
        f"<li><b>{html.escape(str(k))}</b>: {html.escape(str(v))}</li>"
        for k, v in record.context.items()
    )
    return mo.Html(
        '<div style="white-space: pre-wrap; font-size: 1.1em; padding: 1em;'
        ' border: 1px solid #ccc; border-radius: 6px">'
        f"{html.escape(record.text)}</div>"
        + (f"<ul>{context}</ul>" if context else "")
    )


def _parse_number(spec: FieldSpec, raw: Any) -> Any:
    text = (raw or "").strip()
    if not text:
        return None
    try:
        return int(text) if spec.kind == "int" else float(text)
    except ValueError:
        # Leave it as text so validation explains what is wrong.
        return text


def _number_hint(spec: FieldSpec) -> str:
    kind = "Whole number" if spec.kind == "int" else "Number"
    limits = {"ge": ">=", "gt": ">", "le": "<=", "lt": "<"}
    parts = [
        f"{op} {spec.bounds[b]}"
        for b, op in limits.items()
        if b in spec.bounds
    ]
    return kind + (f" ({', '.join(parts)})" if parts else "")


def _option_labels(options: tuple) -> dict[str, Any]:
    labels = {str(o): o for o in options}
    if len(labels) != len(options):
        labels = {repr(o): o for o in options}
    return labels


def _label_for(options: dict[str, Any], value: Any) -> str | None:
    for label, option in options.items():
        if option == value and type(option) is type(value):
            return label
    return None
