"""Pure functions for working with a table of human labels.

A label table has one row per (id, labeller) pair. It has the columns in
``META_COLUMNS`` followed by one column per schema field.
"""

from typing import Any

import pandas as pd
from pydantic import ValidationError

from laurium.labelling.fields import FieldSpec, label_model, validate_label

META_COLUMNS = ["id", "labeller", "skipped", "note", "labelled_at"]

_PANDAS_DTYPES = {
    bool: "boolean",
    int: "Int64",
    float: "Float64",
    str: "string",
}
_KIND_DTYPES = {
    "bool": "boolean",
    "int": "Int64",
    "float": "Float64",
    "str": "string",
}


def field_dtype(spec: FieldSpec) -> str:
    """Return the nullable pandas dtype used to store a field.

    Parameters
    ----------
    spec : FieldSpec
        The field spec.

    Returns
    -------
    str
        A nullable pandas dtype name, so that skipped rows can hold
        missing values without changing the type.
    """
    if spec.kind == "literal":
        return _PANDAS_DTYPES[type((spec.values or [""])[0])]
    return _KIND_DTYPES[spec.kind]


def label_columns(specs: list[FieldSpec]) -> list[str]:
    """Return the column names of a label table.

    Parameters
    ----------
    specs : list[FieldSpec]
        The field specs.

    Returns
    -------
    list[str]
        ``META_COLUMNS`` followed by the field names.
    """
    return META_COLUMNS + [spec.name for spec in specs]


def coerce_labels(
    labels: pd.DataFrame, specs: list[FieldSpec]
) -> pd.DataFrame:
    """Return a label table with standard column order and types.

    Parameters
    ----------
    labels : pd.DataFrame
        A label table. It must have all columns from ``label_columns``.
        Other columns are dropped.
    specs : list[FieldSpec]
        The field specs.

    Returns
    -------
    pd.DataFrame
        A new label table.
    """
    dtypes = {
        "labeller": "string",
        "skipped": "boolean",
        "note": "string",
        "labelled_at": "datetime64[ns, UTC]",
    } | {spec.name: field_dtype(spec) for spec in specs}
    return labels[label_columns(specs)].astype(dtypes).reset_index(drop=True)


def _row_error(
    model: type, specs: list[FieldSpec], row: dict[str, Any]
) -> str | None:
    """Return a message if one label row is not valid, otherwise None."""
    names = [spec.name for spec in specs]
    if row["skipped"]:
        given = [name for name in names if not pd.isna(row[name])]
        return (
            f"Label for id {row['id']!r} is skipped but has values for "
            f"{given}."
            if given
            else None
        )
    try:
        model.model_validate({name: row[name] for name in names})
    except ValidationError as error:
        return f"Label for id {row['id']!r} is not valid: {error}"
    return None


def check_label_table(labels: pd.DataFrame, specs: list[FieldSpec]) -> None:
    """Check that a label table is complete and valid.

    Parameters
    ----------
    labels : pd.DataFrame
        A label table, for example from ``coerce_labels``.
    specs : list[FieldSpec]
        The field specs.

    Raises
    ------
    ValueError
        If ``id``, ``labeller`` or ``skipped`` has a missing value, if a
        labeller has more than one row for the same id, if a skipped row
        has field values, or if a row that is not skipped does not match
        the specs.
    """
    missing = [
        column
        for column in ("id", "labeller", "skipped")
        if labels[column].isna().any()
    ]
    if missing:
        raise ValueError(f"Columns {missing} must not have missing values.")
    if labels.duplicated(subset=["id", "labeller"]).any():
        raise ValueError("A labeller has more than one row for the same id.")
    model = label_model(specs)
    errors = [
        message
        for message in (
            _row_error(model, specs, row)
            for row in labels.astype(object).to_dict("records")
        )
        if message is not None
    ]
    if errors:
        raise ValueError(errors[0])


def empty_labels(specs: list[FieldSpec]) -> pd.DataFrame:
    """Return an empty label table.

    Parameters
    ----------
    specs : list[FieldSpec]
        The field specs.

    Returns
    -------
    pd.DataFrame
        A label table with no rows.
    """
    return coerce_labels(
        pd.DataFrame(columns=label_columns(specs), dtype=object), specs
    )


def upsert_label(
    labels: pd.DataFrame,
    specs: list[FieldSpec],
    item_id: Any,
    labeller: str,
    values: dict[str, Any] | None,
    skipped: bool,
    note: str,
    labelled_at: pd.Timestamp,
) -> pd.DataFrame:
    """Add a label, or replace the existing label for the same id.

    Parameters
    ----------
    labels : pd.DataFrame
        The current label table for one labeller.
    specs : list[FieldSpec]
        The field specs.
    item_id : Any
        The id of the labelled text.
    labeller : str
        The labeller name.
    values : dict[str, Any] or None
        Maps field names to the chosen values. Ignored if ``skipped`` is
        True.
    skipped : bool
        True if the labeller chose "Unsure / skip".
    note : str
        An optional note. An empty note is stored as a missing value.
    labelled_at : pd.Timestamp
        When the label was given.

    Returns
    -------
    pd.DataFrame
        A new label table.

    Raises
    ------
    ValueError
        If ``skipped`` is False and ``values`` do not match the specs.
    """
    checked = (
        {spec.name: None for spec in specs}
        if skipped
        else validate_label(specs, values or {})
    )
    row = pd.DataFrame(
        [
            {
                "id": item_id,
                "labeller": labeller,
                "skipped": skipped,
                "note": note.strip() or None,
                "labelled_at": pd.Timestamp(labelled_at),
            }
            | checked
        ]
    )
    kept = labels.loc[labels["id"] != item_id]
    frames = [frame for frame in (kept, row) if not frame.empty]
    return coerce_labels(
        pd.concat([coerce_labels(f, specs) for f in frames]), specs
    )
