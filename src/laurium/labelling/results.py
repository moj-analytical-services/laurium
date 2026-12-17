"""Collect saved labels into analysis-ready tables."""

from collections import Counter
from typing import TYPE_CHECKING, Any

import pandas as pd

from laurium.labelling._jsonio import read_many_json
from laurium.labelling.fields import FieldSpec
from laurium.labelling.storage import item_id_from_key, labels_prefix

if TYPE_CHECKING:
    from laurium.labelling.project import LabellingProject

Labels = dict[str, dict[str, dict[str, Any]]]


def collect_labels(project: "LabellingProject") -> Labels:
    """Read every saved label in a project.

    Parameters
    ----------
    project : LabellingProject
        The project.

    Returns
    -------
    dict[str, dict[str, dict]]
        Labeller ID to item ID to stored label. Only labels for items
        assigned to that labeller are included.
    """
    collected: Labels = {}
    for labeller in project.labellers:
        assigned = set(project.assignment.orders[labeller])
        keys = [
            key
            for key in project.storage.list(labels_prefix(labeller))
            if key.endswith(".json")
            and item_id_from_key(key.rsplit("/", 1)[-1][: -len(".json")])
            in assigned
        ]
        records = read_many_json(project.storage, keys)
        collected[labeller] = {r["item_id"]: r for r in records}
    return collected


def typed_series(field: FieldSpec, values: list[Any]) -> pd.Series:
    """Return field values as a series of the field's type.

    Integer and boolean fields use nullable dtypes when values are missing.

    Parameters
    ----------
    field : FieldSpec
        The field.
    values : list
        Values, with None for missing.

    Returns
    -------
    pd.Series
        The typed values.
    """
    missing = any(v is None for v in values)
    if field.kind == "boolean":
        return pd.Series(values, dtype="boolean" if missing else bool)
    if field.kind == "integer" or (
        field.kind == "choice"
        and field.options
        and all(type(o) is int for o in field.options)
    ):
        return pd.Series(values, dtype="Int64" if missing else "int64")
    return pd.Series(values, dtype=object)


def progress_table(
    project: "LabellingProject", labels: Labels | None = None
) -> pd.DataFrame:
    """Count assigned and labelled items per labeller.

    Parameters
    ----------
    project : LabellingProject
        The project.
    labels : dict, optional
        Labels from :func:`collect_labels`. Read from storage if omitted.

    Returns
    -------
    pd.DataFrame
        Columns ``labeller``, ``n_assigned`` and ``n_labelled``.
    """
    labels = collect_labels(project) if labels is None else labels
    return pd.DataFrame(
        {
            "labeller": project.labellers,
            "n_assigned": [
                len(project.assignment.orders[lab])
                for lab in project.labellers
            ],
            "n_labelled": [len(labels[lab]) for lab in project.labellers],
        }
    )


def labels_table(
    project: "LabellingProject", labels: Labels | None = None
) -> pd.DataFrame:
    """Return one row per saved label.

    Parameters
    ----------
    project : LabellingProject
        The project.
    labels : dict, optional
        Labels from :func:`collect_labels`. Read from storage if omitted.

    Returns
    -------
    pd.DataFrame
        The ID column, ``labeller``, one column per field and
        ``saved_at``, ordered by labeller then presentation order.
    """
    labels = collect_labels(project) if labels is None else labels
    rows = [
        (labeller, labels[labeller][item_id])
        for labeller in project.labellers
        for item_id in project.assignment.orders[labeller]
        if item_id in labels[labeller]
    ]
    ids = pd.Series([r["item_id"] for _, r in rows], dtype=object)
    table = pd.DataFrame(
        {
            project.id_column: project.restore_ids(ids),
            "labeller": pd.Series([lab for lab, _ in rows], dtype=object),
        }
    )
    for field in project.fields:
        table[field.name] = typed_series(
            field, [r["values"].get(field.name) for _, r in rows]
        )
    table["saved_at"] = pd.to_datetime(
        pd.Series([r["saved_at"] for _, r in rows], dtype=object),
        utc=True,
        format="ISO8601",
    )
    return table


def majority(values: list[Any]) -> Any:
    """Return the most common value, or None if the top values tie.

    Parameters
    ----------
    values : list
        Values from each labeller.

    Returns
    -------
    Any
        The majority value, or None on a tie or when there are no values.
    """
    if not values:
        return None
    counts = Counter((type(v), v) for v in values).most_common()
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        return None
    return counts[0][0][1]


def consolidated_table(
    project: "LabellingProject",
    include_unlabelled: bool = False,
    labels: Labels | None = None,
) -> pd.DataFrame:
    """Return one row per item with majority-vote field values.

    Parameters
    ----------
    project : LabellingProject
        The project.
    include_unlabelled : bool, default False
        Include items with no saved labels, with missing field values.
    labels : dict, optional
        Labels from :func:`collect_labels`. Read from storage if omitted.

    Returns
    -------
    pd.DataFrame
        The ID and text columns, one column per field named as in the
        schema, and ``n_labellers``, in the original dataset order.
    """
    labels = collect_labels(project) if labels is None else labels
    by_item: dict[str, list[dict[str, Any]]] = {}
    for labeller in project.labellers:
        for item_id, record in labels[labeller].items():
            by_item.setdefault(item_id, []).append(record["values"])

    items = project.items()
    raw_ids = [r["id"] for r in project._raw_items()]
    keep = [include_unlabelled or i in by_item for i in raw_ids]
    kept_ids = [i for i, k in zip(raw_ids, keep, strict=True) if k]
    table = items.loc[keep, [project.id_column, project.text_column]]
    table = table.reset_index(drop=True)
    for field in project.fields:
        table[field.name] = typed_series(
            field,
            [
                majority(
                    [
                        v[field.name]
                        for v in by_item.get(i, [])
                        if v.get(field.name) is not None
                    ]
                )
                for i in kept_ids
            ],
        )
    table["n_labellers"] = [len(by_item.get(i, [])) for i in kept_ids]
    return table
