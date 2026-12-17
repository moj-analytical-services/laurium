"""Load, combine and compare human labels from a labelling project."""

from pathlib import Path

import pandas as pd

from laurium.labelling.fields import FieldSpec
from laurium.labelling.labels import coerce_labels, empty_labels, field_dtype
from laurium.labelling.metrics import pairwise_agreement
from laurium.labelling.storage import load_config, load_labeller_labels


def load_labels(project_path: str | Path) -> pd.DataFrame:
    """Load the labels of all labellers in a project.

    Parameters
    ----------
    project_path : str or pathlib.Path
        The project folder or ``s3://`` path.

    Returns
    -------
    pd.DataFrame
        One row per (id, labeller) pair. See
        ``laurium.labelling.labels.label_columns`` for the columns.
    """
    config = load_config(project_path)
    tables = [
        load_labeller_labels(project_path, config, labeller)
        for labeller in config.labellers
    ]
    non_empty = [table for table in tables if not table.empty]
    if not non_empty:
        return empty_labels(config.fields)
    return coerce_labels(pd.concat(non_empty), config.fields)


def _majority(values: pd.Series) -> object:
    """Return the most common value, or missing if there is a tie."""
    counts = values.dropna().value_counts()
    if counts.empty or (len(counts) > 1 and counts.iloc[0] == counts.iloc[1]):
        return pd.NA
    return counts.index[0]


def combine_labels(
    labels: pd.DataFrame, specs: list[FieldSpec]
) -> pd.DataFrame:
    """Combine labels into one row per id, using a majority vote.

    Skipped labels are not used. For each field, the most common value is
    chosen. If two or more values are equally common, the result is a
    missing value.

    Parameters
    ----------
    labels : pd.DataFrame
        A long label table, for example from ``load_labels``.
    specs : list[FieldSpec]
        The field specs.

    Returns
    -------
    pd.DataFrame
        Columns ``id``, ``n_labels`` (number of labellers who did not skip)
        and one column per field. Rows are sorted by id.

    Raises
    ------
    ValueError
        If a labeller has more than one row for the same id.
    """
    if labels.duplicated(subset=["id", "labeller"]).any():
        raise ValueError(
            "Each labeller must have at most one row for each item."
        )
    names = [spec.name for spec in specs]
    used = ~labels["skipped"].astype(bool)
    active = labels.loc[used]
    votes = (
        active.groupby("id")[names].agg(_majority)
        if not active.empty
        else pd.DataFrame(columns=names)
    )
    counts = used.groupby(labels["id"]).sum().rename("n_labels")
    combined = (
        counts.to_frame()
        .join(votes, how="left")
        .astype(
            {"n_labels": "int64"}
            | {spec.name: field_dtype(spec) for spec in specs}
        )
        .sort_index()
    )
    return combined.rename_axis("id").reset_index()


def agreement_report(project_path: str | Path) -> pd.DataFrame:
    """Compare labels between each pair of labellers in a project.

    Parameters
    ----------
    project_path : str or pathlib.Path
        The project folder or ``s3://`` path.

    Returns
    -------
    pd.DataFrame
        Percent agreement and Cohen's kappa for each field and each pair
        of labellers. See ``laurium.labelling.metrics.pairwise_agreement``.
        Labellers who have not saved any labels are included, with
        ``n_shared`` of 0.
    """
    config = load_config(project_path)
    return pairwise_agreement(
        load_labels(project_path), config.fields, config.labellers
    )
