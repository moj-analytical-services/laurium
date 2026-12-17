"""Agreement metrics between human labellers."""

import itertools
import math
from collections.abc import Sequence

import pandas as pd

from laurium.labelling.fields import CATEGORICAL_KINDS, FieldSpec

AGREEMENT_COLUMNS = [
    "field",
    "labeller_a",
    "labeller_b",
    "n_shared",
    "percent_agreement",
    "cohen_kappa",
]


def cohen_kappa(a: Sequence, b: Sequence) -> float:
    """Compute unweighted Cohen's kappa for two labellers.

    Cohen's kappa measures agreement between two labellers and corrects for
    the agreement that is expected by chance. Each distinct value is treated
    as a category. Items where either label is missing (None, NaN or
    ``pd.NA``) are not used.

    Parameters
    ----------
    a : Sequence
        Labels from the first labeller.
    b : Sequence
        Labels from the second labeller, in the same item order as `a`.

    Returns
    -------
    float
        The kappa value. NaN if no item has both labels, or if the agreement
        expected by chance is 1 (for example, both labellers always use the
        same single category).

    Raises
    ------
    ValueError
        If `a` and `b` do not have the same length.
    """
    if len(a) != len(b):
        raise ValueError(
            "Label sequences must have the same length, "
            f"but got {len(a)} and {len(b)}."
        )
    pairs = pd.DataFrame(
        {"a": pd.Series(list(a), dtype=object), "b": list(b)}, dtype=object
    ).dropna()
    if pairs.empty:
        return math.nan
    labels_a = pairs["a"]
    labels_b = pairs["b"]
    observed = float((labels_a == labels_b).mean())
    share_a = labels_a.value_counts(normalize=True)
    share_b = labels_b.value_counts(normalize=True)
    expected = float(share_a.mul(share_b, fill_value=0).sum())
    if math.isclose(expected, 1.0):
        return math.nan
    return (observed - expected) / (1 - expected)


def _labeller_values(
    labels: pd.DataFrame, labeller: str, field: str
) -> pd.DataFrame:
    """Return the non-missing values of one field for one labeller."""
    rows = labels.loc[labels["labeller"] == labeller, ["id", field]]
    return rows.dropna(subset=[field])


def _pair_agreement(
    labels: pd.DataFrame, spec: FieldSpec, labeller_a: str, labeller_b: str
) -> dict:
    """Compute agreement for one field and one pair of labellers."""
    shared = pd.merge(
        _labeller_values(labels, labeller_a, spec.name).rename(
            columns={spec.name: "value_a"}
        ),
        _labeller_values(labels, labeller_b, spec.name).rename(
            columns={spec.name: "value_b"}
        ),
        on="id",
    )
    n_shared = len(shared)
    percent = (
        100 * float((shared["value_a"] == shared["value_b"]).mean())
        if n_shared
        else math.nan
    )
    kappa = (
        cohen_kappa(shared["value_a"].tolist(), shared["value_b"].tolist())
        if spec.kind in CATEGORICAL_KINDS and n_shared
        else math.nan
    )
    return {
        "field": spec.name,
        "labeller_a": labeller_a,
        "labeller_b": labeller_b,
        "n_shared": n_shared,
        "percent_agreement": percent,
        "cohen_kappa": kappa,
    }


def pairwise_agreement(
    labels: pd.DataFrame,
    specs: list[FieldSpec],
    labellers: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compare labels for each field and each pair of labellers.

    For each pair, only items that both labellers labelled are used. Rows
    marked as skipped and missing values are not used.

    Parameters
    ----------
    labels : pd.DataFrame
        One row per item and labeller. Must have the columns ``id``,
        ``labeller``, ``skipped`` and one column per spec name. Other
        columns, such as ``note`` and ``labelled_at``, are not used.
    specs : list[FieldSpec]
        The fields to compare.
    labellers : Sequence[str], optional
        The labellers to compare. If not given, the labellers found in
        ``labels`` are used. Labellers with no rows get ``n_shared`` of 0.

    Returns
    -------
    pd.DataFrame
        Columns ``field``, ``labeller_a``, ``labeller_b``, ``n_shared``,
        ``percent_agreement`` (0 to 100) and ``cohen_kappa``. Kappa is only
        given for categorical fields ("literal" and "bool"); it is NaN for
        other fields. Both metrics are NaN when ``n_shared`` is 0. Rows are
        sorted by spec order, then ``labeller_a``, then ``labeller_b``, and
        ``labeller_a`` is always before ``labeller_b`` in sort order. The
        table is empty if there are fewer than two labellers.

    Raises
    ------
    ValueError
        If a labeller has more than one row for the same item.
    """
    if labels.duplicated(subset=["id", "labeller"]).any():
        raise ValueError(
            "Each labeller must have at most one row for each item."
        )
    names = sorted(
        labels["labeller"].unique() if labellers is None else set(labellers)
    )
    active = labels.loc[~labels["skipped"].astype(bool)]
    rows = [
        _pair_agreement(active, spec, labeller_a, labeller_b)
        for spec in specs
        for labeller_a, labeller_b in itertools.combinations(names, 2)
    ]
    return pd.DataFrame(rows, columns=AGREEMENT_COLUMNS)
