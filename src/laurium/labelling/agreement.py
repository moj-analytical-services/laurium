"""Inter-annotator agreement and consensus labels for human labelling.

Labels are expected in "long" format: a DataFrame with columns ``item_id``,
``labeller`` and ``skipped`` plus one column per labelled field, holding
decoded Python values (None for missing, lists of options for multi_choice
fields). Rows with ``skipped`` set to True are ignored throughout.
"""

import itertools
import math
from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from laurium.labelling.schema import FieldSpec


class _NoValue:
    """Category used for a labeller deliberately leaving a field empty."""

    def __repr__(self) -> str:
        return "<no value>"


_NO_VALUE = _NoValue()

REPORT_COLUMNS = [
    "field",
    "option",
    "n_items",
    "n_labellers",
    "percent_agreement",
    "fleiss_kappa",
    "mean_cohens_kappa",
    "mean_abs_difference",
]


def _is_missing(value: Any) -> bool:
    """Return True for None, NaN and pandas missing-value markers."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(np.isnan(value))
    return False


def _item_counts(ratings: pd.DataFrame) -> list[Counter]:
    """Count the ratings given to each category, per item (row)."""
    return [
        Counter(v for v in row if not _is_missing(v))
        for row in ratings.itertuples(index=False, name=None)
    ]


def _pair_agreement(counts: Counter) -> float:
    """Proportion of agreeing rater pairs for one item."""
    n = sum(counts.values())
    return sum(c * (c - 1) for c in counts.values()) / (n * (n - 1))


def percent_agreement(ratings: pd.DataFrame) -> float:
    """Calculate the mean pairwise percentage agreement between labellers.

    For each item rated by at least two labellers, the proportion of pairs of
    labellers giving the same rating is calculated. These proportions are then
    averaged over items.

    Parameters
    ----------
    ratings : pd.DataFrame
        Items x labellers matrix of (hashable) categorical ratings. None or
        NaN marks an item not rated by a labeller.

    Returns
    -------
    float
        Mean proportion of agreeing pairs, between 0 and 1. NaN if no item
        has at least two ratings.

    Examples
    --------
    >>> ratings = pd.DataFrame({"a": ["x", "y"], "b": ["x", "z"]})
    >>> percent_agreement(ratings)
    0.5
    """
    scores = [
        _pair_agreement(c)
        for c in _item_counts(ratings)
        if sum(c.values()) >= 2
    ]
    return float(np.mean(scores)) if scores else math.nan


def cohens_kappa(a: Sequence[Hashable], b: Sequence[Hashable]) -> float:
    """Calculate Cohen's kappa between two labellers.

    ``kappa = (p_o - p_e) / (1 - p_e)``, where ``p_o`` is the observed
    proportion of agreement and ``p_e`` the agreement expected by chance from
    each labeller's marginal category proportions.

    Parameters
    ----------
    a, b : Sequence[Hashable]
        Categorical labels from each labeller for the same items, in the same
        order. Positions where either label is None or NaN are ignored.

    Returns
    -------
    float
        Cohen's kappa. NaN if there are no complete pairs, or if kappa is
        undefined because chance agreement is 1 (both labellers used the same
        single category for every item).

    Raises
    ------
    ValueError
        If ``a`` and ``b`` have different lengths.

    Examples
    --------
    >>> cohens_kappa(["y", "y", "n", "n"], ["y", "n", "n", "n"])
    0.5
    """
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError(
            f"Label sequences have different lengths ({len(a)} != {len(b)})"
        )
    pairs = [
        (x, y)
        for x, y in zip(a, b, strict=True)
        if not (_is_missing(x) or _is_missing(y))
    ]
    if not pairs:
        return math.nan
    n = len(pairs)
    observed = sum(x == y for x, y in pairs) / n
    counts_a = Counter(x for x, _ in pairs)
    counts_b = Counter(y for _, y in pairs)
    expected = sum(counts_a[k] * counts_b.get(k, 0) for k in counts_a) / n**2
    if math.isclose(expected, 1.0):
        return math.nan
    return float((observed - expected) / (1 - expected))


def fleiss_kappa(ratings: pd.DataFrame) -> float:
    """Calculate Fleiss' kappa for any number of labellers.

    The number of labellers may vary between items; items with fewer than two
    ratings are dropped. With ``n_ij`` the number of ratings of item ``i`` in
    category ``j`` and ``n_i`` the number of ratings of item ``i``:

    - ``P_i = sum_j n_ij (n_ij - 1) / (n_i (n_i - 1))``
    - ``P_bar`` is the mean of ``P_i`` over items
    - ``p_j = sum_i n_ij / sum_i n_i`` (pooled category proportions)
    - ``P_e = sum_j p_j ** 2``
    - ``kappa = (P_bar - P_e) / (1 - P_e)``

    With a constant number of labellers per item this is the usual Fleiss
    (1971) kappa.

    Parameters
    ----------
    ratings : pd.DataFrame
        Items x labellers matrix of (hashable) categorical ratings. None or
        NaN marks an item not rated by a labeller.

    Returns
    -------
    float
        Fleiss' kappa. NaN if no item has at least two ratings, or if kappa is
        undefined because every rating is the same category (``P_e = 1``).
    """
    counts = [c for c in _item_counts(ratings) if sum(c.values()) >= 2]
    if not counts:
        return math.nan
    p_bar = float(np.mean([_pair_agreement(c) for c in counts]))
    totals: Counter = Counter()
    for c in counts:
        totals.update(c)
    n_total = sum(totals.values())
    p_e = sum((t / n_total) ** 2 for t in totals.values())
    if math.isclose(p_e, 1.0):
        return math.nan
    return float((p_bar - p_e) / (1 - p_e))


def _mean_cohens_kappa(ratings: pd.DataFrame) -> float:
    """Mean Cohen's kappa over labeller pairs sharing at least one item."""
    kappas = []
    for left, right in itertools.combinations(ratings.columns, 2):
        a, b = ratings[left].tolist(), ratings[right].tolist()
        shared = [
            i
            for i, (x, y) in enumerate(zip(a, b, strict=True))
            if not (_is_missing(x) or _is_missing(y))
        ]
        if shared:
            kappas.append(
                cohens_kappa([a[i] for i in shared], [b[i] for i in shared])
            )
    kappas = [k for k in kappas if not math.isnan(k)]
    return float(np.mean(kappas)) if kappas else math.nan


def _mean_abs_difference(ratings: pd.DataFrame) -> float:
    """Mean absolute difference over all pairs of numeric ratings per item."""
    diffs = []
    for row in ratings.itertuples(index=False, name=None):
        values = [
            v.item() if isinstance(v, np.generic) else v
            for v in row
            if not _is_missing(v) and not isinstance(v, _NoValue)
        ]
        # Subtract before converting to float so large integers stay exact
        diffs.extend(
            float(abs(x - y)) for x, y in itertools.combinations(values, 2)
        )
    return float(np.mean(diffs)) if diffs else math.nan


def _as_options(value: Any) -> list:
    """Return the options chosen in a multi_choice value."""
    if _is_missing(value):
        return []
    if isinstance(value, (list, tuple, set, frozenset, np.ndarray)):
        return list(value)
    return [value]


def _option_key(value: Any, field: FieldSpec) -> Any:
    """Key an option by its index so that, e.g., True and 1 stay distinct."""
    value = value.item() if isinstance(value, np.generic) else value
    try:
        return field._option_index(value)
    except ValueError:
        return value


def _option_value(key: Any, field: FieldSpec) -> Any:
    """Invert `_option_key`."""
    return field.options[key] if type(key) is int else key


def _normalise(value: Any, field: FieldSpec) -> Any:
    """Convert a decoded value to a hashable value comparable across rows.

    Missing values become ``_NO_VALUE`` except for multi_choice fields, where
    they mean that no option was chosen. Options are keyed by their index in
    the field's declared options.
    """
    if field.kind == "multi_choice":
        return frozenset(_option_key(v, field) for v in _as_options(value))
    if _is_missing(value):
        return _NO_VALUE
    if field.kind == "choice":
        return _option_key(value, field)
    if field.kind == "text":
        stripped = str(value).strip()
        return stripped if stripped else _NO_VALUE
    if field.kind == "integer":
        return int(value)
    if field.kind == "number":
        return float(value)
    if field.kind == "boolean":
        return bool(value)
    return value.item() if isinstance(value, np.generic) else value


def _usable_labels(labels: pd.DataFrame) -> pd.DataFrame:
    """Drop skipped rows and duplicate labels (keeping the latest)."""
    if "skipped" in labels.columns:
        skipped = labels["skipped"].fillna(False).astype(bool)
        labels = labels[~skipped]
    return labels.drop_duplicates(["item_id", "labeller"], keep="last")


def _ratings_matrix(
    labels: pd.DataFrame, column: str, convert
) -> pd.DataFrame:
    """Build an items x labellers matrix of converted values."""
    matrix = pd.DataFrame(
        {
            "item_id": labels["item_id"].to_numpy(),
            "labeller": labels["labeller"].to_numpy(),
            "value": pd.Series(
                [convert(v) for v in labels[column]], dtype=object
            ).to_numpy(),
        }
    )
    return matrix.pivot(index="item_id", columns="labeller", values="value")


def _report_row(
    field: FieldSpec,
    option: Any,
    ratings: pd.DataFrame,
    n_labellers: int,
) -> dict[str, Any]:
    """Compute agreement statistics for one field (or option)."""
    categorical = field.kind != "text"
    numeric = field.kind in ("integer", "number")
    return {
        "field": field.name,
        "option": option,
        "n_items": len(ratings),
        "n_labellers": n_labellers,
        "percent_agreement": percent_agreement(ratings),
        "fleiss_kappa": fleiss_kappa(ratings) if categorical else math.nan,
        "mean_cohens_kappa": (
            _mean_cohens_kappa(ratings) if categorical else math.nan
        ),
        "mean_abs_difference": (
            _mean_abs_difference(ratings) if numeric else math.nan
        ),
    }


def agreement_report(
    labels: pd.DataFrame, fields: list[FieldSpec]
) -> pd.DataFrame:
    """Summarise inter-annotator agreement for each labelled field.

    Only items with at least two non-skipped labels are used. A labeller
    leaving an optional field empty is treated as giving a "no value" rating,
    so it counts as disagreeing with a labeller who gave a value. For
    multi_choice fields each option is reported separately, treating whether
    the option was chosen as a binary rating.

    Values are compared by value: text is compared after stripping
    surrounding whitespace, and integer and number values are treated as
    categories for agreement and kappa statistics.

    Parameters
    ----------
    labels : pd.DataFrame
        Labels in long format with columns ``item_id``, ``labeller``,
        ``skipped`` and one column per field.
    fields : list[FieldSpec]
        The labelled fields.

    Returns
    -------
    pd.DataFrame
        One row per field (or per option for multi_choice fields) with
        columns:

        - ``field``: field name.
        - ``option``: option for multi_choice fields, otherwise None.
        - ``n_items``: number of items with at least two labels.
        - ``n_labellers``: number of labellers of those items.
        - ``percent_agreement``: see `percent_agreement`.
        - ``fleiss_kappa``: see `fleiss_kappa`; NaN for text fields.
        - ``mean_cohens_kappa``: mean of `cohens_kappa` over pairs of
          labellers with at least one shared item, ignoring undefined values;
          NaN for text fields or if there are no such pairs.
        - ``mean_abs_difference``: for integer and number fields, the mean
          absolute difference between values over every pair of labels of the
          same item (pooled across items, ignoring empty values); otherwise
          NaN.
    """
    usable = _usable_labels(labels)
    n_labels = usable.groupby("item_id")["labeller"].transform("size")
    usable = usable[n_labels >= 2]
    n_labellers = int(usable["labeller"].nunique())

    rows = []
    for field in fields:
        if field.kind == "multi_choice":
            for i, option in enumerate(field.options):
                ratings = _ratings_matrix(
                    usable,
                    field.name,
                    lambda v, i=i, f=field: i in _normalise(v, f),
                )
                rows.append(_report_row(field, option, ratings, n_labellers))
        else:
            ratings = _ratings_matrix(
                usable, field.name, lambda v, f=field: _normalise(v, f)
            )
            rows.append(_report_row(field, None, ratings, n_labellers))
    report = pd.DataFrame(rows, columns=REPORT_COLUMNS)
    report["option"] = pd.Series([r["option"] for r in rows], dtype=object)
    return report


def _majority(values: Iterable[Any]) -> tuple[Any, bool]:
    """Return the strict majority value (or None) and whether unanimous."""
    counts = Counter(values)
    n = sum(counts.values())
    value, count = counts.most_common(1)[0]
    if count * 2 <= n:
        return None, False
    return (None if isinstance(value, _NoValue) else value), count == n


def consensus(labels: pd.DataFrame, fields: list[FieldSpec]) -> pd.DataFrame:
    """Combine labels from different labellers into one label per item.

    Values are compared as in `agreement_report`. For choice, boolean, text,
    integer and number fields the consensus is the value given by more than
    half of the item's labellers, or None if there is no strict majority.
    For multi_choice fields it is the list of options chosen by more than half
    of the labellers, in the declared option order. Items labelled once take
    that labeller's values.

    Parameters
    ----------
    labels : pd.DataFrame
        Labels in long format with columns ``item_id``, ``labeller``,
        ``skipped`` and one column per field.
    fields : list[FieldSpec]
        The labelled fields.

    Returns
    -------
    pd.DataFrame
        One row per item with at least one non-skipped label, in order of
        first appearance, with columns ``item_id``, ``n_labels``, one column
        per field holding the consensus value, and ``agreed``, which is True
        only if every labeller gave the same value for every field (always
        True for items labelled once).
    """
    usable = _usable_labels(labels)
    records = []
    for item_id, group in usable.groupby("item_id", sort=False):
        record: dict[str, Any] = {"item_id": item_id, "n_labels": len(group)}
        agreed = True
        for field in fields:
            values = [_normalise(v, field) for v in group[field.name]]
            if field.kind == "multi_choice":
                chosen = Counter(o for v in values for o in v)
                record[field.name] = [
                    o
                    for i, o in enumerate(field.options)
                    if chosen[i] * 2 > len(values)
                ]
                unanimous = len(set(values)) == 1
            else:
                value, unanimous = _majority(values)
                if field.kind == "choice" and value is not None:
                    value = _option_value(value, field)
                record[field.name] = value
            agreed = agreed and unanimous
        record["agreed"] = agreed
        records.append(record)

    names = [f.name for f in fields]
    columns = ["item_id", "n_labels", *names, "agreed"]
    result = pd.DataFrame(
        {
            column: pd.Series(
                [r[column] for r in records],
                dtype=object if column in names else None,
            )
            for column in columns
        },
        columns=columns,
    )
    result["n_labels"] = result["n_labels"].astype(int)
    result["agreed"] = result["agreed"].astype(bool)
    return result
