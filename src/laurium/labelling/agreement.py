"""Inter-rater agreement statistics for overlapping labels.

Implemented with numpy only. Values are compared by their JSON form, so
``1``, ``True`` and ``"1"`` are distinct categories. Flagged and unlabelled
responses count as missing.
"""

import json
from collections.abc import Hashable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from laurium.labelling.schema import FieldSpec

REPORT_COLUMNS = [
    "field",
    "n_records_pairwise",
    "percent_agreement",
    "statistic",
    "n_records_kappa",
    "kappa",
    "note",
]


def _key(value: Any) -> Hashable:
    if isinstance(value, np.generic):
        value = value.item()
    return json.dumps(value, sort_keys=True)


def percent_agreement(ratings: Sequence[Sequence[Any]]) -> float | None:
    """Mean pairwise percentage agreement across records.

    Parameters
    ----------
    ratings : sequence of sequences
        One inner sequence of non-missing values per record. Records with
        fewer than two values are ignored.

    Returns
    -------
    float or None
        Percentage (0-100) of agreeing labeller pairs, averaged over
        records; ``None`` if no record has two or more values.
    """
    scores = []
    for values in ratings:
        n = len(values)
        if n < 2:
            continue
        _, counts = np.unique([_key(v) for v in values], return_counts=True)
        scores.append((counts * (counts - 1)).sum() / (n * (n - 1)))
    return float(np.mean(scores) * 100) if scores else None


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    """Cohen's kappa for two labellers.

    Parameters
    ----------
    a, b : sequence
        Paired values from each labeller, same length.

    Returns
    -------
    float or None
        Kappa, or ``None`` if undefined (no records, or expected agreement
        is 1 because every value is in one category).
    """
    if len(a) != len(b):
        raise ValueError("Both labellers must rate the same records.")
    if not a:
        return None
    ka = np.array([_key(v) for v in a])
    kb = np.array([_key(v) for v in b])
    observed = float(np.mean(ka == kb))
    expected = sum(
        float(np.mean(ka == c)) * float(np.mean(kb == c))
        for c in np.union1d(ka, kb)
    )
    if np.isclose(expected, 1.0):
        return None
    return (observed - expected) / (1 - expected)


def fleiss_kappa(ratings: Sequence[Sequence[Any]]) -> float | None:
    """Fleiss' kappa for a fixed number of raters per record.

    Parameters
    ----------
    ratings : sequence of sequences
        One inner sequence per record, each with the same number (at least
        two) of values.

    Returns
    -------
    float or None
        Kappa, or ``None`` if undefined (no records, or every value is in
        one category).
    """
    if not ratings:
        return None
    n = len(ratings[0])
    if n < 2 or any(len(r) != n for r in ratings):
        raise ValueError("Every record needs the same number (>=2) of raters.")
    keys = [[_key(v) for v in r] for r in ratings]
    categories = sorted({k for r in keys for k in r})
    counts = np.array([[r.count(c) for c in categories] for r in keys])
    p_record = ((counts**2).sum(axis=1) - n) / (n * (n - 1))
    p_category = counts.sum(axis=0) / counts.sum()
    observed = p_record.mean()
    expected = (p_category**2).sum()
    if np.isclose(expected, 1.0):
        return None
    return float((observed - expected) / (1 - expected))


def _field_row(
    name: str,
    overlap: pd.DataFrame,
    labellers: list[str],
    has_overlap: bool,
) -> dict[str, Any]:
    row: dict[str, Any] = dict.fromkeys(REPORT_COLUMNS)
    row.update(field=name, n_records_pairwise=0, n_records_kappa=0)
    if len(labellers) < 2:
        row["note"] = "Fewer than two labellers; agreement needs two or more."
        return row
    row["statistic"] = "cohen_kappa" if len(labellers) == 2 else "fleiss_kappa"
    if not has_overlap:
        row["note"] = "No overlap records (overlap is 0)."
        return row

    answered = overlap.loc[
        (overlap["status"] == "labelled") & overlap[name].notna(),
        ["record_id", "labeller_id", name],
    ]
    by_record = {
        rid: dict(zip(g["labeller_id"], g[name].tolist(), strict=True))
        for rid, g in answered.groupby("record_id", sort=True)
    }
    multi = [list(v.values()) for v in by_record.values() if len(v) >= 2]
    row["n_records_pairwise"] = len(multi)
    row["percent_agreement"] = percent_agreement(multi)
    if not multi:
        row["note"] = "No overlap records labelled by two or more labellers."
        return row

    complete = [
        [v[lab] for lab in labellers]
        for v in by_record.values()
        if all(lab in v for lab in labellers)
    ]
    row["n_records_kappa"] = len(complete)
    if not complete:
        row["note"] = "No overlap records labelled by every labeller yet."
        return row
    if len(labellers) == 2:
        a, b = zip(*complete, strict=True)
        row["kappa"] = cohen_kappa(list(a), list(b))
    else:
        row["kappa"] = fleiss_kappa(complete)
    if row["kappa"] is None:
        row["note"] = "Kappa is undefined: every label is in one category."
    return row


def agreement_report(
    collected: pd.DataFrame, fields: Sequence[FieldSpec]
) -> pd.DataFrame:
    """Per-field agreement on the overlap subset.

    Parameters
    ----------
    collected : pandas.DataFrame
        Long results from :meth:`LabellingProject.collect`.
    fields : sequence of FieldSpec
        Schema fields to report on.

    Returns
    -------
    pandas.DataFrame
        One row per field with ``field``, ``n_records_pairwise`` (overlap
        records with two or more labels), ``percent_agreement``,
        ``statistic`` (``cohen_kappa`` for two labellers, ``fleiss_kappa``
        for more), ``n_records_kappa`` (records labelled by every labeller),
        ``kappa`` and ``note`` explaining any missing statistic.
    """
    labellers = list(dict.fromkeys(collected["labeller_id"]))
    overlap = collected.loc[collected["is_overlap"].astype(bool)]
    rows = [
        _field_row(f.name, overlap, labellers, not overlap.empty)
        for f in fields
    ]
    return pd.DataFrame(rows, columns=REPORT_COLUMNS).astype(
        {
            "n_records_pairwise": "int64",
            "percent_agreement": "float64",
            "n_records_kappa": "int64",
            "kappa": "float64",
        }
    )
