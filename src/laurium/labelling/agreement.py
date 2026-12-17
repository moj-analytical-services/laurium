"""Inter-rater agreement: percentage agreement, Cohen's and Fleiss' kappa."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from laurium.labelling.fields import FieldSpec

NOTE_UNDEFINED = "kappa undefined (no variation)"
NOTE_NO_SHARED = "no shared subset available"
NOTE_NONE_COMPLETE = "no shared items labelled by every labeller yet"
NOTE_FREE_TEXT = "not applicable (free text)"


def _codes(ratings: Sequence[Sequence[Any]]) -> tuple[np.ndarray, int]:
    """Encode ratings (items x raters) as integer category codes."""
    categories: dict[tuple[type, Any], int] = {}
    codes = [
        [categories.setdefault((type(v), v), len(categories)) for v in row]
        for row in ratings
    ]
    return np.asarray(codes, dtype=int).reshape(len(codes), -1), len(
        categories
    )


def rating_counts(ratings: Sequence[Sequence[Any]]) -> np.ndarray:
    """Count how many raters chose each category for each item.

    Parameters
    ----------
    ratings : sequence of sequences
        One row per item, one value per rater.

    Returns
    -------
    np.ndarray
        Array of shape (items, categories).
    """
    codes, n_categories = _codes(ratings)
    counts = np.zeros((codes.shape[0], n_categories), dtype=int)
    for j in range(codes.shape[1]):
        np.add.at(counts, (np.arange(codes.shape[0]), codes[:, j]), 1)
    return counts


def percent_agreement(ratings: Sequence[Sequence[Any]]) -> float:
    """Return the percentage of items on which every rater agreed.

    Parameters
    ----------
    ratings : sequence of sequences
        One row per item, one value per rater.

    Returns
    -------
    float
        Percentage from 0 to 100, or NaN if there are no items.
    """
    if len(ratings) == 0:
        return float("nan")
    codes, _ = _codes(ratings)
    return float(100 * np.mean(np.all(codes == codes[:, :1], axis=1)))


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float:
    """Return Cohen's kappa for two raters.

    Parameters
    ----------
    a, b : sequence
        Each rater's values for the same items.

    Returns
    -------
    float
        Kappa, or NaN if it is undefined (no items, or expected agreement
        of 1).
    """
    if len(a) != len(b):
        raise ValueError("Both raters must rate the same items.")
    if len(a) == 0:
        return float("nan")
    codes, n_categories = _codes(list(zip(a, b, strict=True)))
    observed = np.mean(codes[:, 0] == codes[:, 1])
    p_a = np.bincount(codes[:, 0], minlength=n_categories) / len(codes)
    p_b = np.bincount(codes[:, 1], minlength=n_categories) / len(codes)
    expected = float(p_a @ p_b)
    if np.isclose(expected, 1.0):
        return float("nan")
    return float((observed - expected) / (1 - expected))


def fleiss_kappa(counts: np.ndarray) -> float:
    """Return Fleiss' kappa from a table of category counts.

    Parameters
    ----------
    counts : np.ndarray
        Array of shape (items, categories): how many raters chose each
        category for each item. Every item must have the same number of
        raters, at least two.

    Returns
    -------
    float
        Kappa, or NaN if it is undefined (no items, or expected agreement
        of 1).
    """
    counts = np.asarray(counts, dtype=float)
    if counts.size == 0 or counts.shape[0] == 0:
        return float("nan")
    raters = counts.sum(axis=1)
    if not np.all(raters == raters[0]) or raters[0] < 2:
        raise ValueError("Every item needs the same number (>=2) of raters.")
    n = raters[0]
    p_items = ((counts**2).sum(axis=1) - n) / (n * (n - 1))
    p_categories = counts.sum(axis=0) / counts.sum()
    observed = p_items.mean()
    expected = float((p_categories**2).sum())
    if np.isclose(expected, 1.0):
        return float("nan")
    return float((observed - expected) / (1 - expected))


def agreement_table(
    fields: Sequence[FieldSpec],
    labellers: Sequence[str],
    shared: Sequence[str],
    labels: dict[str, dict[str, dict[str, Any]]],
) -> pd.DataFrame:
    """Measure agreement per field on the shared subset.

    Parameters
    ----------
    fields : sequence of FieldSpec
        The project's fields.
    labellers : sequence of str
        Every labeller in the project.
    shared : sequence of str
        Item IDs assigned to every labeller.
    labels : dict
        Labeller ID to item ID to stored label.

    Returns
    -------
    pd.DataFrame
        One row per field with ``field``, ``n_items``, ``n_excluded``,
        ``percent_agreement``, ``kappa``, ``kappa_type`` and ``note``.
    """
    no_subset = len(labellers) < 2 or len(shared) == 0
    complete = [
        item_id
        for item_id in shared
        if all(item_id in labels.get(lab, {}) for lab in labellers)
    ]
    kappa_type = "cohen" if len(labellers) == 2 else "fleiss"
    rows = []
    for field in fields:
        row = {
            "field": field.name,
            "n_items": 0 if no_subset else len(complete),
            "n_excluded": 0 if no_subset else len(shared) - len(complete),
            "percent_agreement": float("nan"),
            "kappa": float("nan"),
            "kappa_type": None,
            "note": None,
        }
        if field.kind == "text":
            row["note"] = NOTE_FREE_TEXT
        elif no_subset:
            row["note"] = NOTE_NO_SHARED
        elif not complete:
            row["kappa_type"] = kappa_type
            row["note"] = NOTE_NONE_COMPLETE
        else:
            ratings = [
                [labels[lab][i]["values"][field.name] for lab in labellers]
                for i in complete
            ]
            row["kappa_type"] = kappa_type
            row["percent_agreement"] = percent_agreement(ratings)
            if kappa_type == "cohen":
                a, b = zip(*ratings, strict=True)
                row["kappa"] = cohen_kappa(a, b)
            else:
                row["kappa"] = fleiss_kappa(rating_counts(ratings))
            if np.isnan(row["kappa"]):
                row["note"] = NOTE_UNDEFINED
        rows.append(row)
    return pd.DataFrame(
        rows,
        columns=[
            "field",
            "n_items",
            "n_excluded",
            "percent_agreement",
            "kappa",
            "kappa_type",
            "note",
        ],
    )
