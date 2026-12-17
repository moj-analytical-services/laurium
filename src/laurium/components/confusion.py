"""Confusion matrices for binary, multiclass and multi-field evaluation."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd
from sklearn.metrics import confusion_matrix


def confusion_matrix_df(
    y_true: Sequence,
    y_pred: Sequence,
    labels: list | None = None,
    normalize: str | None = None,
) -> pd.DataFrame:
    """Build a labelled confusion matrix.

    Rows are the true (human) label and columns the predicted (AI) label.

    Parameters
    ----------
    y_true : Sequence
        Ground truth labels.
    y_pred : Sequence
        Predicted labels.
    labels : list | None, default=None
        Label set and order. Labels given here but absent from the data still
        get a zero row and column. Defaults to the sorted union seen.
    normalize : str | None, default=None
        None for counts, or "true" to normalise each row to sum to 1.

    Returns
    -------
    pd.DataFrame
        Square matrix indexed by true label with predicted labels as columns.
    """
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred), key=str)
    matrix = confusion_matrix(
        y_true, y_pred, labels=labels, normalize=normalize
    )
    names = [str(label) for label in labels]
    return pd.DataFrame(
        matrix,
        index=pd.Index(names, name="true"),
        columns=pd.Index(names, name="predicted"),
    )


def one_vs_rest_table(
    y_true: Sequence, y_pred: Sequence, labels: list | None = None
) -> pd.DataFrame:
    """Per-label TP/FP/FN/TN counts, to compare categories side by side.

    Parameters
    ----------
    y_true : Sequence
        Ground truth labels.
    y_pred : Sequence
        Predicted labels.
    labels : list | None, default=None
        Label set and order. Defaults to the sorted union seen.

    Returns
    -------
    pd.DataFrame
        One row per label with columns TP, FP, FN, TN.
    """
    matrix = confusion_matrix_df(y_true, y_pred, labels)
    values = matrix.to_numpy()
    total = values.sum()
    tp = values.diagonal()
    fp = values.sum(axis=0) - tp
    fn = values.sum(axis=1) - tp
    return pd.DataFrame(
        {"TP": tp, "FP": fp, "FN": fn, "TN": total - tp - fp - fn},
        index=matrix.index.rename("label"),
    )


def multifield_confusion(
    df: pd.DataFrame,
    fields: dict[str, tuple[str, str]],
    normalize: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Confusion matrix for each extracted field.

    Parameters
    ----------
    df : pd.DataFrame
        One row per document.
    fields : dict[str, tuple[str, str]]
        Field name mapped to its (ai_column, human_column).
    normalize : str | None, default=None
        Passed to ``confusion_matrix_df``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Field name mapped to its confusion matrix. Rows missing either label
        are skipped.
    """
    out = {}
    for field, (ai_col, human_col) in fields.items():
        pair = df[[ai_col, human_col]].dropna()
        out[field] = confusion_matrix_df(
            pair[human_col].tolist(), pair[ai_col].tolist(), None, normalize
        )
    return out
