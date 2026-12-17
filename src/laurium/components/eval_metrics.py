"""Submodule for computing classification metrics with scikit-learn."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn import metrics as skm

_AVERAGED = {
    "precision": skm.precision_score,
    "recall": skm.recall_score,
    "f1": skm.f1_score,
}
_UNAVERAGED = {
    "accuracy": skm.accuracy_score,
    "balanced_accuracy": skm.balanced_accuracy_score,
    "matthews_corrcoef": skm.matthews_corrcoef,
    "cohen_kappa": skm.cohen_kappa_score,
}
SUPPORTED_METRICS = sorted({*_AVERAGED, *_UNAVERAGED})


def compute_label_metrics(
    y_true: Sequence,
    y_pred: Sequence,
    metrics: list[str],
    average: str = "macro",
    labels: list | None = None,
) -> dict:
    """Calculate metric scores between true and predicted labels.

    Parameters
    ----------
    y_true : Sequence
        Ground truth labels.
    y_pred : Sequence
        Predicted labels.
    metrics : list[str]
        Names to compute; see ``SUPPORTED_METRICS``.
    average : str, default="macro"
        One of "macro", "micro", "weighted" or "none" (per-label array, in
        ``labels`` order). Only applies to precision, recall and f1.
    labels : list | None, default=None
        Label set and order. Defaults to the sorted union seen in the data.

    Returns
    -------
    dict
        Mapping of metric name to score.

    Raises
    ------
    ValueError
        If a metric name is not supported or inputs are inconsistent.
    """
    unknown = [m for m in metrics if m not in SUPPORTED_METRICS]
    if unknown:
        raise ValueError(
            f"Unsupported metrics {unknown}; choose from {SUPPORTED_METRICS}"
        )
    sk_average = None if average == "none" else average
    results = {}
    for metric in metrics:
        if metric in _AVERAGED:
            results[metric] = _AVERAGED[metric](
                y_true,
                y_pred,
                labels=labels,
                average=sk_average,
                zero_division=0,
            )
        else:
            results[metric] = _UNAVERAGED[metric](y_true, y_pred)
    return results


def compute_metrics(
    eval_pred: tuple[np.ndarray, np.ndarray],
    metrics: list[str],
    config_name: str = "multiclass",
    average: str = "macro",
) -> dict:
    """Calculate metrics scores for model predictions.

    Parameters
    ----------
    eval_pred : tuple[np.ndarray, np.ndarray]
        A tuple containing (logits, labels) where logits has shape
        (n_samples, n_classes) and labels has shape (n_samples,).
    metrics : list[str]
        List of metrics for evaluation; see ``SUPPORTED_METRICS``.
    config_name : str, default="multiclass"
        Retained for backwards compatibility; scikit-learn infers the
        configuration from the labels, so this is unused.
    average : str, default="macro"
        Averaging method: "macro", "micro", "weighted" or "none" (per-label).

    Returns
    -------
    dict
        A dictionary with the computed metrics scores.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    if len(predictions) != len(labels):
        raise ValueError(
            f"Got {len(predictions)} predictions but {len(labels)} labels"
        )
    return compute_label_metrics(
        labels, predictions, metrics, average=average
    )


def classification_report_df(
    y_true: Sequence, y_pred: Sequence, labels: list | None = None
) -> pd.DataFrame:
    """Per-label precision, recall, F1 and support plus average rows.

    Parameters
    ----------
    y_true : Sequence
        Ground truth labels.
    y_pred : Sequence
        Predicted labels.
    labels : list | None, default=None
        Label set and order. Defaults to the sorted union seen in the data.

    Returns
    -------
    pd.DataFrame
        One row per label, then "macro avg" and "weighted avg" rows, with
        columns precision, recall, f1 and support.
    """
    if labels is None:
        labels = sorted(set(y_true) | set(y_pred), key=str)
    report = skm.classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    rows = [str(label) for label in labels] + ["macro avg", "weighted avg"]
    df = pd.DataFrame(report).T.loc[rows]
    df = df.rename(columns={"f1-score": "f1"})
    df["support"] = df["support"].astype(int)
    return df
