"""Submodule for computing metrics as required by fine_tuner."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(
    eval_pred: tuple[np.ndarray, np.ndarray],
    metrics: list[str],
    config_name: str | None = "multiclass",
    average: str | None = "macro",
) -> dict:
    """Calculate metrics scores for model predictions.

    This function computes metrics scores between model predictions
    and ground truth labels.

    Parameters
    ----------
    eval_pred : tuple[np.ndarray, np.ndarray]
        A tuple containing (logits, labels) where:
        - logits: numpy array of shape (n_samples, n_classes) containing model
            predictions
        - labels: numpy array of shape (n_samples,) containing ground truth
            labels
    metrics : list[str]
        Local metric names: accuracy, f1, precision, and recall.
    config_name : str or None, default="multiclass"
        Single-label classification configuration.
    average: str, default="macro"
        The averaging method to use for calculating metrics scores.
        - "macro": Calculate metrics for each label and find their unweighted
            mean.
        - "micro": Calculate metrics globally by counting true positives, false
            negatives, and false positives.
        - "weighted": Calculate metrics for each label and find their weighted
            mean by support.
        - "none": Calculate metrics for each label and return the metric for
            every label.

    Returns
    -------
    dict
        A dictionary with the computed metrics scores.

    Notes
    -----
    Scores are computed locally with scikit-learn. Custom metric modules
    and Hub identifiers are unsupported.
    """
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    if config_name not in (None, "default", "binary", "multiclass"):
        raise ValueError(
            f"Unsupported classification configuration: {config_name}"
        )
    labels = np.asarray(labels)
    if labels.dtype.kind in {"U", "S"}:
        labels = labels.astype(int)

    scores = {
        "f1": f1_score,
        "precision": precision_score,
        "recall": recall_score,
    }
    results = {}
    for metric in metrics:
        if metric == "accuracy":
            results[metric] = accuracy_score(labels, predictions)
        elif metric in scores:
            results[metric] = scores[metric](
                labels,
                predictions,
                average=None if average == "none" else average,
            )
        else:
            raise ValueError(
                f"Unsupported metric {metric!r}. "
                "Choose accuracy, f1, precision or recall."
            )
    return results
