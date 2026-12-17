"""Tag each document as correct or as a specific error type."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from laurium.components.confusion import (
    confusion_matrix_df,
    one_vs_rest_table,
)
from laurium.components.eval_metrics import (
    classification_report_df,
    compute_label_metrics,
)

logger = logging.getLogger(__name__)

_BINARY_VALUES = {0, 1}


@dataclass
class FieldEvaluation:
    """Evaluation results for one extracted field.

    Attributes
    ----------
    field : str
        Field name.
    scores : dict
        Overall metric scores.
    report : pd.DataFrame
        Per-label precision, recall, F1 and support.
    confusion : pd.DataFrame
        Confusion matrix (rows true/human, columns predicted/AI).
    one_vs_rest : pd.DataFrame
        Per-label TP/FP/FN/TN counts.
    errors : pd.DataFrame
        One row per document with its ``ai`` and ``human`` labels and an
        ``error_type``; see ``categorise_errors``.
    """

    field: str
    scores: dict
    report: pd.DataFrame
    confusion: pd.DataFrame
    one_vs_rest: pd.DataFrame
    errors: pd.DataFrame


def categorise_errors(
    ai: pd.Series,
    human: pd.Series,
    positive_label: object | None = None,
) -> pd.Series:
    """Label each document with its outcome.

    For binary fields (values all in {0, 1, True, False}, or when
    ``positive_label`` is given) the outcomes are TP, TN, FP (AI positive,
    human negative) and FN (AI negative, human positive). For other fields the
    outcome is "correct" or "human=<x>, ai=<y>".

    Parameters
    ----------
    ai : pd.Series
        AI-assigned labels.
    human : pd.Series
        Human-assigned labels, aligned to ``ai``.
    positive_label : object | None, default=None
        Positive class for binary evaluation. Inferred as 1/True when the data
        is boolean or 0/1 and left unset otherwise.

    Returns
    -------
    pd.Series
        Outcome per document, with the index of ``ai``.
    """
    if positive_label is None and set(ai) | set(human) <= _BINARY_VALUES:
        positive_label = 1
    if positive_label is not None:
        ai_pos = ai == positive_label
        human_pos = human == positive_label
        outcome = pd.Series("TN", index=ai.index)
        outcome[ai_pos & human_pos] = "TP"
        outcome[ai_pos & ~human_pos] = "FP"
        outcome[~ai_pos & human_pos] = "FN"
        return outcome
    wrong = ai != human
    outcome = pd.Series("correct", index=ai.index)
    outcome[wrong] = (
        "human=" + human[wrong].astype(str) + ", ai=" + ai[wrong].astype(str)
    )
    return outcome


def evaluate_extraction(
    df: pd.DataFrame,
    fields: dict[str, tuple[str, str]],
    text_col: str = "text",
    metrics: list[str] | None = None,
    average: str = "macro",
    positive_labels: dict[str, object] | None = None,
) -> dict[str, FieldEvaluation]:
    """Evaluate AI labels against human labels for one or more fields.

    Parameters
    ----------
    df : pd.DataFrame
        One row per document, holding the text and label columns.
    fields : dict[str, tuple[str, str]]
        Field name mapped to its (ai_column, human_column). Multiple fields
        are evaluated independently.
    text_col : str, default="text"
        Column holding the document text.
    metrics : list[str] | None, default=None
        Metrics to compute. Defaults to accuracy, precision, recall and f1.
    average : str, default="macro"
        Averaging for precision, recall and f1.
    positive_labels : dict[str, object] | None, default=None
        Optional per-field positive class for FP/FN tagging.

    Returns
    -------
    dict[str, FieldEvaluation]
        Results keyed by field name. Rows missing either label are dropped
        for that field and logged.

    Raises
    ------
    ValueError
        If a field has no rows with both labels.
    """
    metrics = metrics or ["accuracy", "precision", "recall", "f1"]
    positive_labels = positive_labels or {}
    results = {}
    for field, (ai_col, human_col) in fields.items():
        pair = df[[text_col, ai_col, human_col]].dropna(
            subset=[ai_col, human_col]
        )
        if pair.empty:
            raise ValueError(f"No rows with both labels for field {field!r}")
        dropped = len(df) - len(pair)
        if dropped:
            logger.warning(f"missing labels field={field} dropped={dropped}")
        human = pair[human_col]
        ai = pair[ai_col]
        labels = sorted(set(human) | set(ai), key=str)
        errors = pd.DataFrame(
            {
                "text": pair[text_col],
                "ai": ai,
                "human": human,
                "error_type": categorise_errors(
                    ai, human, positive_labels.get(field)
                ),
            }
        )
        results[field] = FieldEvaluation(
            field=field,
            scores=compute_label_metrics(
                human.tolist(), ai.tolist(), metrics, average, labels
            ),
            report=classification_report_df(
                human.tolist(), ai.tolist(), labels
            ),
            confusion=confusion_matrix_df(
                human.tolist(), ai.tolist(), labels
            ),
            one_vs_rest=one_vs_rest_table(
                human.tolist(), ai.tolist(), labels
            ),
            errors=errors,
        )
    return results
