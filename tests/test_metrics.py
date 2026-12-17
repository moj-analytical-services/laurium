"""Test metric computation helpers."""

import numpy as np
import pandas as pd
import pytest

from laurium.components.eval_metrics import (
    classification_report_df,
    compute_label_metrics,
    compute_metrics,
)


@pytest.fixture(name="imperfect_multiclass_eval_pred")
def imperfect_multiclass_eval_pred_fixture() -> tuple[np.ndarray, np.ndarray]:
    """Create multiclass logits and labels with known scores."""
    logits = np.array(
        [
            [0.8, 0.1, 0.1],
            [0.8, 0.1, 0.1],
            [0.8, 0.1, 0.1],
            [0.4, 0.1, 0.5],
            [0.1, 0.8, 0.1],
            [0.1, 0.8, 0.1],
            [0.1, 0.2, 0.7],
            [0.6, 0.3, 0.1],
            [0.3, 0.5, 0.2],
            [0.1, 0.2, 0.7],
        ]
    )
    labels = np.array(
        [
            0,  # predicted 0, true 0
            0,  # predicted 0, true 0
            0,  # predicted 0, true 0
            0,  # predicted 2, true 0
            1,  # predicted 1, true 1
            1,  # predicted 1, true 1
            1,  # predicted 2, true 1
            0,  # predicted 0, true 0
            2,  # predicted 1, true 2
            2,  # predicted 2, true 2
        ]
    )

    # Confusion matrix:
    # [[4, 0, 1],
    #  [0, 2, 1],
    #  [0, 1, 1]]

    return logits, labels


@pytest.fixture(name="perfect_multiclass_eval_pred")
def perfect_multiclass_eval_pred_fixture() -> tuple[np.ndarray, np.ndarray]:
    """Create multiclass logits and labels with perfect scores."""
    logits = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.05, 0.05, 0.9],
        ]
    )
    labels = np.array([0, 1, 2])

    return logits, labels


def test_compute_metrics_accuracy_perfect_predictions(
    perfect_multiclass_eval_pred: tuple[np.ndarray, np.ndarray],
) -> None:
    """Test accuracy score on perfect predictions."""
    result = compute_metrics(perfect_multiclass_eval_pred, ["accuracy"])

    assert result["accuracy"] == pytest.approx(1.0)


def test_compute_metrics_accuracy_imperfect_predictions(
    imperfect_multiclass_eval_pred: tuple[np.ndarray, np.ndarray],
) -> None:
    """Test accuracy score on imperfect predictions."""
    result = compute_metrics(imperfect_multiclass_eval_pred, ["accuracy"])

    assert result["accuracy"] == pytest.approx(7 / 10)


def test_compute_metrics_non_accuracy_uses_defaults(
    imperfect_multiclass_eval_pred: tuple[np.ndarray, np.ndarray],
) -> None:
    """Test non-accuracy metrics using default config and averaging values."""
    result = compute_metrics(imperfect_multiclass_eval_pred, ["f1"])

    assert result["f1"] == pytest.approx(88 / 135)


def test_compute_metrics_mixed_metric_list_merges_results(
    imperfect_multiclass_eval_pred: tuple[np.ndarray, np.ndarray],
) -> None:
    """Test result dictionary contains values from all requested metrics."""
    result = compute_metrics(
        imperfect_multiclass_eval_pred, ["accuracy", "f1"]
    )

    assert set(result) == {"accuracy", "f1"}
    assert result["accuracy"] == pytest.approx(7 / 10)
    assert result["f1"] == pytest.approx(88 / 135)


@pytest.mark.parametrize(
    ["average", "expected_f1"],
    [
        ("macro", 88 / 135),
        ("micro", 7 / 10),
        ("weighted", 163 / 225),
    ],
)
def test_compute_metrics_f1_average_variants(
    imperfect_multiclass_eval_pred: tuple[np.ndarray, np.ndarray],
    average: str,
    expected_f1: float,
) -> None:
    """Test that averaging strategies return expected scores."""
    result = compute_metrics(
        imperfect_multiclass_eval_pred,
        ["f1"],
        config_name="multiclass",
        average=average,
    )

    assert result["f1"] == pytest.approx(expected_f1)


def test_compute_metrics_bad_metric(
    imperfect_multiclass_eval_pred: tuple[np.ndarray, np.ndarray],
) -> None:
    """Test compute_metrics with bad metric."""
    with pytest.raises(ValueError, match="Unsupported metrics"):
        compute_metrics(
            imperfect_multiclass_eval_pred, ["non_existent_metric"]
        )


def test_compute_metrics_bad_labels() -> None:
    """Test compute_metrics with bad labels."""
    logits = np.array(
        [
            [0.9, 0.05, 0.05],
            [0.05, 0.9, 0.05],
            [0.05, 0.05, 0.9],
        ]
    )
    labels = np.array([0, "hi", 2])
    with pytest.raises(ValueError):
        compute_metrics((logits, labels), ["accuracy"])


def test_compute_metrics_mismatched_logits() -> None:
    """Test compute_metrics with bad logits."""
    logits = np.array([0.2] * 4).reshape(2, 2)
    labels = np.array([0, 1, 2])
    with pytest.raises(ValueError):
        compute_metrics((logits, labels), ["accuracy"])


def test_compute_metrics_average_none_returns_per_label(
    imperfect_multiclass_eval_pred: tuple[np.ndarray, np.ndarray],
) -> None:
    """Test per-label recall matches the confusion matrix rows."""
    result = compute_metrics(
        imperfect_multiclass_eval_pred, ["recall"], average="none"
    )

    assert result["recall"] == pytest.approx([4 / 5, 2 / 3, 1 / 2])


def test_compute_label_metrics_binary_sentiment(
    sentiment_df: pd.DataFrame,
) -> None:
    """Test binary metrics from 3 TP, 2 FP, 2 FN, 3 TN."""
    result = compute_label_metrics(
        sentiment_df["human_label"],
        sentiment_df["ai_label"],
        ["accuracy", "precision", "recall", "f1", "cohen_kappa"],
        average="macro",
    )

    assert result["accuracy"] == pytest.approx(0.6)
    assert result["precision"] == pytest.approx(0.6)
    assert result["recall"] == pytest.approx(0.6)
    assert result["f1"] == pytest.approx(0.6)
    assert result["cohen_kappa"] == pytest.approx(0.2)


def test_compute_label_metrics_balanced_and_mcc(
    sentiment_df: pd.DataFrame,
) -> None:
    """Test balanced accuracy and Matthews correlation."""
    result = compute_label_metrics(
        sentiment_df["human_label"],
        sentiment_df["ai_label"],
        ["balanced_accuracy", "matthews_corrcoef"],
    )

    assert result["balanced_accuracy"] == pytest.approx(0.6)
    assert result["matthews_corrcoef"] == pytest.approx(0.2)


def test_compute_label_metrics_zero_division_is_zero() -> None:
    """Test a label never predicted scores 0 precision rather than warning."""
    result = compute_label_metrics(
        ["a", "b"],
        ["a", "a"],
        ["precision"],
        average="none",
        labels=["a", "b"],
    )

    assert result["precision"] == pytest.approx([0.5, 0.0])


def test_compute_label_metrics_unknown_metric_raises() -> None:
    """Test unsupported metric names are rejected."""
    with pytest.raises(ValueError, match="Unsupported metrics"):
        compute_label_metrics([0, 1], [0, 1], ["bleu"])


def test_classification_report_df_includes_unpredicted_label() -> None:
    """Test per-label rows, support and average rows."""
    report = classification_report_df(
        ["a", "a", "b", "c"], ["a", "b", "b", "b"], labels=["a", "b", "c"]
    )

    assert list(report.index) == ["a", "b", "c", "macro avg", "weighted avg"]
    assert report.loc["c", "recall"] == 0
    assert report.loc["c", "support"] == 1
    assert report.loc["b", "precision"] == pytest.approx(1 / 3)
    assert report.loc["a", "f1"] == pytest.approx(2 / 3)
