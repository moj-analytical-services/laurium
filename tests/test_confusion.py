"""Test confusion matrix helpers."""

import pandas as pd
import pytest

from laurium.components.confusion import (
    confusion_matrix_df,
    multifield_confusion,
    one_vs_rest_table,
)


def test_confusion_matrix_df_binary_counts(sentiment_df: pd.DataFrame) -> None:
    """Test binary matrix: rows human, columns AI."""
    matrix = confusion_matrix_df(
        sentiment_df["human_label"], sentiment_df["ai_label"]
    )

    assert matrix.to_numpy().tolist() == [[3, 2], [2, 3]]
    assert list(matrix.index) == ["0", "1"]
    assert matrix.index.name == "true"
    assert matrix.columns.name == "predicted"


def test_confusion_matrix_df_keeps_unseen_label_as_zero() -> None:
    """Test an explicit label absent from the data gets a zero row/column."""
    matrix = confusion_matrix_df(
        ["a", "b"], ["a", "b"], labels=["a", "b", "c"]
    )

    assert matrix.loc["c"].tolist() == [0, 0, 0]
    assert matrix["c"].tolist() == [0, 0, 0]


def test_confusion_matrix_df_normalize_true_rows_sum_to_one() -> None:
    """Test row normalisation."""
    matrix = confusion_matrix_df(
        ["a", "a", "b", "b"], ["a", "b", "b", "b"], normalize="true"
    )

    assert matrix.to_numpy().tolist() == [[0.5, 0.5], [0.0, 1.0]]


def test_one_vs_rest_table_multiclass() -> None:
    """Test per-label TP/FP/FN/TN against hand counts."""
    table = one_vs_rest_table(
        ["hr", "it", "it", "legal", "hr", "legal"],
        ["hr", "it", "legal", "legal", "it", "legal"],
    )

    assert table.loc["it"].tolist() == [1, 1, 1, 3]
    assert table.loc["legal"].tolist() == [2, 1, 0, 3]
    assert table.loc["hr"].tolist() == [1, 0, 1, 4]


def test_multifield_confusion_one_matrix_per_field(
    email_df: pd.DataFrame,
) -> None:
    """Test each field gets its own matrix and missing rows are skipped."""
    email_df.loc[0, "department_ai"] = None

    result = multifield_confusion(
        email_df,
        {
            "department": ("department_ai", "department_human"),
            "sentiment": ("sentiment_ai", "sentiment_human"),
        },
    )

    assert set(result) == {"department", "sentiment"}
    assert result["department"].to_numpy().sum() == 5
    assert result["sentiment"].to_numpy().sum() == 6
    assert pytest.approx(result["sentiment"].loc["neutral", "negative"]) == 2
    assert result["sentiment"].loc["neutral", "neutral"] == 0
