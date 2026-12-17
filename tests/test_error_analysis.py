"""Test error categorisation and extraction evaluation."""

import pandas as pd
import pytest

from laurium.components.error_analysis import (
    categorise_errors,
    evaluate_extraction,
)

FIELDS = {
    "department": ("department_ai", "department_human"),
    "sentiment": ("sentiment_ai", "sentiment_human"),
    "action": ("action_ai", "action_human"),
}


def test_categorise_errors_binary_int(sentiment_df: pd.DataFrame) -> None:
    """Test TP/FP/FN/TN tagging for 0/1 labels."""
    outcome = categorise_errors(
        sentiment_df["ai_label"], sentiment_df["human_label"]
    )

    assert outcome.value_counts().to_dict() == {
        "TP": 3,
        "TN": 3,
        "FP": 2,
        "FN": 2,
    }
    assert outcome[3] == "FN"
    assert outcome[6] == "FP"


def test_categorise_errors_binary_bool() -> None:
    """Test boolean labels are treated as binary."""
    outcome = categorise_errors(
        pd.Series([True, True, False]), pd.Series([True, False, True])
    )

    assert outcome.tolist() == ["TP", "FP", "FN"]


def test_categorise_errors_positive_label_string() -> None:
    """Test an explicit positive label for string classes."""
    outcome = categorise_errors(
        pd.Series(["pos", "neg"]),
        pd.Series(["neg", "neg"]),
        positive_label="pos",
    )

    assert outcome.tolist() == ["FP", "TN"]


def test_categorise_errors_multiclass_names_the_mismatch() -> None:
    """Test multiclass outcomes are correct or a human/ai pair."""
    outcome = categorise_errors(
        pd.Series(["a", "b", "c"]), pd.Series(["a", "a", "c"])
    )

    assert outcome.tolist() == ["correct", "human=a, ai=b", "correct"]


def test_evaluate_extraction_binary_sentiment(
    sentiment_df: pd.DataFrame,
) -> None:
    """Test scores, matrix and error rows for a single binary field."""
    result = evaluate_extraction(
        sentiment_df, {"sentiment": ("ai_label", "human_label")}
    )["sentiment"]

    assert result.scores["accuracy"] == pytest.approx(0.6)
    assert result.confusion.to_numpy().tolist() == [[3, 2], [2, 3]]
    assert result.one_vs_rest.loc["1"].tolist() == [3, 2, 2, 3]
    fp_text = result.errors.query("error_type == 'FP'")["text"].tolist()
    assert fp_text == ["review 6", "review 7"]


def test_evaluate_extraction_multi_field_email(
    email_df: pd.DataFrame,
) -> None:
    """Test each field is evaluated independently with its own error types."""
    result = evaluate_extraction(email_df, FIELDS)

    assert set(result) == set(FIELDS)
    assert result["department"].scores["accuracy"] == pytest.approx(4 / 6)
    assert result["department"].errors["error_type"].tolist() == [
        "correct",
        "correct",
        "human=it, ai=legal",
        "correct",
        "human=hr, ai=it",
        "correct",
    ]
    assert result["action"].errors["error_type"].tolist() == [
        "TP",
        "TN",
        "FN",
        "TN",
        "FP",
        "TP",
    ]
    assert result["sentiment"].confusion.loc["neutral"].tolist() == [2, 0, 0]
    assert result["sentiment"].report.loc["neutral", "recall"] == 0


def test_evaluate_extraction_drops_missing_labels(
    email_df: pd.DataFrame,
) -> None:
    """Test rows missing a label are excluded for that field only."""
    email_df.loc[0, "department_human"] = None

    result = evaluate_extraction(email_df, FIELDS)

    assert len(result["department"].errors) == 5
    assert len(result["sentiment"].errors) == 6


def test_evaluate_extraction_no_labelled_rows_raises() -> None:
    """Test a field with no usable rows is rejected with a clear error."""
    df = pd.DataFrame({"text": [], "ai": [], "human": []})

    with pytest.raises(ValueError, match="No rows with both labels"):
        evaluate_extraction(df, {"f": ("ai", "human")})
