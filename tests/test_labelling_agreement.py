"""Test inter-annotator agreement and consensus for human labelling."""

import math

import numpy as np
import pandas as pd
import pytest

from laurium.labelling.agreement import (
    agreement_report,
    cohens_kappa,
    consensus,
    fleiss_kappa,
    percent_agreement,
)
from laurium.labelling.schema import FieldSpec

# Fleiss (1971) worked example from Wikipedia: 10 items, 14 raters,
# 5 categories; P_bar = 0.378, P_e = 0.213, kappa = 0.210.
WIKIPEDIA_FLEISS_COUNTS = [
    [0, 0, 0, 0, 14],
    [0, 2, 6, 4, 2],
    [0, 0, 3, 5, 6],
    [0, 3, 9, 2, 0],
    [2, 2, 8, 1, 1],
    [7, 7, 0, 0, 0],
    [3, 2, 6, 3, 0],
    [2, 5, 3, 2, 2],
    [6, 5, 2, 1, 0],
    [0, 2, 2, 3, 7],
]


def _ratings_from_counts(counts: list[list[int]]) -> pd.DataFrame:
    """Expand category counts per item into an items x raters matrix."""
    rows = [
        [category for category, n in enumerate(row) for _ in range(n)]
        for row in counts
    ]
    return pd.DataFrame(rows)


def _labels(rows: list[dict]) -> pd.DataFrame:
    """Build long-format labels, defaulting ``skipped`` to False."""
    return pd.DataFrame([{"skipped": False, **row} for row in rows])


def test_fleiss_kappa_matches_wikipedia_example():
    """Fleiss' kappa reproduces the published worked example."""
    ratings = _ratings_from_counts(WIKIPEDIA_FLEISS_COUNTS)
    assert fleiss_kappa(ratings) == pytest.approx(0.210, abs=5e-4)
    assert percent_agreement(ratings) == pytest.approx(0.378, abs=5e-4)


def test_fleiss_kappa_varying_raters_per_item():
    """Missing ratings are ignored and single-rated items dropped."""
    ratings = pd.DataFrame(
        {
            "a": ["x", "x", "y", "x"],
            "b": ["x", "y", "y", None],
            "c": [None, "y", np.nan, None],
        }
    )
    # Items 1-3 used; P_i = 1, 1/3, 1 so P_bar = 7/9.
    # Pooled proportions: x = 3/7, y = 4/7 so P_e = 25/49.
    expected = (7 / 9 - 25 / 49) / (1 - 25 / 49)
    assert fleiss_kappa(ratings) == pytest.approx(expected)
    assert percent_agreement(ratings) == pytest.approx(7 / 9)


def test_kappas_undefined_when_single_category_used():
    """Kappa is NaN when every rating is the same category."""
    ratings = pd.DataFrame({"a": ["x", "x"], "b": ["x", "x"]})
    assert math.isnan(fleiss_kappa(ratings))
    assert math.isnan(cohens_kappa(["x", "x"], ["x", "x"]))
    assert percent_agreement(ratings) == 1.0


def test_no_items_with_two_ratings_gives_nan():
    """Without any item rated twice, agreement is undefined."""
    ratings = pd.DataFrame({"a": ["x", None], "b": [None, "y"]})
    assert math.isnan(percent_agreement(ratings))
    assert math.isnan(fleiss_kappa(ratings))


def test_cohens_kappa_matches_wikipedia_example():
    """20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no gives kappa 0.4."""
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohens_kappa(a, b) == pytest.approx(0.4)


def test_cohens_kappa_ignores_missing_and_checks_length():
    """Incomplete pairs are dropped and lengths must match."""
    assert cohens_kappa(["a", "b", None], ["a", "b", "a"]) == 1.0
    with pytest.raises(ValueError, match="different lengths"):
        cohens_kappa(["a"], ["a", "b"])


def test_agreement_report_choice_and_skipped_rows():
    """Skipped rows and single-labelled items are excluded."""
    fields = [FieldSpec("sentiment", "choice", options=("pos", "neg"))]
    labels = _labels(
        [
            {"item_id": 1, "labeller": "a", "sentiment": "pos"},
            {"item_id": 1, "labeller": "b", "sentiment": "pos"},
            {"item_id": 2, "labeller": "a", "sentiment": "neg"},
            {"item_id": 2, "labeller": "b", "sentiment": "pos"},
            {"item_id": 3, "labeller": "a", "sentiment": "neg"},
            {"item_id": 3, "labeller": "b", "sentiment": "neg"},
            # Skipped label would otherwise disagree on item 3
            {
                "item_id": 3,
                "labeller": "c",
                "sentiment": None,
                "skipped": True,
            },
            # Only one label: excluded
            {"item_id": 4, "labeller": "c", "sentiment": "pos"},
        ]
    )
    report = agreement_report(labels, fields)
    row = report.iloc[0]
    assert row["field"] == "sentiment"
    assert row["option"] is None
    assert row["n_items"] == 3
    assert row["n_labellers"] == 2
    assert row["percent_agreement"] == pytest.approx(2 / 3)
    # Cohen: p_o = 2/3, a = (pos 1, neg 2), b = (pos 2, neg 1),
    # p_e = 4/9, kappa = (2/3 - 4/9) / (5/9) = 0.4
    assert row["mean_cohens_kappa"] == pytest.approx(0.4)
    # Fleiss: P_bar = 2/3, pooled pos = neg = 1/2, P_e = 1/2
    assert row["fleiss_kappa"] == pytest.approx(1 / 3)
    assert math.isnan(row["mean_abs_difference"])


def test_agreement_report_multi_choice_numeric_and_text():
    """Multi-choice options, numbers and text are reported appropriately."""
    fields = [
        FieldSpec("topics", "multi_choice", options=("x", "y")),
        FieldSpec("score", "integer"),
        FieldSpec("note", "text", required=False),
    ]
    labels = _labels(
        [
            {
                "item_id": "i1",
                "labeller": "a",
                "topics": ["x", "y"],
                "score": 1,
                "note": "ok ",
            },
            {
                "item_id": "i1",
                "labeller": "b",
                "topics": ["y", "x"],
                "score": 3,
                "note": "ok",
            },
            {
                "item_id": "i2",
                "labeller": "a",
                "topics": None,
                "score": 2,
                "note": "fine",
            },
            {
                "item_id": "i2",
                "labeller": "b",
                "topics": ["y"],
                "score": 2,
                "note": None,
            },
        ]
    )
    report = agreement_report(labels, fields)
    assert list(zip(report["field"], report["option"], strict=True)) == [
        ("topics", "x"),
        ("topics", "y"),
        ("score", None),
        ("note", None),
    ]
    topic_x, topic_y, score, note = (row for _, row in report.iterrows())
    assert topic_x["percent_agreement"] == 1.0
    assert topic_y["percent_agreement"] == 0.5
    assert score["percent_agreement"] == 0.5
    assert score["mean_abs_difference"] == 1.0
    # Text compared after stripping whitespace; empty disagrees with "fine"
    assert note["percent_agreement"] == 0.5
    assert math.isnan(note["fleiss_kappa"])
    assert math.isnan(note["mean_cohens_kappa"])
    assert math.isnan(note["mean_abs_difference"])


def test_agreement_report_without_overlap():
    """Fields are still reported when no item has two labels."""
    fields = [FieldSpec("flag", "boolean")]
    labels = _labels([{"item_id": 1, "labeller": "a", "flag": True}])
    report = agreement_report(labels, fields)
    assert report["n_items"].tolist() == [0]
    assert (
        report[["percent_agreement", "mean_cohens_kappa"]]
        .isna()
        .all(axis=None)
    )


def test_consensus_majority_ties_and_single_labels():
    """Strict majorities win, ties give None and skipped rows are ignored."""
    fields = [
        FieldSpec("sentiment", "choice", options=("pos", "neg", "neu")),
        FieldSpec("topics", "multi_choice", options=("x", "y", "z")),
        FieldSpec("score", "number"),
    ]
    labels = _labels(
        [
            {
                "item_id": 1,
                "labeller": "a",
                "sentiment": "pos",
                "topics": ["z", "x"],
                "score": 1.0,
            },
            {
                "item_id": 1,
                "labeller": "b",
                "sentiment": "pos",
                "topics": ["x"],
                "score": 1.0,
            },
            {
                "item_id": 1,
                "labeller": "c",
                "sentiment": "neg",
                "topics": ["y", "z"],
                "score": 2.0,
            },
            # Tie on sentiment
            {
                "item_id": 2,
                "labeller": "a",
                "sentiment": "pos",
                "topics": ["y"],
                "score": 3.0,
            },
            {
                "item_id": 2,
                "labeller": "b",
                "sentiment": "neg",
                "topics": ["y"],
                "score": 3.0,
            },
            # Single non-skipped label
            {
                "item_id": 3,
                "labeller": "a",
                "sentiment": "neu",
                "topics": ["y"],
                "score": 0.5,
            },
            {
                "item_id": 3,
                "labeller": "b",
                "sentiment": None,
                "topics": None,
                "score": None,
                "skipped": True,
            },
            # Only skipped labels: omitted
            {
                "item_id": 4,
                "labeller": "a",
                "sentiment": None,
                "topics": None,
                "score": None,
                "skipped": True,
            },
        ]
    )
    result = consensus(labels, fields)
    assert list(result.columns) == [
        "item_id",
        "n_labels",
        "sentiment",
        "topics",
        "score",
        "agreed",
    ]
    assert result["item_id"].tolist() == [1, 2, 3]
    assert result["n_labels"].tolist() == [3, 2, 1]
    assert result["sentiment"].tolist() == ["pos", None, "neu"]
    assert result["topics"].tolist() == [["x", "z"], ["y"], ["y"]]
    assert result["score"].tolist() == [1.0, 3.0, 0.5]
    assert result["agreed"].tolist() == [False, False, True]


def test_consensus_agreed_when_unanimous():
    """Agreement requires every field to match, comparing by value."""
    fields = [
        FieldSpec("topics", "multi_choice", options=("x", "y")),
        FieldSpec("count", "integer"),
    ]
    labels = _labels(
        [
            {"item_id": 1, "labeller": "a", "topics": ["x", "y"], "count": 2},
            {
                "item_id": 1,
                "labeller": "b",
                "topics": ["y", "x"],
                "count": 2.0,
            },
        ]
    )
    result = consensus(labels, fields)
    assert result["agreed"].tolist() == [True]
    assert result["topics"].tolist() == [["x", "y"]]
    assert result["count"].tolist() == [2]


def test_mean_abs_difference_is_exact_for_large_integers():
    """Integers beyond float precision still differ by exactly 1."""
    fields = [FieldSpec("n", "integer")]
    labels = pd.DataFrame(
        {
            "item_id": ["1", "1"],
            "labeller": ["a", "b"],
            "skipped": [False, False],
            "n": [2**53, 2**53 + 1],
        }
    )
    assert agreement_report(labels, fields).loc[0, "mean_abs_difference"] == 1
