"""Tests for agreement metrics between labellers."""

import math

import pandas as pd
import pytest

from laurium.labelling import metrics
from laurium.labelling.fields import FieldSpec

OUTPUT_COLUMNS = [
    "field",
    "labeller_a",
    "labeller_b",
    "n_shared",
    "percent_agreement",
    "cohen_kappa",
]


def test_cohen_kappa_textbook_example():
    """A 2x2 table with 20 yes/yes, 5 yes/no, 10 no/yes and 15 no/no.

    Observed agreement is 0.7. Expected agreement is
    0.5 * 0.6 + 0.5 * 0.4 = 0.5. Kappa is (0.7 - 0.5) / 0.5 = 0.4.
    """
    a = ["yes"] * 25 + ["no"] * 25
    b = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15

    assert metrics.cohen_kappa(a, b) == pytest.approx(0.4)


def test_cohen_kappa_three_categories():
    """Kappa with three integer categories matches a hand calculation.

    Observed agreement is 5/6. Marginal counts are a: {1: 2, 2: 2, 3: 2}
    and b: {1: 3, 2: 2, 3: 1}, so expected agreement is
    (2*3 + 2*2 + 2*1) / 36 = 1/3. Kappa is (5/6 - 1/3) / (2/3) = 0.75.
    """
    a = [1, 1, 2, 2, 3, 3]
    b = [1, 1, 2, 2, 1, 3]

    assert metrics.cohen_kappa(a, b) == pytest.approx(0.75)


def test_cohen_kappa_perfect_agreement():
    """Identical labels with more than one category give kappa of 1."""
    assert metrics.cohen_kappa(
        [True, False, True], [True, False, True]
    ) == pytest.approx(1.0)


def test_cohen_kappa_total_disagreement():
    """Opposite binary labels with balanced margins give kappa of -1."""
    assert metrics.cohen_kappa(["a", "b"], ["b", "a"]) == pytest.approx(-1)


def test_cohen_kappa_empty_is_nan():
    """Empty input gives NaN."""
    assert math.isnan(metrics.cohen_kappa([], []))


def test_cohen_kappa_single_category_is_nan():
    """When both labellers always use one category, kappa is NaN."""
    assert math.isnan(metrics.cohen_kappa(["x", "x"], ["x", "x"]))


def test_cohen_kappa_ignores_items_with_a_missing_label():
    """Items where either labeller has no label are not used."""
    assert metrics.cohen_kappa(["a", "b", None], ["a", "b", "a"]) == 1.0
    assert (
        metrics.cohen_kappa(["a", pd.NA, "b", "b"], ["a", "b", math.nan, "b"])
        == 1.0
    )
    assert math.isnan(metrics.cohen_kappa([None, "a"], ["a", None]))


def test_cohen_kappa_length_mismatch_raises():
    """Sequences of different lengths raise a ValueError."""
    with pytest.raises(ValueError, match="same length"):
        metrics.cohen_kappa([1, 2], [1])


@pytest.fixture()
def specs():
    """Return a categorical field and a free-text field."""
    return [
        FieldSpec(name="sentiment", kind="literal", values=["pos", "neg"]),
        FieldSpec(name="summary", kind="str"),
    ]


def _rows(labeller, rows):
    """Build label rows for one labeller from (id, sentiment, summary)."""
    return [
        {
            "id": item_id,
            "labeller": labeller,
            "skipped": False,
            "sentiment": sentiment,
            "summary": summary,
            "note": "",
            "labelled_at": "2026-01-01T00:00:00Z",
        }
        for item_id, sentiment, summary in rows
    ]


def test_pairwise_agreement_two_labellers(specs):
    """Agreement and kappa are computed per field for each pair."""
    labels = pd.DataFrame(
        _rows("bob", [(1, "pos", "a"), (2, "neg", "b"), (3, "pos", "c")])
        + _rows("amy", [(1, "pos", "a"), (2, "neg", "x"), (3, "neg", "c")])
    )

    result = metrics.pairwise_agreement(labels, specs)

    assert list(result.columns) == OUTPUT_COLUMNS
    assert result["field"].tolist() == ["sentiment", "summary"]
    assert result["labeller_a"].tolist() == ["amy", "amy"]
    assert result["labeller_b"].tolist() == ["bob", "bob"]
    assert result["n_shared"].tolist() == [3, 3]
    assert result["percent_agreement"].tolist() == pytest.approx(
        [200 / 3, 200 / 3]
    )
    # amy: pos, neg, neg. bob: pos, neg, pos.
    # Observed 2/3. Expected (1/3)(2/3) + (2/3)(1/3) = 4/9.
    # Kappa = (2/3 - 4/9) / (5/9) = 0.4.
    assert result.loc[0, "cohen_kappa"] == pytest.approx(0.4)
    assert math.isnan(result.loc[1, "cohen_kappa"])


def test_pairwise_agreement_perfect(specs):
    """Identical labels give 100 percent agreement and kappa of 1."""
    rows = [(1, "pos", "a"), (2, "neg", "b")]
    labels = pd.DataFrame(_rows("amy", rows) + _rows("bob", rows))

    result = metrics.pairwise_agreement(labels, specs)

    assert result["percent_agreement"].tolist() == [100.0, 100.0]
    assert result.loc[0, "cohen_kappa"] == pytest.approx(1.0)


def test_pairwise_agreement_excludes_skipped_and_missing(specs):
    """Skipped rows and missing values are not shared items."""
    labels = pd.DataFrame(
        _rows("amy", [(1, "pos", "a"), (2, "neg", None), (3, "pos", "c")])
        + _rows("bob", [(1, "pos", "a"), (2, "neg", "b"), (3, "neg", "c")])
    )
    bob_item_3 = (labels["labeller"] == "bob") & (labels["id"] == 3)
    labels.loc[bob_item_3, "skipped"] = True

    result = metrics.pairwise_agreement(labels, specs)

    assert result["n_shared"].tolist() == [2, 1]
    assert result["percent_agreement"].tolist() == [100.0, 100.0]


def test_pairwise_agreement_no_shared_items(specs):
    """Labellers with no shared items get zero counts and NaN metrics."""
    labels = pd.DataFrame(
        _rows("amy", [(1, "pos", "a")]) + _rows("bob", [(2, "pos", "a")])
    )

    result = metrics.pairwise_agreement(labels, specs)

    assert result["n_shared"].tolist() == [0, 0]
    assert result["percent_agreement"].isna().all()
    assert result["cohen_kappa"].isna().all()


def test_pairwise_agreement_three_labellers_order(specs):
    """Rows are sorted by spec order, then labeller_a, then labeller_b."""
    rows = [(1, "pos", "a"), (2, "neg", "b")]
    labels = pd.DataFrame(
        _rows("cat", rows) + _rows("amy", rows) + _rows("bob", rows)
    )

    result = metrics.pairwise_agreement(labels, specs)

    pairs = list(
        result[["field", "labeller_a", "labeller_b"]].itertuples(
            index=False, name=None
        )
    )
    assert pairs == [
        ("sentiment", "amy", "bob"),
        ("sentiment", "amy", "cat"),
        ("sentiment", "bob", "cat"),
        ("summary", "amy", "bob"),
        ("summary", "amy", "cat"),
        ("summary", "bob", "cat"),
    ]


def test_pairwise_agreement_bool_field_gets_kappa():
    """Bool fields are categorical, so they get a kappa value."""
    spec = FieldSpec(name="urgent", kind="bool")
    labels = pd.DataFrame(
        {
            "id": [1, 2, 1, 2],
            "labeller": ["amy", "amy", "bob", "bob"],
            "skipped": [False] * 4,
            "urgent": [True, False, True, False],
        }
    )

    result = metrics.pairwise_agreement(labels, [spec])

    assert result.loc[0, "cohen_kappa"] == pytest.approx(1.0)


def test_pairwise_agreement_single_labeller_is_empty(specs):
    """Fewer than two labellers give an empty table."""
    labels = pd.DataFrame(_rows("amy", [(1, "pos", "a")]))

    result = metrics.pairwise_agreement(labels, specs)

    assert result.empty
    assert list(result.columns) == OUTPUT_COLUMNS


def test_pairwise_agreement_given_labellers_include_those_without_rows(
    specs,
):
    """Labellers passed in but with no rows appear with n_shared of 0."""
    labels = pd.DataFrame(_rows("amy", [(1, "pos", "a")]))

    result = metrics.pairwise_agreement(labels, specs, ["bob", "amy"])

    pairs = result[["labeller_a", "labeller_b"]].drop_duplicates()
    assert pairs.values.tolist() == [["amy", "bob"]]
    assert result["n_shared"].tolist() == [0, 0]


def test_pairwise_agreement_labeller_with_only_skips(specs):
    """A labeller whose rows are all skipped still appears in pairs."""
    labels = pd.DataFrame(
        _rows("amy", [(1, "pos", "a")]) + _rows("bob", [(1, "pos", "a")])
    )
    labels.loc[labels["labeller"] == "bob", "skipped"] = True

    result = metrics.pairwise_agreement(labels, specs)

    assert result["n_shared"].tolist() == [0, 0]
    assert result["percent_agreement"].isna().all()


def test_pairwise_agreement_duplicate_rows_raise(specs):
    """Two rows for the same item and labeller raise a ValueError."""
    labels = pd.DataFrame(
        _rows("amy", [(1, "pos", "a"), (1, "neg", "a")])
        + _rows("bob", [(1, "pos", "a")])
    )

    with pytest.raises(ValueError, match="at most one row"):
        metrics.pairwise_agreement(labels, specs)
