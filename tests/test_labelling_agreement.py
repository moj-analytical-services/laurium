"""Tests for inter-rater agreement statistics."""

from typing import Literal

import pandas as pd
import pytest

from laurium.labelling.agreement import (
    REPORT_COLUMNS,
    agreement_report,
    cohen_kappa,
    fleiss_kappa,
    percent_agreement,
)
from laurium.labelling.schema import schema_to_fields

# Wikipedia "Fleiss' kappa" worked example: 10 records, 14 raters,
# 5 categories; kappa = 0.210.
FLEISS_COUNTS = [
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


def _expand(counts):
    return [[c for c, n in enumerate(row) for _ in range(n)] for row in counts]


def test_percent_agreement_pairs():
    """Agreement is the mean share of agreeing pairs per record."""
    assert percent_agreement([["a", "a"], ["a", "b"]]) == pytest.approx(50)
    assert percent_agreement([["a", "a", "b"]]) == pytest.approx(100 / 3)


def test_percent_agreement_ignores_single_values():
    """Records with fewer than two values are skipped."""
    assert percent_agreement([["a"], ["a", "a"]]) == pytest.approx(100)
    assert percent_agreement([["a"], []]) is None


def test_cohen_kappa_textbook():
    """Wikipedia example: po=0.7, pe=0.5 gives kappa 0.4."""
    pairs = (
        [("y", "y")] * 20
        + [("y", "n")] * 5
        + [("n", "y")] * 10
        + [("n", "n")] * 15
    )
    a, b = zip(*pairs, strict=True)
    assert cohen_kappa(list(a), list(b)) == pytest.approx(0.4)


def test_cohen_kappa_edge_cases():
    """Perfect, total disagreement and single-category cases."""
    assert cohen_kappa([0, 1, 0], [0, 1, 0]) == pytest.approx(1.0)
    assert cohen_kappa([0, 1], [1, 0]) == pytest.approx(-1.0)
    assert cohen_kappa([1, 1], [1, 1]) is None
    assert cohen_kappa([], []) is None
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])


def test_cohen_kappa_types_are_distinct():
    """1, True and "1" are different categories."""
    assert cohen_kappa([1, True], [1, True]) == pytest.approx(1.0)
    assert cohen_kappa([1, "1"], ["1", 1]) == pytest.approx(-1.0)


def test_fleiss_kappa_textbook():
    """Wikipedia example gives kappa 0.210."""
    assert fleiss_kappa(_expand(FLEISS_COUNTS)) == pytest.approx(
        0.2099, abs=1e-3
    )


def test_fleiss_kappa_edge_cases():
    """Perfect agreement is 1; one category or no records is undefined."""
    assert fleiss_kappa([["a"] * 3, ["b"] * 3]) == pytest.approx(1.0)
    assert fleiss_kappa([["a"] * 3, ["a"] * 3]) is None
    assert fleiss_kappa([]) is None
    with pytest.raises(ValueError):
        fleiss_kappa([["a", "a"], ["a"]])


def _collected(rows):
    return pd.DataFrame(
        rows,
        columns=["record_id", "labeller_id", "is_overlap", "status", "tone"],
    )


FIELDS = schema_to_fields({"tone": Literal["pos", "neg"]})


def test_report_treats_flagged_and_unlabelled_as_missing():
    """Only labelled overlap answers count towards agreement."""
    collected = _collected(
        [
            ("r1", "alice", True, "labelled", "pos"),
            ("r1", "bob", True, "labelled", "pos"),
            ("r2", "alice", True, "labelled", "pos"),
            ("r2", "bob", True, "flagged", None),
            ("r3", "alice", True, "labelled", "neg"),
            ("r3", "bob", True, "labelled", "neg"),
            ("r4", "alice", True, "unlabelled", None),
            ("r4", "bob", True, "labelled", "pos"),
            ("r5", "alice", False, "labelled", "neg"),
        ]
    )
    report = agreement_report(collected, FIELDS)
    assert list(report.columns) == REPORT_COLUMNS
    row = report.iloc[0]
    assert row["field"] == "tone"
    assert row["statistic"] == "cohen_kappa"
    assert row["n_records_pairwise"] == 2
    assert row["n_records_kappa"] == 2
    assert row["percent_agreement"] == pytest.approx(100.0)
    assert row["kappa"] == pytest.approx(1.0)
    assert pd.isna(row["note"])


@pytest.mark.parametrize(
    ("rows", "note"),
    [
        ([("r1", "alice", True, "labelled", "pos")], "Fewer than two"),
        (
            [
                ("r1", "alice", False, "labelled", "pos"),
                ("r2", "bob", False, "labelled", "pos"),
            ],
            "No overlap records",
        ),
        (
            [
                ("r1", "alice", True, "labelled", "pos"),
                ("r1", "bob", True, "flagged", None),
            ],
            "two or more labellers",
        ),
        (
            [
                ("r1", "alice", True, "labelled", "pos"),
                ("r1", "bob", True, "labelled", "pos"),
            ],
            "undefined",
        ),
    ],
)
def test_report_notes(rows, note):
    """Missing statistics come with an explanatory note, not an error."""
    row = agreement_report(_collected(rows), FIELDS).iloc[0]
    assert note in row["note"]
    assert pd.isna(row["kappa"])


def test_report_three_labellers_uses_fleiss_on_complete_records():
    """Fleiss' kappa uses only records labelled by every labeller."""
    rows = []
    for rid, values in {
        "r1": ["pos", "pos", "pos"],
        "r2": ["neg", "neg", "neg"],
        "r3": ["pos", "neg", None],
    }.items():
        for lab, value in zip(["a", "b", "c"], values, strict=True):
            status = "labelled" if value else "unlabelled"
            rows.append((rid, lab, True, status, value))
    row = agreement_report(_collected(rows), FIELDS).iloc[0]
    assert row["statistic"] == "fleiss_kappa"
    assert row["n_records_pairwise"] == 3
    assert row["n_records_kappa"] == 2
    assert row["kappa"] == pytest.approx(1.0)
    assert row["percent_agreement"] == pytest.approx(200 / 3)
