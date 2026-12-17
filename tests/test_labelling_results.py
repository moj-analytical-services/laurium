"""Tests for loading and combining human labels."""

from typing import Literal

import pandas as pd
import pytest

from laurium.labelling import fields, labels, results, storage

TIME = pd.Timestamp("2026-01-01T12:00:00Z")


@pytest.fixture()
def specs():
    """Return specs for a two-field schema."""
    return fields.schema_to_specs(
        {"sentiment": Literal["positive", "negative"], "urgency": int}, {}
    )


def _labels(specs, rows):
    """Build a long label table from (id, labeller, values) tuples."""
    tables = [
        labels.upsert_label(
            labels.empty_labels(specs),
            specs,
            item_id,
            labeller,
            values,
            skipped=values is None,
            note="",
            labelled_at=TIME,
        )
        for item_id, labeller, values in rows
    ]
    return labels.coerce_labels(pd.concat(tables), specs)


def test_combine_labels_majority_vote(specs):
    """Each field takes the most common value; a tie gives missing."""
    table = _labels(
        specs,
        [
            (1, "ann", {"sentiment": "negative", "urgency": 5}),
            (1, "bob", {"sentiment": "negative", "urgency": 4}),
            (1, "cat", {"sentiment": "positive", "urgency": 4}),
            (2, "ann", {"sentiment": "positive", "urgency": 1}),
            (2, "bob", {"sentiment": "negative", "urgency": 1}),
            (2, "cat", None),
            (3, "ann", {"sentiment": "positive", "urgency": 2}),
            (4, "bob", None),
        ],
    )

    combined = results.combine_labels(table, specs).set_index("id")

    assert list(combined.columns) == ["n_labels", "sentiment", "urgency"]
    assert combined.loc[1, "sentiment"] == "negative"
    assert combined.loc[1, "urgency"] == 4
    assert combined.loc[1, "n_labels"] == 3
    assert pd.isna(combined.loc[2, "sentiment"])
    assert combined.loc[2, "urgency"] == 1
    assert combined.loc[2, "n_labels"] == 2
    assert combined.loc[3, "sentiment"] == "positive"
    assert combined.loc[4, "n_labels"] == 0
    assert pd.isna(combined.loc[4, "urgency"])
    assert str(combined["urgency"].dtype) == "Int64"
    assert combined.index.tolist() == [1, 2, 3, 4]


def test_combine_labels_keeps_a_field_named_used():
    """A field called 'used' keeps its own values."""
    specs = fields.schema_to_specs({"used": Literal["yes", "no"]}, {})
    table = _labels(
        specs,
        [
            (1, "ann", {"used": "no"}),
            (1, "bob", {"used": "no"}),
            (2, "ann", None),
        ],
    )

    combined = results.combine_labels(table, specs).set_index("id")

    assert combined.loc[1, "used"] == "no"
    assert combined.loc[1, "n_labels"] == 2
    assert pd.isna(combined.loc[2, "used"])
    assert combined.loc[2, "n_labels"] == 0


def test_combine_labels_rejects_duplicate_rows(specs):
    """Two rows for the same id and labeller are an error."""
    row = (1, "ann", {"sentiment": "negative", "urgency": 5})
    table = _labels(specs, [row, row])

    with pytest.raises(ValueError, match="at most one row"):
        results.combine_labels(table, specs)


def test_combine_labels_empty(specs):
    """An empty label table gives an empty result."""
    combined = results.combine_labels(labels.empty_labels(specs), specs)

    assert combined.empty
    assert list(combined.columns) == ["id", "n_labels", "sentiment", "urgency"]


def test_load_labels_and_agreement(tmp_path, specs):
    """Labels from all labellers are loaded and compared."""
    data = pd.DataFrame({"text": ["a", "b", "c", "d"]})
    config = storage.create_labelling_project(
        data=data,
        schema={"sentiment": Literal["positive", "negative"], "urgency": int},
        descriptions={},
        labellers=["ann", "bob", "cat"],
        project_path=tmp_path,
        overlap_fraction=0.5,
    )
    table = _labels(
        specs,
        [
            (0, "ann", {"sentiment": "negative", "urgency": 5}),
            (0, "bob", {"sentiment": "negative", "urgency": 4}),
        ],
    )
    storage.save_labeller_labels(
        tmp_path, config, "ann", table[table["labeller"] == "ann"]
    )
    storage.save_labeller_labels(
        tmp_path, config, "bob", table[table["labeller"] == "bob"]
    )

    loaded = results.load_labels(tmp_path)
    assert sorted(loaded["labeller"]) == ["ann", "bob"]

    report = results.agreement_report(tmp_path)
    ann_bob = report[
        (report["labeller_a"] == "ann") & (report["labeller_b"] == "bob")
    ].set_index("field")
    assert ann_bob.loc["sentiment", "percent_agreement"] == 100
    assert ann_bob.loc["urgency", "percent_agreement"] == 0
    assert set(report["labeller_b"]) == {"bob", "cat"}
