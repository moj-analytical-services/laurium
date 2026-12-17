"""Tests for label table helpers."""

from typing import Literal

import pandas as pd
import pytest

from laurium.labelling import fields, labels

TIME = pd.Timestamp("2026-01-01T12:00:00Z")


@pytest.fixture()
def specs():
    """Return specs for a two-field schema."""
    return fields.schema_to_specs(
        {"urgency": Literal[1, 2, 3], "action_required": bool}, {}
    )


def test_empty_labels_has_columns_and_nullable_types(specs):
    """An empty table has the standard columns and nullable types."""
    table = labels.empty_labels(specs)

    assert list(table.columns) == [
        "id",
        "labeller",
        "skipped",
        "note",
        "labelled_at",
        "urgency",
        "action_required",
    ]
    assert table.empty
    assert str(table["urgency"].dtype) == "Int64"
    assert str(table["action_required"].dtype) == "boolean"


def test_upsert_adds_then_replaces_label(specs):
    """A second label for the same id replaces the first."""
    table = labels.empty_labels(specs)
    table = labels.upsert_label(
        table,
        specs,
        7,
        "ann",
        {"urgency": 1, "action_required": True},
        skipped=False,
        note="",
        labelled_at=TIME,
    )
    table = labels.upsert_label(
        table,
        specs,
        8,
        "ann",
        None,
        skipped=True,
        note=" unclear ",
        labelled_at=TIME,
    )
    table = labels.upsert_label(
        table,
        specs,
        7,
        "ann",
        {"urgency": 3, "action_required": False},
        skipped=False,
        note="changed",
        labelled_at=TIME,
    )

    assert table["id"].tolist() == [8, 7]
    first = table.set_index("id").loc[7]
    assert first["urgency"] == 3
    assert not first["action_required"]
    assert first["note"] == "changed"
    skipped = table.set_index("id").loc[8]
    assert skipped["skipped"]
    assert pd.isna(skipped["urgency"])
    assert skipped["note"] == "unclear"
    assert str(table["urgency"].dtype) == "Int64"


def test_upsert_stores_empty_note_as_missing(specs):
    """An empty note is stored as a missing value."""
    table = labels.upsert_label(
        labels.empty_labels(specs),
        specs,
        1,
        "ann",
        {"urgency": 2, "action_required": True},
        skipped=False,
        note="  ",
        labelled_at=TIME,
    )

    assert pd.isna(table.loc[0, "note"])


def test_upsert_rejects_invalid_values(specs):
    """Invalid values are not saved."""
    with pytest.raises(ValueError):
        labels.upsert_label(
            labels.empty_labels(specs),
            specs,
            1,
            "ann",
            {"urgency": 4, "action_required": True},
            skipped=False,
            note="",
            labelled_at=TIME,
        )
