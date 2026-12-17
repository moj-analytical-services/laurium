"""Tests for src/laurium/labelling/export.py."""

from __future__ import annotations

import pandas as pd

from laurium.labelling.export import long_table, wide_table
from laurium.labelling.storage import open_storage

SCHEMA = {"sentiment": str, "urgency": int}


def test_wide_table_has_schema_field_columns(make_shared_job, make_record):
    """The wide table has the ID, text, labeller, status and schema fields."""
    job = make_shared_job(SCHEMA, 1, ["ann"])
    record = make_record("r0", "ann", {"sentiment": "positive", "urgency": 3})

    table = wide_table(job, [record])

    expected = pd.DataFrame(
        {
            "row_id": ["r0"],
            "text": ["text r0"],
            "labeller": ["ann"],
            "status": ["labelled"],
            "sentiment": pd.Series(["positive"], dtype=object),
            "urgency": pd.Series([3], dtype=object),
        }
    )
    pd.testing.assert_frame_equal(table, expected)
    assert type(table.loc[0, "urgency"]) is int


def test_wide_table_lists_shared_row_once_per_labeller(
    make_shared_job, make_record
):
    """A shared row appears once per labeller, in input order."""
    job = make_shared_job(SCHEMA, 2, ["ann", "ben"])
    records = [
        make_record("r1", "ben", {"sentiment": "a", "urgency": 1}),
        make_record("r0", "ann", {"sentiment": "b", "urgency": 2}),
        make_record("r0", "ben", {"sentiment": "c", "urgency": 3}),
    ]

    table = wide_table(job, records)

    assert table[["row_id", "labeller"]].values.tolist() == [
        ["r0", "ann"],
        ["r0", "ben"],
        ["r1", "ben"],
    ]


def test_wide_table_uses_latest_record(make_shared_job, make_record):
    """The wide table uses each labeller's latest record."""
    job = make_shared_job(SCHEMA, 1, ["ann"])
    records = [
        make_record("r0", "ann", {"sentiment": "new", "urgency": 1}, minute=5),
        make_record("r0", "ann", {"sentiment": "old", "urgency": 1}, minute=1),
    ]

    table = wide_table(job, records)

    assert table["sentiment"].tolist() == ["new"]


def test_wide_table_skipped_row_has_empty_fields(make_shared_job, make_record):
    """A skipped row has no field values."""
    job = make_shared_job(SCHEMA, 1, ["ann"])

    table = wide_table(job, [make_record("r0", "ann", {}, "skipped")])

    assert table.loc[0, "status"] == "skipped"
    assert table.loc[0, ["sentiment", "urgency"]].tolist() == [None, None]


def test_wide_table_without_labels_is_empty_with_columns(make_shared_job):
    """With no labels the wide table is empty but has its columns."""
    job = make_shared_job(SCHEMA, 2, ["ann"])

    table = wide_table(job, [])

    assert table.empty
    assert list(table.columns) == [
        "row_id",
        "text",
        "labeller",
        "status",
        "sentiment",
        "urgency",
    ]


def test_long_table_has_row_per_shared_row_labeller_and_field(
    make_shared_job, make_record
):
    """The long table has one row per shared row, labeller and field."""
    job = make_shared_job(SCHEMA, 1, ["ann", "ben"])
    records = [
        make_record("r0", "ann", {"sentiment": "a", "urgency": 1}),
        make_record("r0", "ben", {"urgency": 2}, "unsure"),
    ]

    table = long_table(job, records)

    assert table.values.tolist() == [
        ["r0", "ann", "sentiment", "a", "labelled"],
        ["r0", "ann", "urgency", 1, "labelled"],
        ["r0", "ben", "sentiment", None, "unsure"],
        ["r0", "ben", "urgency", 2, "unsure"],
    ]


def test_long_table_leaves_out_rows_that_are_not_shared(
    tmp_path, make_job, make_record, labelled_values
):
    """Rows only one labeller labels aren't in the long table."""
    job = make_job(open_storage(tmp_path), overlap_fraction=0.0)
    own_row = job.allocation.assigned["ann"][0]

    table = long_table(job, [make_record(own_row, "ann", labelled_values)])

    assert table.empty
