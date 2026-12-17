"""Tests for merging Assignments and measuring agreement."""

from typing import Literal

import pandas as pd
import pytest

from laurium.labelling import (
    create_assignments,
    merge_assignments,
    open_assignment,
)

SCHEMA = {
    "sentiment": Literal["positive", "negative"],
    "urgency": Literal[1, 2, 3],
}


def make_project(location, n=10, labellers=("alice", "bob"), overlap=0.0):
    """Create a project of `n` Records with IDs ``r0`` ... and texts."""
    create_assignments(
        pd.DataFrame(
            {
                "id": [f"r{i}" for i in range(n)],
                "text": [f"t{i}" for i in range(n)],
            }
        ),
        SCHEMA,
        {},
        labellers=list(labellers),
        location=location,
        text_column="text",
        id_column="id",
        overlap=overlap,
        seed=0,
    )


def test_merge_gives_one_row_per_record_and_labeller(tmp_path):
    """Partly done work merges into a long table plus progress."""
    make_project(tmp_path, n=10)
    alice = open_assignment(tmp_path, "alice")
    first, second, third = alice.records[:3]
    alice.submit(first.id, {"sentiment": "positive", "urgency": 1})
    alice.submit(second.id, {"sentiment": "negative", "urgency": 3})
    alice.skip(third.id, reason="Not English")

    merged = merge_assignments(tmp_path)

    labels = merged.labels.set_index("id")
    assert list(merged.labels.columns) == [
        "id",
        "labeller",
        "sentiment",
        "urgency",
        "skipped",
        "skip_reason",
        "timestamp",
    ]
    assert len(labels) == 3
    assert labels.loc[first.id, ["sentiment", "urgency"]].tolist() == [
        "positive",
        1,
    ]
    assert labels.loc[third.id, "skipped"]
    assert labels.loc[third.id, "skip_reason"] == "Not English"
    assert pd.isna(labels.loc[third.id, "sentiment"])
    assert set(labels["labeller"]) == {"alice"}

    progress = merged.progress.set_index("labeller")
    assert progress.loc["alice"].to_dict() == {
        "assigned": 5,
        "labelled": 2,
        "skipped": 1,
        "remaining": 2,
    }
    assert progress.loc["bob"].to_dict() == {
        "assigned": 5,
        "labelled": 0,
        "skipped": 0,
        "remaining": 5,
    }


def label_everything(location, labellers=("alice", "bob")):
    """Label every Record; values depend only on the Record's number."""
    for name in labellers:
        assignment = open_assignment(location, name)
        for record in assignment.records:
            n = int(record.id[1:])
            assignment.submit(
                record.id,
                {
                    "sentiment": "positive" if n % 2 else "negative",
                    "urgency": n % 3 + 1,
                },
            )


def test_wide_table_has_one_row_per_labelled_record(tmp_path):
    """Without overlap, the issue's wide shape is produced; Skips dropped."""
    make_project(tmp_path, n=4)
    label_everything(tmp_path)
    alice = open_assignment(tmp_path, "alice")
    skipped = alice.records[0]
    alice.skip(skipped.id)

    wide = merge_assignments(tmp_path).to_wide()

    expected = pd.DataFrame(
        {
            "id": ["r0", "r1", "r2", "r3"],
            "text": ["t0", "t1", "t2", "t3"],
            "sentiment": ["negative", "positive", "negative", "positive"],
            "urgency": [1, 2, 3, 1],
        }
    )
    expected = expected[expected["id"] != skipped.id]
    pd.testing.assert_frame_equal(
        wide.sort_values("id").reset_index(drop=True),
        expected.reset_index(drop=True),
        check_dtype=False,
    )


def test_wide_table_refuses_overlap_records_unless_excluded(tmp_path):
    """Overlap Subset Records have several values, so need a decision."""
    make_project(tmp_path, n=10, overlap=0.2)
    label_everything(tmp_path)
    merged = merge_assignments(tmp_path)

    with pytest.raises(ValueError, match="2 Records"):
        merged.to_wide()

    wide = merged.to_wide(on_overlap="exclude")
    shared = set(merged.labels["id"][merged.labels["id"].duplicated()])
    assert len(wide) == 8
    assert not shared & set(wide["id"])


def make_overlap_project(location, n, labellers, schema):
    """Create a project where every Labeller labels all `n` Records."""
    create_assignments(
        pd.DataFrame({"id": list(range(n)), "text": ["x"] * n}),
        schema,
        {},
        labellers=list(labellers),
        location=location,
        text_column="text",
        id_column="id",
        overlap=1.0,
        seed=0,
    )


def submit_all(location, labeller, values_by_id):
    """Submit `values_by_id[record_id]` for every Record in an Assignment."""
    assignment = open_assignment(location, labeller)
    for record_id, values in values_by_id.items():
        assignment.submit(record_id, values)


def test_agreement_for_two_labellers_is_cohens_kappa(tmp_path):
    """Wikipedia's Cohen's kappa example: 50 Records, kappa = 0.4."""
    make_overlap_project(
        tmp_path, 50, ["a", "b"], {"answer": Literal["yes", "no"]}
    )
    # (a, b) pairs: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no.
    pairs = (
        [("yes", "yes")] * 20
        + [("yes", "no")] * 5
        + [("no", "yes")] * 10
        + [("no", "no")] * 15
    )
    submit_all(
        tmp_path, "a", {i: {"answer": a} for i, (a, _) in enumerate(pairs)}
    )
    submit_all(
        tmp_path, "b", {i: {"answer": b} for i, (_, b) in enumerate(pairs)}
    )

    row = (
        merge_assignments(tmp_path)
        .agreement()
        .set_index("field")
        .loc["answer"]
    )

    assert row["method"] == "cohen"
    assert row["kappa"] == pytest.approx(0.4)
    assert row["percent_agreement"] == pytest.approx(0.7)
    assert row["n_records"] == 50


def test_agreement_for_three_or_more_labellers_is_fleiss_kappa(tmp_path):
    """Wikipedia's Fleiss' kappa example: 14 raters, kappa = 0.210."""
    # How many of the 14 raters chose each of categories 1-5, per Record.
    table = [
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
    labellers = [f"rater{j}" for j in range(14)]
    make_overlap_project(
        tmp_path, 10, labellers, {"category": Literal[1, 2, 3, 4, 5]}
    )
    choices = [
        [c + 1 for c, count in enumerate(row) for _ in range(count)]
        for row in table
    ]
    for j, name in enumerate(labellers):
        submit_all(
            tmp_path,
            name,
            {i: {"category": choices[i][j]} for i in range(10)},
        )

    row = (
        merge_assignments(tmp_path)
        .agreement()
        .set_index("field")
        .loc["category"]
    )

    assert row["method"] == "fleiss"
    assert row["kappa"] == pytest.approx(0.210, abs=5e-4)
    assert row["percent_agreement"] == pytest.approx(0.1)


def test_agreement_uses_only_overlap_records_everyone_labelled(tmp_path):
    """Skipped and unfinished Records are excluded; Skips are counted."""
    schema = {
        "sentiment": Literal["positive", "negative"],
        "topics": list[Literal["billing", "login"]],
        "note": str,
    }
    make_overlap_project(tmp_path, 4, ["a", "b", "c"], schema)
    same = {
        "sentiment": "positive",
        "topics": ["billing", "login"],
        "note": "x",
    }
    reordered = same | {"topics": ["login", "billing"]}
    for name in ("a", "b", "c"):
        assignment = open_assignment(tmp_path, name)
        assignment.submit(0, reordered if name == "b" else same)
        assignment.submit(1, same | {"note": name})
        if name == "c":
            assignment.skip(2)
        else:
            assignment.submit(2, same)
            assignment.submit(3, same)

    result = merge_assignments(tmp_path).agreement().set_index("field")

    assert result["n_records"].tolist() == [2, 2, 2]
    assert result["n_skipped"].tolist() == [1, 1, 1]
    assert pd.isna(result.loc["topics", "method"])
    assert pd.isna(result.loc["topics", "kappa"])
    assert result.loc["topics", "percent_agreement"] == 1.0
    assert result.loc["note", "percent_agreement"] == 0.5


def test_agreement_needs_an_overlap_subset(tmp_path):
    """Without overlap there is nothing to compare."""
    make_project(tmp_path, n=4)
    label_everything(tmp_path)

    with pytest.raises(ValueError, match="no Overlap Subset"):
        merge_assignments(tmp_path).agreement()


def test_int_fields_get_kappa_treating_each_value_as_a_category(tmp_path):
    """Worked example: agree on 3 of 4; chance agreement 0.5; kappa 0.5."""
    make_overlap_project(tmp_path, 4, ["a", "b"], {"rating": int})
    submit_all(
        tmp_path, "a", {i: {"rating": v} for i, v in enumerate([1, 1, 2, 2])}
    )
    submit_all(
        tmp_path, "b", {i: {"rating": v} for i, v in enumerate([1, 2, 2, 2])}
    )

    row = (
        merge_assignments(tmp_path)
        .agreement()
        .set_index("field")
        .loc["rating"]
    )

    assert row["method"] == "cohen"
    assert row["kappa"] == pytest.approx(0.5)
