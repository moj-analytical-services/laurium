"""Tests for src/laurium/labelling/agreement.py."""

from __future__ import annotations

from typing import Literal

import pandas as pd
import pytest

from laurium.labelling.agreement import agreement

# Fleiss' worked example: 10 subjects, 14 raters, 5 categories, kappa 0.210.
# Each row counts how many raters chose each category for one subject.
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


def _labelled(make_record, answers, field="answer"):
    """Build records from a mapping of row ID to each labeller's answer."""
    return [
        make_record(row_id, labeller, {field: value})
        for row_id, by_labeller in answers.items()
        for labeller, value in by_labeller.items()
    ]


def test_two_labellers_match_cohen_worked_example(
    make_shared_job, make_record
):
    """Two labellers reproduce the Cohen's kappa worked example."""
    # 20 both yes, 5 ann yes and ben no, 10 ann no and ben yes, 15 both no.
    pairs = [("yes", "yes")] * 20 + [("yes", "no")] * 5
    pairs += [("no", "yes")] * 10 + [("no", "no")] * 15
    job = make_shared_job({"answer": Literal["yes", "no"]}, 50, ["ann", "ben"])
    answers = {
        f"r{index}": {"ann": ann, "ben": ben}
        for index, (ann, ben) in enumerate(pairs)
    }

    result = agreement(job, _labelled(make_record, answers)).iloc[0]

    assert result["method"] == "cohen"
    assert result["kappa"] == pytest.approx(0.4)
    assert (result["n_rows"], result["n_excluded"]) == (50, 0)


def test_many_labellers_match_fleiss_worked_example(
    make_shared_job, make_record
):
    """Fourteen labellers reproduce Fleiss' worked example."""
    labellers = [f"l{index}" for index in range(14)]
    job = make_shared_job({"answer": Literal[1, 2, 3, 4, 5]}, 10, labellers)
    answers = {}
    for index, counts in enumerate(FLEISS_COUNTS):
        choices = [
            category
            for category, count in zip(range(1, 6), counts, strict=True)
            for _ in range(count)
        ]
        answers[f"r{index}"] = dict(zip(labellers, choices, strict=True))

    result = agreement(job, _labelled(make_record, answers)).iloc[0]

    assert result["method"] == "fleiss"
    assert result["kappa"] == pytest.approx(0.210, abs=5e-4)


def test_bool_field_is_scored(make_shared_job, make_record):
    """A bool field gets a kappa."""
    job = make_shared_job({"answer": bool}, 3, ["ann", "ben"])
    answers = {
        "r0": {"ann": True, "ben": True},
        "r1": {"ann": False, "ben": False},
        "r2": {"ann": True, "ben": True},
    }

    result = agreement(job, _labelled(make_record, answers)).iloc[0]

    assert result["kappa"] == pytest.approx(1.0)


def test_multi_select_scores_each_option(make_shared_job, make_record):
    """Each multi-select option gets its own yes/no kappa."""
    job = make_shared_job(
        {"answer": list[Literal["a", "b"]]}, 2, ["ann", "ben"]
    )
    answers = {
        "r0": {"ann": ["a"], "ben": ["a", "b"]},
        "r1": {"ann": [], "ben": ["b"]},
    }

    table = agreement(job, _labelled(make_record, answers))

    assert table["option"].tolist() == ["a", "b"]
    assert table["kappa"].tolist() == pytest.approx([1.0, 0.0])


def test_skipped_and_unsure_rows_are_left_out_and_counted(
    make_shared_job, make_record
):
    """Skipped and unsure rows are left out and counted."""
    job = make_shared_job({"answer": Literal["x", "y"]}, 5, ["ann", "ben"])
    answers = {
        f"r{index}": {"ann": value, "ben": value}
        for index, value in enumerate(["x", "y", "x"])
    }
    records = _labelled(make_record, answers) + [
        make_record("r3", "ann", {"answer": "x"}),
        make_record("r3", "ben", {}, "skipped"),
        make_record("r4", "ann", {"answer": "y"}, "unsure"),
        make_record("r4", "ben", {"answer": "x"}),
    ]

    result = agreement(job, records).iloc[0]

    assert (result["n_rows"], result["n_excluded"]) == (3, 2)
    assert result["kappa"] == pytest.approx(1.0)


def test_later_skip_replaces_earlier_label(make_shared_job, make_record):
    """A later skip replaces a label for agreement."""
    job = make_shared_job({"answer": Literal["x", "y"]}, 3, ["ann", "ben"])
    answers = {
        f"r{index}": {"ann": value, "ben": value}
        for index, value in enumerate(["x", "y", "x"])
    }
    records = _labelled(make_record, answers) + [
        make_record("r2", "ann", {}, "skipped", minute=5)
    ]

    result = agreement(job, records).iloc[0]

    assert (result["n_rows"], result["n_excluded"]) == (2, 1)


def test_fewer_than_two_usable_rows_gives_missing_score(
    make_shared_job, make_record
):
    """With fewer than two usable rows, kappa is missing with a reason."""
    job = make_shared_job({"answer": Literal["x", "y"]}, 3, ["ann", "ben"])
    answers = {"r0": {"ann": "x", "ben": "y"}}

    result = agreement(job, _labelled(make_record, answers)).iloc[0]

    assert pd.isna(result["kappa"])
    assert (
        result["reason"] == "fewer than two shared rows labelled by everyone"
    )
    assert (result["n_rows"], result["n_excluded"]) == (1, 2)


def test_identical_answers_give_missing_score(make_shared_job, make_record):
    """When every answer is the same, kappa is missing with a reason."""
    job = make_shared_job({"answer": Literal["x", "y"]}, 2, ["a", "b", "c"])
    answers = {
        row_id: {"a": "x", "b": "x", "c": "x"} for row_id in ["r0", "r1"]
    }

    result = agreement(job, _labelled(make_record, answers)).iloc[0]

    assert pd.isna(result["kappa"])
    assert "undefined" in result["reason"]


def test_one_labeller_gives_missing_score(make_shared_job, make_record):
    """With one labeller, kappa is missing with a reason."""
    job = make_shared_job({"answer": Literal["x", "y"]}, 2, ["ann"])
    answers = {"r0": {"ann": "x"}, "r1": {"ann": "y"}}

    result = agreement(job, _labelled(make_record, answers)).iloc[0]

    assert pd.isna(result["kappa"])
    assert result["method"] is None
    assert result["reason"] == "fewer than two labellers"


@pytest.mark.parametrize("kind", [str, int, float])
def test_free_text_and_numeric_fields_have_no_score(
    make_shared_job, make_record, kind
):
    """Free-text and numeric fields aren't scored."""
    job = make_shared_job({"answer": kind}, 2, ["ann", "ben"])
    value = kind(1)
    answers = {row: {"ann": value, "ben": value} for row in ["r0", "r1"]}

    result = agreement(job, _labelled(make_record, answers)).iloc[0]

    assert pd.isna(result["kappa"])
    assert result["method"] is None
    assert "aren't scored" in result["reason"]
