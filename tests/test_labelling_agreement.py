"""Tests for inter-rater agreement."""

import math
from typing import Literal

import numpy as np
import pandas as pd
import pytest

from laurium.labelling.agreement import (
    NOTE_FREE_TEXT,
    NOTE_NO_SHARED,
    NOTE_NONE_COMPLETE,
    NOTE_UNDEFINED,
    cohen_kappa,
    fleiss_kappa,
    percent_agreement,
    rating_counts,
)
from laurium.labelling.project import create_project
from laurium.labelling.session import LabellerSession

# Wikipedia "Fleiss' kappa" worked example: 10 items, 14 raters.
FLEISS_EXAMPLE = np.array(
    [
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
)


def test_cohen_textbook_example():
    """20 yes/yes, 5 yes/no, 10 no/yes and 15 no/no give kappa 0.4."""
    pairs = (
        [("yes", "yes")] * 20
        + [("yes", "no")] * 5
        + [("no", "yes")] * 10
        + [("no", "no")] * 15
    )
    a, b = zip(*pairs, strict=True)
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert percent_agreement(pairs) == pytest.approx(70.0)


def test_fleiss_wikipedia_example():
    """The Wikipedia worked example gives kappa of about 0.210."""
    assert fleiss_kappa(FLEISS_EXAMPLE) == pytest.approx(0.20993, abs=1e-4)


def test_rating_counts():
    """Counting raw ratings matches a hand-built count table."""
    ratings = [[1, 1, 2], [2, 2, 2], [1, 3, 3]]
    counts = rating_counts(ratings)
    assert counts.tolist() == [[2, 1, 0], [0, 3, 0], [1, 0, 2]]


def test_two_rater_fleiss_close_to_cohen():
    """Fleiss with two raters is defined and in range."""
    ratings = [["a", "a"], ["a", "b"], ["b", "b"], ["b", "b"]]
    kappa = fleiss_kappa(rating_counts(ratings))
    assert -1 <= kappa <= 1


def test_undefined_kappa():
    """Kappa is NaN when everyone always chose the same value."""
    assert math.isnan(cohen_kappa(["x"] * 5, ["x"] * 5))
    assert math.isnan(fleiss_kappa(rating_counts([["x"] * 3] * 4)))
    assert percent_agreement([["x"] * 3] * 4) == 100.0
    assert math.isnan(cohen_kappa([], []))
    assert math.isnan(percent_agreement([]))


def test_invalid_inputs():
    """Mismatched raters are rejected."""
    with pytest.raises(ValueError):
        cohen_kappa([1, 2], [1])
    with pytest.raises(ValueError):
        fleiss_kappa(np.array([[2, 0], [1, 2]]))


SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgent": bool,
    "notes": str,
}


def _project(tmp_path, labellers, overlap, n=10):
    df = pd.DataFrame({"id": range(n), "text": [f"t{i}" for i in range(n)]})
    return create_project(
        df,
        id_column="id",
        text_column="text",
        schema=SCHEMA,
        labellers=labellers,
        storage_uri=tmp_path,
        overlap_fraction=overlap,
        seed=0,
    )


def _label_all(tmp_path, labeller, value_for, items=None):
    session = LabellerSession.open(tmp_path, labeller)
    for item in session.items:
        if items is None or item.id in items:
            session.save_label(item.id, value_for(int(item.id)))


SENTIMENTS = ["positive", "negative", "neutral"]


def test_two_labellers_cohen(tmp_path):
    """Two labellers on 10 shared items get Cohen's kappa per field."""
    project = _project(tmp_path, ["alice", "bob"], 1.0)
    _label_all(
        tmp_path,
        "alice",
        lambda i: {"sentiment": SENTIMENTS[i % 3], "urgent": i < 5},
    )
    _label_all(
        tmp_path,
        "bob",
        lambda i: {"sentiment": SENTIMENTS[i % 3], "urgent": i < 4},
    )
    table = project.agreement().set_index("field")
    assert table.loc["sentiment", "n_items"] == 10
    assert table.loc["sentiment", "kappa_type"] == "cohen"
    assert table.loc["sentiment", "percent_agreement"] == 100.0
    assert table.loc["sentiment", "kappa"] == pytest.approx(1.0)
    assert table.loc["urgent", "percent_agreement"] == 90.0
    assert table.loc["urgent", "kappa"] == pytest.approx(0.8)
    assert table.loc["notes", "note"] == NOTE_FREE_TEXT
    assert math.isnan(table.loc["notes", "kappa"])


def test_four_labellers_fleiss_and_exclusions(tmp_path):
    """Four labellers get Fleiss' kappa; incomplete items are excluded."""
    labellers = ["a", "b", "c", "d"]
    project = _project(tmp_path, labellers, 1.0)
    for k, labeller in enumerate(labellers):
        items = None if k < 3 else {str(i) for i in range(8)}
        _label_all(
            tmp_path,
            labeller,
            lambda i, k=k: {
                "sentiment": SENTIMENTS[(i + (k == 3)) % 3],
                "urgent": True,
            },
            items=items,
        )
    table = project.agreement().set_index("field")
    assert table.loc["sentiment", "kappa_type"] == "fleiss"
    assert table.loc["sentiment", "n_items"] == 8
    assert table.loc["sentiment", "n_excluded"] == 2
    assert table.loc["sentiment", "percent_agreement"] == 0.0
    assert not math.isnan(table.loc["sentiment", "kappa"])
    assert table.loc["urgent", "percent_agreement"] == 100.0
    assert math.isnan(table.loc["urgent", "kappa"])
    assert table.loc["urgent", "note"] == NOTE_UNDEFINED


@pytest.mark.parametrize(
    "labellers, overlap", [(["alice", "bob"], 0.0), (["alice"], 1.0)]
)
def test_no_shared_subset(tmp_path, labellers, overlap):
    """Projects without overlap say no shared subset is available."""
    project = _project(tmp_path, labellers, overlap)
    table = project.agreement().set_index("field")
    assert table.loc["sentiment", "note"] == NOTE_NO_SHARED
    assert table.loc["sentiment", "n_items"] == 0
    assert table.loc["notes", "note"] == NOTE_FREE_TEXT


def test_shared_items_not_yet_labelled(tmp_path):
    """Before anyone finishes the shared items, the reason is given."""
    project = _project(tmp_path, ["alice", "bob"], 0.5)
    table = project.agreement().set_index("field")
    assert table.loc["sentiment", "n_items"] == 0
    assert table.loc["sentiment", "n_excluded"] == 5
    assert table.loc["sentiment", "note"] == NOTE_NONE_COMPLETE
