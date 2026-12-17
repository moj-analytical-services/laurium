"""Tests for assigning texts to labellers."""

import pandas as pd
import pytest

from laurium.labelling import assign


def _ids_for(assignments: pd.DataFrame, labeller: str) -> list:
    return assignments.loc[assignments["labeller"] == labeller, "id"].tolist()


def test_no_overlap_splits_ids_evenly():
    """Without overlap every id goes to exactly one labeller."""
    ids = list(range(10))
    result = assign.assign_items(ids, ["a", "b", "c"], seed=1)

    assert list(result.columns) == ["id", "labeller", "is_overlap"]
    assert sorted(result["id"]) == ids
    sizes = result["labeller"].value_counts()
    assert sizes.max() - sizes.min() <= 1
    assert not result["is_overlap"].any()


def test_overlap_items_go_to_every_labeller_first():
    """Overlap ids are given to all labellers, at the start of each queue."""
    ids = [f"t{i}" for i in range(20)]
    result = assign.assign_items(ids, ["a", "b"], overlap_fraction=0.1)

    overlap_ids = set(result.loc[result["is_overlap"], "id"])
    assert len(overlap_ids) == 2
    for labeller in ["a", "b"]:
        queue = _ids_for(result, labeller)
        assert set(queue[:2]) == overlap_ids
    other = result.loc[~result["is_overlap"]]
    assert sorted(other["id"]) == sorted(set(ids) - overlap_ids)
    assert not other["id"].duplicated().any()


def test_full_overlap_gives_every_id_to_every_labeller():
    """With overlap_fraction=1 every labeller labels every id."""
    ids = [3, 1, 2]
    result = assign.assign_items(ids, ["a", "b"], overlap_fraction=1.0)

    assert sorted(_ids_for(result, "a")) == [1, 2, 3]
    assert sorted(_ids_for(result, "b")) == [1, 2, 3]
    assert result["is_overlap"].all()


def test_same_seed_gives_same_result_and_keeps_id_types():
    """The split can be repeated with the same seed."""
    ids = list(range(50))
    first = assign.assign_items(ids, ["a", "b"], 0.2, seed=7)
    second = assign.assign_items(ids, ["a", "b"], 0.2, seed=7)
    other = assign.assign_items(ids, ["a", "b"], 0.2, seed=8)

    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(other)
    assert all(type(item) is int for item in first["id"].tolist())


def test_more_labellers_than_ids():
    """Some labellers get no ids when there are too few ids."""
    result = assign.assign_items([1, 2], ["a", "b", "c"])

    assert sorted(result["id"]) == [1, 2]
    assert _ids_for(result, "c") == []


@pytest.mark.parametrize(
    ("ids", "labellers", "overlap_fraction", "message"),
    [
        ([], ["a"], 0.0, "at least one id"),
        ([1, 1], ["a"], 0.0, "unique"),
        ([1], [], 0.0, "at least one labeller"),
        ([1], ["a", "a"], 0.0, "unique"),
        ([1], ["a"], -0.1, "between 0 and 1"),
        ([1], ["a"], 1.5, "between 0 and 1"),
        ([1], ["../a"], 0.0, "not a valid labeller name"),
        ([1], [""], 0.0, "not a valid labeller name"),
    ],
)
def test_bad_inputs_raise(ids, labellers, overlap_fraction, message):
    """Invalid inputs raise ValueError with a clear message."""
    with pytest.raises(ValueError, match=message):
        assign.assign_items(ids, labellers, overlap_fraction)
