"""Tests for assigning records to labellers."""

import math

import pytest

from laurium.labelling import LabellingError
from laurium.labelling.assign import assign_records, overlap_only_labellers

IDS = [f"{i:06d}" for i in range(20)]


def test_single_labeller_gets_every_record_once():
    """With one labeller and no overlap, every record is assigned once."""
    df = assign_records(IDS, ["alice"], overlap=0.0, seed=0)
    assert list(df.columns) == [
        "record_id",
        "labeller_id",
        "is_overlap",
        "position",
    ]
    assert sorted(df["record_id"]) == IDS
    assert set(df["labeller_id"]) == {"alice"}
    assert not df["is_overlap"].any()


def test_positions_are_a_permutation_per_labeller():
    """Each labeller's positions are 0..n-1."""
    df = assign_records(IDS, ["a", "b", "c"], overlap=0.2, seed=3)
    for _, group in df.groupby("labeller_id"):
        assert sorted(group["position"]) == list(range(len(group)))


def test_same_seed_same_assignment_and_different_seed_differs():
    """Assignment is reproducible from the seed."""
    a = assign_records(IDS, ["a", "b"], overlap=0.3, seed=7)
    b = assign_records(IDS, ["a", "b"], overlap=0.3, seed=7)
    c = assign_records(IDS, ["a", "b"], overlap=0.3, seed=8)
    assert a.equals(b)
    assert not a.equals(c)


@pytest.mark.parametrize("n", [1, 7, 100])
@pytest.mark.parametrize("n_labellers", [1, 2, 3, 20])
@pytest.mark.parametrize("p", [0, 0.1, 0.5, 1])
def test_assignment_invariants(n, n_labellers, p):
    """Overlap size, coverage and balance hold for all inputs."""
    ids = [str(i) for i in range(n)]
    labellers = [f"l{i}" for i in range(n_labellers)]
    df = assign_records(ids, labellers, overlap=p, seed=42)

    k = math.floor(p * n + 0.5)
    per_record = df.groupby("record_id")["labeller_id"].nunique()
    overlap_ids = set(df.loc[df["is_overlap"], "record_id"])

    assert len(overlap_ids) == k
    assert set(per_record.index) == set(ids)
    for rid, count in per_record.items():
        assert count == (n_labellers if rid in overlap_ids else 1)

    totals = df.groupby("labeller_id").size().reindex(labellers, fill_value=0)
    assert totals.max() - totals.min() <= 1


def test_overlap_zero_and_one():
    """p=0 shares nothing; p=1 shares everything."""
    none = assign_records(IDS, ["a", "b"], overlap=0, seed=0)
    assert not none["is_overlap"].any()
    assert none["record_id"].is_unique
    every = assign_records(IDS, ["a", "b"], overlap=1, seed=0)
    assert every["is_overlap"].all()
    assert len(every) == 2 * len(IDS)


def test_hundred_records_three_labellers():
    """The quickstart example gives 10 shared and 40 each."""
    ids = [str(i) for i in range(100)]
    df = assign_records(ids, ["alice", "bob", "carol"], overlap=0.1, seed=42)
    assert df.loc[df["is_overlap"], "record_id"].nunique() == 10
    assert df.groupby("labeller_id").size().tolist() == [40, 40, 40]


@pytest.mark.parametrize("p", [-0.1, 1.5, float("nan"), True])
def test_invalid_overlap_rejected(p):
    """Overlap must be a number between 0 and 1."""
    with pytest.raises(LabellingError, match="overlap"):
        assign_records(IDS, ["a"], overlap=p, seed=0)


def test_invalid_labellers_rejected():
    """Labellers must be non-empty and unique."""
    with pytest.raises(LabellingError, match="labeller"):
        assign_records(IDS, [], overlap=0, seed=0)
    with pytest.raises(LabellingError, match="labeller"):
        assign_records(IDS, ["a", "a"], overlap=0, seed=0)


def test_overlap_only_labellers_flagged():
    """Labellers with no non-overlap records are reported."""
    df = assign_records(["1", "2", "3"], ["a", "b", "c"], overlap=0.34, seed=0)
    assert len(overlap_only_labellers(df)) == 1
    balanced = assign_records(IDS, ["a", "b"], overlap=0.1, seed=0)
    assert overlap_only_labellers(balanced) == []
    everything = assign_records(IDS, ["a", "b"], overlap=1, seed=0)
    assert overlap_only_labellers(everything) == []
