"""Tests for assigning items to labellers."""

from collections import Counter

import pytest

from laurium.labelling.assignment import Assignment, assign

IDS = [f"item-{i:03d}" for i in range(100)]
LABELLERS = ["alice", "bob", "carol", "dan"]


def _counts(assignment: Assignment) -> Counter:
    return Counter(i for order in assignment.orders.values() for i in order)


def test_ten_percent_overlap_split():
    """10% of items go to everyone, the rest split 23/23/22/22."""
    result = assign(IDS, LABELLERS, 0.1, seed=1)
    assert len(result.shared) == 10
    counts = _counts(result)
    assert all(counts[i] == 4 for i in result.shared)
    unshared = [i for i in IDS if i not in result.shared]
    assert all(counts[i] == 1 for i in unshared)
    remainder_sizes = sorted(
        len(set(order) - set(result.shared))
        for order in result.orders.values()
    )
    assert remainder_sizes == [22, 22, 23, 23]


def test_no_overlap():
    """An overlap fraction of 0 assigns every item exactly once."""
    result = assign(IDS, LABELLERS, 0.0, seed=1)
    assert result.shared == ()
    assert set(_counts(result).values()) == {1}
    assert set(_counts(result)) == set(IDS)


def test_full_overlap():
    """An overlap fraction of 1 assigns every item to everyone."""
    result = assign(IDS, LABELLERS, 1.0, seed=1)
    assert all(len(o) == 100 for o in result.orders.values())


def test_single_labeller_gets_everything():
    """A single labeller is assigned every item."""
    result = assign(IDS, ["alice"], 0.3, seed=1)
    assert sorted(result.orders["alice"]) == IDS


@pytest.mark.parametrize("fraction", [0.0, 0.05, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("n_items", [1, 7, 101])
def test_every_item_covered(fraction, n_items):
    """Every item is assigned to at least one labeller."""
    ids = [str(i) for i in range(n_items)]
    result = assign(ids, ["a", "b", "c"], fraction, seed=3)
    assert set(_counts(result)) == set(ids)


def test_deterministic_and_independent_of_input_order():
    """Same inputs give the same result, regardless of row order."""
    first = assign(IDS, LABELLERS, 0.2, seed=42)
    again = assign(list(reversed(IDS)), LABELLERS, 0.2, seed=42)
    assert first == again


def test_shared_subset_is_random_sample():
    """The shared subset is not the first or last items in order."""
    result = assign(IDS, LABELLERS, 0.1, seed=7)
    assert set(result.shared) != set(IDS[:10])
    assert set(result.shared) != set(IDS[-10:])


def test_shared_items_are_interleaved():
    """Shared items are not all placed together at the start or end."""
    result = assign(IDS, LABELLERS, 0.1, seed=7)
    order = result.orders["alice"]
    positions = [order.index(i) for i in result.shared]
    assert positions != list(range(10))
    assert positions != list(range(len(order) - 10, len(order)))


def test_summary_counts():
    """The summary reports shared and total counts per labeller."""
    summary = assign(IDS, LABELLERS, 0.1, seed=1).summary()
    assert list(summary["labeller"]) == LABELLERS
    assert set(summary["n_shared"]) == {10}
    assert sorted(summary["n_assigned"]) == [32, 32, 33, 33]


def test_round_trip():
    """Assignments survive serialisation."""
    result = assign(IDS, LABELLERS, 0.1, seed=1)
    assert Assignment.from_dict(result.to_dict()) == result


@pytest.mark.parametrize(
    "labellers,fraction",
    [([], 0.1), (["a", "a"], 0.1), (["a"], -0.1), (["a"], 1.1)],
)
def test_invalid_inputs(labellers, fraction):
    """Invalid labellers or overlap fractions raise ValueError."""
    with pytest.raises(ValueError):
        assign(IDS, labellers, fraction, seed=1)
