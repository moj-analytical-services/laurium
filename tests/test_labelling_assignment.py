"""Test assignment of items to human labellers."""

import pandas as pd
import pytest

from laurium.labelling.assignment import assign_items

LABELLERS = ["alice", "bob", "carol"]


def _items_by_labeller(df: pd.DataFrame) -> dict[str, list]:
    return {
        name: list(group["item_id"])
        for name, group in df.groupby("labeller", sort=False)
    }


@pytest.mark.parametrize("n_items", [0, 1, 2, 10, 11])
def test_no_overlap_partitions_items(n_items):
    """With no overlap every item goes to exactly one labeller."""
    df = assign_items(range(n_items), LABELLERS, 0.0, seed=1)
    assert list(df.columns) == ["item_id", "labeller", "is_overlap"]
    assert sorted(df["item_id"]) == list(range(n_items))
    assert not df["item_id"].duplicated().any()
    assert not df["is_overlap"].any()


def test_full_overlap_gives_every_item_to_everyone():
    """With overlap 1 each labeller gets all items, all marked shared."""
    df = assign_items(range(7), LABELLERS, 1.0, seed=1)
    for items in _items_by_labeller(df).values():
        assert sorted(items) == list(range(7))
    assert df["is_overlap"].all()
    assert len(df) == 7 * len(LABELLERS)


@pytest.mark.parametrize(
    "n_items, fraction, n_overlap",
    [(10, 0.2, 2), (20, 0.25, 5), (9, 0.5, 4), (3, 0.1, 0)],
)
def test_fractional_overlap(n_items, fraction, n_overlap):
    """Shared items go to everyone; the rest are disjoint and cover all."""
    item_ids = [f"item-{i}" for i in range(n_items)]
    df = assign_items(item_ids, LABELLERS, fraction, seed=42)

    shared = df[df["is_overlap"]]
    shared_ids = set(shared["item_id"])
    assert len(shared_ids) == n_overlap
    for name in LABELLERS:
        mine = shared.loc[shared["labeller"] == name, "item_id"]
        assert set(mine) == shared_ids

    rest = df[~df["is_overlap"]]
    assert not rest["item_id"].duplicated().any()
    assert not shared_ids & set(rest["item_id"])
    assert shared_ids | set(rest["item_id"]) == set(item_ids)


@pytest.mark.parametrize("n_items", [10, 11, 13, 2])
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_workload_is_balanced(n_items, seed):
    """Labeller counts differ by at most one."""
    df = assign_items(range(n_items), LABELLERS, 0.3, seed=seed)
    counts = df.groupby("labeller").size().reindex(LABELLERS, fill_value=0)
    assert counts.max() - counts.min() <= 1


def test_extra_items_are_not_always_given_to_first_labeller():
    """The labeller receiving extra items varies with the seed."""
    busiest = set()
    for seed in range(30):
        df = assign_items(range(4), LABELLERS, 0.0, seed=seed)
        busiest.add(df["labeller"].value_counts().idxmax())
    assert busiest == set(LABELLERS)


def test_same_seed_is_deterministic():
    """The same seed gives an identical assignment and order."""
    first = assign_items(range(50), LABELLERS, 0.2, seed=7)
    second = assign_items(range(50), LABELLERS, 0.2, seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_different_seeds_differ():
    """Different seeds give different assignments."""
    first = assign_items(range(50), LABELLERS, 0.2, seed=7)
    second = assign_items(range(50), LABELLERS, 0.2, seed=8)
    assert not first.equals(second)


def test_single_labeller_gets_everything():
    """One labeller is assigned every item."""
    df = assign_items(["a", "b", "c"], ["solo"], 0.0, seed=0)
    assert sorted(df["item_id"]) == ["a", "b", "c"]
    assert set(df["labeller"]) == {"solo"}


@pytest.mark.parametrize(
    "item_ids, labellers, fraction",
    [
        (range(3), [], 0.0),
        (range(3), ["a", "a"], 0.0),
        ([1, 1, 2], ["a"], 0.0),
        (range(3), ["a"], -0.1),
        (range(3), ["a"], 1.5),
        (range(3), ["a"], float("nan")),
    ],
)
def test_invalid_inputs(item_ids, labellers, fraction):
    """Missing/duplicate labellers or items and bad fractions error."""
    with pytest.raises(ValueError):
        assign_items(item_ids, labellers, fraction)
