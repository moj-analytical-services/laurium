"""Tests for src/laurium/labelling/allocation.py."""

from __future__ import annotations

import json
from collections import Counter

import pytest

from laurium.labelling.allocation import Allocation, allocate_rows


def _ids(n: int) -> list[str]:
    """Return n row IDs."""
    return [f"r{index}" for index in range(n)]


def test_same_inputs_give_same_allocation():
    """Allocating the same inputs twice gives the same result."""
    first = allocate_rows(_ids(30), ["ann", "ben", "cat"], 0.2, 11)
    second = allocate_rows(_ids(30), ["ann", "ben", "cat"], 0.2, 11)

    assert first == second


def test_different_seed_gives_different_allocation():
    """A different seed shuffles rows differently."""
    first = allocate_rows(_ids(30), ["ann", "ben"], 0.2, 1)
    second = allocate_rows(_ids(30), ["ann", "ben"], 0.2, 2)

    assert first != second


@pytest.mark.parametrize(
    ("n_rows", "fraction", "n_labellers", "seed"),
    [
        (10, 0.2, 2, 0),
        (25, 0.1, 3, 5),
        (7, 0.5, 4, 9),
        (5, 0.0, 2, 1),
        (5, 1.0, 3, 1),
        (3, 0.0, 5, 2),
    ],
)
def test_shared_and_single_rows_cover_every_row_once(
    n_rows, fraction, n_labellers, seed
):
    """Shared rows number round(f * n) and every other row has one labeller."""
    labellers = [f"l{index}" for index in range(n_labellers)]

    allocation = allocate_rows(_ids(n_rows), labellers, fraction, seed)

    single = Counter(
        row for rows in allocation.assigned.values() for row in rows
    )
    assert len(allocation.shared) == round(fraction * n_rows)
    assert set(single).isdisjoint(allocation.shared)
    assert set(single) | set(allocation.shared) == set(_ids(n_rows))
    assert all(count == 1 for count in single.values())


@pytest.mark.parametrize(("n_rows", "n_labellers"), [(10, 3), (11, 4), (2, 5)])
def test_single_row_counts_differ_by_at_most_one(n_rows, n_labellers):
    """Labellers' own row counts differ by at most one."""
    labellers = [f"l{index}" for index in range(n_labellers)]

    allocation = allocate_rows(_ids(n_rows), labellers, 0.0, 3)

    counts = [len(rows) for rows in allocation.assigned.values()]
    assert max(counts) - min(counts) <= 1


def test_rows_for_lists_shared_rows_then_own_rows():
    """A labeller's rows are the shared rows then their own."""
    allocation = allocate_rows(_ids(10), ["ann", "ben"], 0.4, 3)

    rows = allocation.rows_for("ben")

    assert rows == allocation.shared + allocation.assigned["ben"]


def test_row_ids_are_stored_as_strings():
    """Row IDs are stored as strings."""
    allocation = allocate_rows([3, 1, 2], ["ann"], 0.0, 0)

    assert sorted(allocation.assigned["ann"]) == ["1", "2", "3"]


@pytest.mark.parametrize(
    ("row_ids", "labellers", "fraction", "message"),
    [
        ([], ["ann"], 0.1, "no rows"),
        (["a", "a"], ["ann"], 0.1, "unique"),
        ([1, "1"], ["ann"], 0.1, "unique"),
        (["a"], ["ann"], -0.1, "between 0 and 1"),
        (["a"], ["ann"], 1.1, "between 0 and 1"),
        (["a"], ["ann"], float("nan"), "between 0 and 1"),
        (["a"], [], 0.1, "at least one labeller"),
        (["a"], ["ann", "Ann"], 0.1, "more than once"),
        (["a"], [" "], 0.1, "blank"),
        (["a"], [" ann"], 0.1, "spaces"),
        (["a"], [".."], 0.1, "usable"),
    ],
)
def test_invalid_input_raises(row_ids, labellers, fraction, message):
    """Invalid rows, fractions or labellers raise an explanatory error."""
    with pytest.raises(ValueError, match=message):
        allocate_rows(row_ids, labellers, fraction, 0)


@pytest.mark.parametrize(
    ("name", "expected"),
    [("BEN", "Ben"), (" ben ", "Ben"), ("bea", None)],
)
def test_find_labeller_ignores_case(name, expected):
    """Labeller names match ignoring case and surrounding spaces."""
    allocation = allocate_rows(_ids(4), ["ann", "Ben"], 0.5, 0)

    assert allocation.find_labeller(name) == expected


def test_allocation_survives_json_round_trip():
    """An allocation rebuilt from JSON matches the original."""
    allocation = allocate_rows(_ids(9), ["ann", "ben"], 0.3, 4)

    restored = Allocation.from_dict(
        json.loads(json.dumps(allocation.to_dict()))
    )

    assert restored == allocation
