"""Assign items to labellers with a shared overlap subset."""

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Assignment:
    """Which items each labeller labels, and in what order.

    Parameters
    ----------
    shared : tuple[str, ...]
        Item IDs assigned to every labeller.
    orders : dict[str, tuple[str, ...]]
        Labeller ID to their item IDs, in presentation order.
    """

    shared: tuple[str, ...]
    orders: dict[str, tuple[str, ...]]

    def summary(self) -> pd.DataFrame:
        """Summarise the number of assigned and shared items per labeller.

        Returns
        -------
        pd.DataFrame
            Columns ``labeller``, ``n_assigned`` and ``n_shared``.
        """
        return pd.DataFrame(
            {
                "labeller": list(self.orders),
                "n_assigned": [len(o) for o in self.orders.values()],
                "n_shared": [len(self.shared)] * len(self.orders),
            }
        )

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dictionary.

        Returns
        -------
        dict
            Keys ``shared`` and ``orders``.
        """
        return {
            "shared": list(self.shared),
            "orders": {k: list(v) for k, v in self.orders.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Assignment":
        """Restore an assignment from :meth:`to_dict` output.

        Parameters
        ----------
        data : dict
            A serialised assignment.

        Returns
        -------
        Assignment
            The restored assignment.
        """
        return cls(
            shared=tuple(data["shared"]),
            orders={k: tuple(v) for k, v in data["orders"].items()},
        )


def shared_count(n_items: int, overlap_fraction: float) -> int:
    """Return the number of items every labeller labels.

    Parameters
    ----------
    n_items : int
        Total number of items.
    overlap_fraction : float
        Fraction of items to share, between 0 and 1.

    Returns
    -------
    int
        ``overlap_fraction * n_items`` rounded half up.
    """
    return min(n_items, math.floor(overlap_fraction * n_items + 0.5))


def assign(
    item_ids: Sequence[str],
    labellers: Sequence[str],
    overlap_fraction: float,
    seed: int,
) -> Assignment:
    """Assign items to labellers.

    A seeded random sample of ``overlap_fraction`` of the items is given to
    every labeller. The remaining items are dealt round-robin so each goes
    to exactly one labeller and remainder sizes differ by at most one.
    Each labeller's items are then shuffled into a presentation order that
    interleaves shared and unshared items.

    Parameters
    ----------
    item_ids : Sequence[str]
        Unique item IDs. Their input order does not affect the result.
    labellers : Sequence[str]
        Unique labeller IDs.
    overlap_fraction : float
        Fraction of items labelled by every labeller, between 0 and 1.
    seed : int
        Random seed; identical inputs always give identical assignments.

    Returns
    -------
    Assignment
        The shared subset and each labeller's presentation order.
    """
    if not labellers:
        raise ValueError("At least 1 labeller is required.")
    if len(set(labellers)) != len(labellers):
        raise ValueError("Labeller IDs must be unique.")
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("Item IDs must be unique.")
    if not 0 <= overlap_fraction <= 1:
        raise ValueError("overlap_fraction must be between 0 and 1.")

    rng = np.random.default_rng(seed)
    ids = sorted(item_ids)
    shuffled = [ids[i] for i in rng.permutation(len(ids))]

    k = shared_count(len(shuffled), overlap_fraction)
    shared, remainder = shuffled[:k], shuffled[k:]

    n_labellers = len(labellers)
    orders = {}
    for i, labeller in enumerate(labellers):
        own = shared + remainder[i::n_labellers]
        orders[labeller] = tuple(own[j] for j in rng.permutation(len(own)))

    return Assignment(shared=tuple(shared), orders=orders)
