"""Assign items to human labellers with a configurable overlap."""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def assign_items(
    item_ids: Sequence,
    labellers: Sequence[str],
    overlap_fraction: float = 0.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Split items between labellers, with a shared subset for everyone.

    A random ``overlap_fraction`` of items is assigned to every labeller so
    that inter-rater reliability can be measured. The remaining items are
    shuffled and dealt out so each labeller receives a near-equal share (counts
    differ by at most one).

    Parameters
    ----------
    item_ids : Sequence
        Unique identifiers of the items to label.
    labellers : Sequence[str]
        Unique names of the labellers.
    overlap_fraction : float, optional
        Fraction of items (between 0 and 1) to be labelled by every labeller,
        by default 0.0. The number of shared items is rounded to the nearest
        integer.
    seed : int, optional
        Random seed for a reproducible assignment.

    Returns
    -------
    pd.DataFrame
        One row per (item, labeller) pair with columns ``item_id``,
        ``labeller`` and ``is_overlap``; grouped by labeller, each in the
        (shuffled) order they should be labelled.

    Raises
    ------
    ValueError
        If there are no labellers, duplicate labellers or item IDs, or the
        overlap fraction is outside [0, 1].

    Examples
    --------
    >>> df = assign_items(range(10), ["alice", "bob"], 0.2, seed=0)
    >>> df.groupby("labeller").size().to_dict()
    {'alice': 6, 'bob': 6}
    """
    labellers = list(labellers)
    item_ids = list(item_ids)
    if not labellers:
        raise ValueError("At least one labeller is required")
    if len(set(labellers)) != len(labellers):
        raise ValueError("Labeller names must be unique")
    if len(set(item_ids)) != len(item_ids):
        raise ValueError("Item IDs must be unique")
    if not 0.0 <= overlap_fraction <= 1.0:
        raise ValueError("overlap_fraction must be between 0 and 1")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(item_ids))
    shuffled = [item_ids[i] for i in order]

    n_overlap = int(round(len(shuffled) * overlap_fraction))
    overlap, rest = shuffled[:n_overlap], shuffled[n_overlap:]

    # Rotate the starting labeller so the extra items aren't always given to
    # the first labellers in the list.
    offset = int(rng.integers(len(labellers)))
    rows = []
    for position, labeller in enumerate(labellers):
        start = (position - offset) % len(labellers)
        queue = [(item, True) for item in overlap] + [
            (item, False) for item in rest[start :: len(labellers)]
        ]
        # Mix shared items into each labeller's queue so they aren't all
        # labelled first (and so labellers can't tell which are shared).
        rows.extend(
            (queue[i][0], labeller, queue[i][1])
            for i in rng.permutation(len(queue))
        )
    return pd.DataFrame(rows, columns=["item_id", "labeller", "is_overlap"])
