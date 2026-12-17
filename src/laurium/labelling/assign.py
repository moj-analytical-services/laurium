"""Assign texts to labellers."""

import math
import re
from collections.abc import Hashable, Sequence

import numpy as np
import pandas as pd

_LABELLER_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def check_labeller_names(labellers: Sequence[str]) -> None:
    """Check that labeller names are unique and safe to use in file names.

    Parameters
    ----------
    labellers : Sequence[str]
        The labeller names.

    Raises
    ------
    ValueError
        If there are no labellers, a name is repeated, or a name has
        characters other than letters, digits, ``_``, ``.`` and ``-``.
    """
    if not labellers:
        raise ValueError("There must be at least one labeller.")
    if len(set(labellers)) != len(labellers):
        raise ValueError("Labeller names must be unique.")
    bad = [name for name in labellers if not _LABELLER_NAME.fullmatch(name)]
    if bad:
        raise ValueError(
            f"{bad} is not a valid labeller name. Use letters, digits, "
            "'_', '.' and '-', and start with a letter or digit."
        )


def assign_items(
    ids: Sequence[Hashable],
    labellers: Sequence[str],
    overlap_fraction: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Assign ids to labellers, with an optional shared (overlap) set.

    The ids are shuffled. The first ``overlap_fraction`` of the shuffled ids
    (rounded to the nearest whole number) go to every labeller, so that
    agreement between labellers can be measured. The other ids are shared
    out in turn, so each labeller gets nearly the same number.

    Parameters
    ----------
    ids : Sequence[Hashable]
        Unique ids of the texts to label.
    labellers : Sequence[str]
        Unique labeller names.
    overlap_fraction : float, optional
        Fraction of ids assigned to every labeller, from 0 to 1.
        Default is 0.
    seed : int, optional
        Seed for the random shuffle. Default is 0.

    Returns
    -------
    pd.DataFrame
        One row per (id, labeller) pair, with columns ``id``, ``labeller``
        and ``is_overlap``. Rows for each labeller are in the order the
        labeller should label them. Overlap ids come first, so agreement
        can be measured even if labelling stops early.

    Raises
    ------
    ValueError
        If there are no ids, ids are not unique, labeller names are not
        valid, or ``overlap_fraction`` is not between 0 and 1.
    """
    if len(ids) == 0:
        raise ValueError("There must be at least one id.")
    if len(set(ids)) != len(ids):
        raise ValueError("Ids must be unique.")
    check_labeller_names(labellers)
    if not 0 <= overlap_fraction <= 1:
        raise ValueError(
            "overlap_fraction must be between 0 and 1, "
            f"got {overlap_fraction}."
        )

    order = np.random.default_rng(seed).permutation(len(ids))
    shuffled = [ids[i] for i in order]
    n_overlap = math.floor(overlap_fraction * len(ids) + 0.5)
    overlap, rest = shuffled[:n_overlap], shuffled[n_overlap:]

    rows = [
        {"id": item, "labeller": labeller, "is_overlap": True}
        for labeller in labellers
        for item in overlap
    ] + [
        {
            "id": item,
            "labeller": labellers[position % len(labellers)],
            "is_overlap": False,
        }
        for position, item in enumerate(rest)
    ]
    result = pd.DataFrame(rows, columns=["id", "labeller", "is_overlap"])
    labeller_order = {name: index for index, name in enumerate(labellers)}
    return result.sort_values(
        by="labeller", key=lambda col: col.map(labeller_order), kind="stable"
    ).reset_index(drop=True)
