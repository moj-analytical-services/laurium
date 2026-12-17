"""Deterministic assignment of records to labellers with overlap.

With ``N`` records and overlap proportion ``p``, ``k = floor(p * N + 0.5)``
records are labelled by every labeller (the overlap set) and the rest are
dealt round-robin so that per-labeller workloads differ by at most one.
"""

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from laurium.labelling import LabellingError

ASSIGNMENT_COLUMNS = ["record_id", "labeller_id", "is_overlap", "position"]


def validate_overlap(overlap: float) -> float:
    """Check that an overlap proportion is a number in [0, 1].

    Parameters
    ----------
    overlap : float
        Proportion of records to be labelled by every labeller.

    Returns
    -------
    float
        The overlap as a float.

    Raises
    ------
    LabellingError
        If the value is not a number between 0 and 1.
    """
    if (
        isinstance(overlap, bool)
        or not isinstance(overlap, int | float)
        or not 0 <= overlap <= 1
    ):
        raise LabellingError(
            f"overlap must be a number between 0 and 1, got {overlap!r}."
        )
    return float(overlap)


def overlap_count(n_records: int, overlap: float) -> int:
    """Return the number of records in the overlap set.

    Parameters
    ----------
    n_records : int
        Number of records.
    overlap : float
        Overlap proportion in [0, 1].

    Returns
    -------
    int
        ``floor(overlap * n_records + 0.5)`` (round half up).
    """
    return math.floor(overlap * n_records + 0.5)


def assign_records(
    record_ids: Sequence[str],
    labellers: Sequence[str],
    overlap: float,
    seed: int,
) -> pd.DataFrame:
    """Assign records to labellers.

    Parameters
    ----------
    record_ids : sequence of str
        Unique record identifiers.
    labellers : sequence of str
        Unique labeller identifiers.
    overlap : float
        Proportion of records labelled by every labeller, in [0, 1].
    seed : int
        Random seed; the same inputs and seed give the same assignment.

    Returns
    -------
    pandas.DataFrame
        Columns ``record_id``, ``labeller_id``, ``is_overlap`` and
        ``position`` (each labeller's display order, ``0..n-1``), sorted by
        labeller (in the given order) then position.

    Raises
    ------
    LabellingError
        If the labellers or overlap are invalid.
    """
    overlap = validate_overlap(overlap)
    labellers = list(labellers)
    if not labellers:
        raise LabellingError("At least one labeller is required.")
    if len(set(labellers)) != len(labellers):
        raise LabellingError("Each labeller must be listed only once.")
    record_ids = list(record_ids)

    rng = np.random.default_rng(seed)
    shuffled = [record_ids[i] for i in rng.permutation(len(record_ids))]
    k = overlap_count(len(shuffled), overlap)
    dealing_order = [labellers[i] for i in rng.permutation(len(labellers))]

    per_labeller: dict[str, list[tuple[str, bool]]] = {
        labeller: [(rid, True) for rid in shuffled[:k]]
        for labeller in labellers
    }
    for i, rid in enumerate(shuffled[k:]):
        per_labeller[dealing_order[i % len(labellers)]].append((rid, False))

    frames = []
    for labeller in labellers:
        items = per_labeller[labeller]
        frames.append(
            pd.DataFrame(
                {
                    "record_id": [rid for rid, _ in items],
                    "labeller_id": labeller,
                    "is_overlap": [flag for _, flag in items],
                    "position": rng.permutation(len(items)),
                },
                columns=ASSIGNMENT_COLUMNS,
            ).sort_values("position")
        )
    result = pd.concat(frames, ignore_index=True)
    return result.astype(
        {
            "record_id": str,
            "labeller_id": str,
            "is_overlap": bool,
            "position": "int64",
        }
    )


def overlap_only_labellers(assignments: pd.DataFrame) -> list[str]:
    """Return labellers who received only overlap records.

    This happens when there are more labellers than non-overlap records.
    Projects where every record is shared (overlap 1) are not reported.

    Parameters
    ----------
    assignments : pandas.DataFrame
        Output of :func:`assign_records`.

    Returns
    -------
    list[str]
        Affected labeller ids, in assignment order.
    """
    if assignments["is_overlap"].all():
        return []
    has_own = set(
        assignments.loc[~assignments["is_overlap"], "labeller_id"].unique()
    )
    return [
        labeller
        for labeller in assignments["labeller_id"].unique()
        if labeller not in has_own
    ]
