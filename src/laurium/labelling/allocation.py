"""Split rows between labellers, sharing a fraction with all of them."""

from __future__ import annotations

import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Allocation:
    """Which rows each labeller labels.

    Attributes
    ----------
    labellers : tuple[str, ...]
        Labeller names, in the order given when the job was set up.
    shared : tuple[str, ...]
        Row IDs every labeller labels, used to measure agreement.
    assigned : dict[str, tuple[str, ...]]
        Each labeller's rows that no one else labels.
    overlap_fraction : float
        The share of all rows that are shared.
    seed : int
        The seed that fixed the shuffle.
    """

    labellers: tuple[str, ...]
    shared: tuple[str, ...]
    assigned: dict[str, tuple[str, ...]]
    overlap_fraction: float
    seed: int

    def rows_for(self, labeller: str) -> tuple[str, ...]:
        """Return a labeller's rows: the shared rows, then their own."""
        return self.shared + self.assigned[labeller]

    def find_labeller(self, name: str) -> str | None:
        """Return the allocation's spelling of a name, ignoring case.

        Returns
        -------
        str or None
            The matching labeller name, or None if the name isn't in the
            allocation.
        """
        wanted = name.strip().casefold()
        for labeller in self.labellers:
            if labeller.casefold() == wanted:
                return labeller
        return None

    def to_dict(self) -> dict[str, Any]:
        """Return the allocation as a JSON-ready dictionary."""
        return {
            "labellers": list(self.labellers),
            "shared": list(self.shared),
            "assigned": {
                name: list(rows) for name, rows in self.assigned.items()
            },
            "overlap_fraction": self.overlap_fraction,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Allocation:
        """Rebuild an allocation from the output of `to_dict`."""
        return cls(
            labellers=tuple(data["labellers"]),
            shared=tuple(data["shared"]),
            assigned={
                name: tuple(rows) for name, rows in data["assigned"].items()
            },
            overlap_fraction=float(data["overlap_fraction"]),
            seed=int(data["seed"]),
        )


def allocate_rows(
    row_ids: Sequence[Any],
    labellers: Sequence[str],
    overlap_fraction: float,
    seed: int,
) -> Allocation:
    """Allocate rows to labellers.

    The rows are shuffled with ``seed``. For ``n`` rows, the first
    ``round(overlap_fraction * n)`` go to every labeller. The rest are dealt
    out in turn, so labellers' counts differ by at most one.

    Parameters
    ----------
    row_ids : Sequence
        Unique row IDs. They are stored as strings.
    labellers : Sequence[str]
        Unique labeller names, compared ignoring case.
    overlap_fraction : float
        The share of rows every labeller labels, from 0 to 1.
    seed : int
        Seed for the shuffle; the same inputs always give the same result.

    Returns
    -------
    Allocation
        The rows for each labeller.

    Raises
    ------
    ValueError
        If there are no rows, row IDs repeat, the fraction is outside 0 to
        1, or the labeller names are missing, repeated or unusable.
    """
    ids = [str(row_id) for row_id in row_ids]
    if not ids:
        raise ValueError("there are no rows to allocate")
    if len(set(ids)) != len(ids):
        raise ValueError("row IDs must be unique")
    if not 0 <= overlap_fraction <= 1:
        raise ValueError("overlap_fraction must be between 0 and 1")
    names = tuple(labellers)
    _check_labellers(names)

    shuffled = ids.copy()
    random.Random(seed).shuffle(shuffled)
    n_shared = round(overlap_fraction * len(shuffled))
    shared = tuple(shuffled[:n_shared])
    rest = shuffled[n_shared:]
    assigned = {
        name: tuple(rest[index :: len(names)])
        for index, name in enumerate(names)
    }
    logger.info(
        f"rows allocated rows={len(ids)} labellers={len(names)} "
        f"shared={n_shared}"
    )
    return Allocation(
        labellers=names,
        shared=shared,
        assigned=assigned,
        overlap_fraction=float(overlap_fraction),
        seed=seed,
    )


def _check_labellers(names: tuple[str, ...]) -> None:
    if not names:
        raise ValueError("there must be at least one labeller")
    seen: set[str] = set()
    for name in names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("labeller names must not be blank")
        if name != name.strip():
            raise ValueError(
                f"labeller={name!r} has spaces at the start or end"
            )
        if name in {".", ".."}:
            raise ValueError(f"labeller={name!r} isn't a usable name")
        if name.casefold() in seen:
            raise ValueError(f"labeller={name!r} appears more than once")
        seen.add(name.casefold())
