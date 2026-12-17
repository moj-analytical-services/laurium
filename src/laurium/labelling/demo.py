"""Fictional demo data for trying the human labelling tools.

Everything in the demo dataset is synthetic: 200 hand-written customer
feedback records about a made-up organisation's online service. No text comes
from real feedback, and there are no real names, contact details or
references.
"""

from importlib import resources
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, get_args

import numpy as np
import pandas as pd

from laurium.labelling import LabellingError

if TYPE_CHECKING:
    from laurium.labelling.project import LabellingProject

__all__ = ["DemoData", "create_demo_project", "load_demo"]

_DEMO_FILE = "demo_feedback.csv"
_DEMO_SIZE = 200
_PUBLIC_COLUMNS = ["feedback_id", "text", "channel", "received_on"]

_DEMO_SCHEMA: dict[str, Any] = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}
_DEMO_DESCRIPTIONS = {
    "sentiment": "Customer's emotional tone",
    "urgency": "How quickly this needs attention (1=low, 5=urgent)",
    "department": "Which department should handle this",
    "action_required": "Whether immediate action is needed",
}


class DemoData(NamedTuple):
    """Demo records with their schema and field descriptions.

    Unpacks as ``data, schema, descriptions``.

    Attributes
    ----------
    data : pandas.DataFrame
        ``feedback_id``, ``text``, ``channel`` and ``received_on`` columns.
    schema : dict[str, Any]
        Laurium schema for the four customer-feedback fields.
    descriptions : dict[str, str]
        Plain-English guidance for each field.
    """

    data: pd.DataFrame
    schema: dict[str, Any]
    descriptions: dict[str, str]


def _validate_n(n: int | None) -> int:
    if n is None:
        return _DEMO_SIZE
    if isinstance(n, bool) or not isinstance(n, int):
        raise LabellingError(
            f"n must be between 1 and {_DEMO_SIZE}; got {n!r}."
        )
    if not 1 <= n <= _DEMO_SIZE:
        raise LabellingError(f"n must be between 1 and {_DEMO_SIZE}; got {n}.")
    return n


def _read_raw(n: int | None = None) -> pd.DataFrame:
    count = _validate_n(n)
    path = resources.files("laurium.labelling") / "data" / _DEMO_FILE
    with path.open("r", encoding="utf-8") as handle:
        raw = pd.read_csv(handle, dtype=str, keep_default_na=False)
    return raw.head(count).reset_index(drop=True)


def load_demo(n: int | None = None) -> DemoData:
    """Load the fictional customer-feedback demo data.

    The records are entirely synthetic and the same on every call, so they
    are safe for trying out and demonstrating the labelling tools.

    Parameters
    ----------
    n : int, optional
        Number of records, from 1 to 200. Defaults to all 200. The same
        first ``n`` records are returned every time.

    Returns
    -------
    DemoData
        ``(data, schema, descriptions)``, ready to pass to
        :meth:`laurium.labelling.LabellingProject.create` with
        ``id_column="feedback_id"``.

    Raises
    ------
    LabellingError
        If ``n`` is not an integer between 1 and 200.

    Examples
    --------
    >>> from laurium.labelling import load_demo
    >>> data, schema, descriptions = load_demo(20)
    >>> len(data)
    20
    """
    data = _read_raw(n)[_PUBLIC_COLUMNS].astype("string")
    return DemoData(data, dict(_DEMO_SCHEMA), dict(_DEMO_DESCRIPTIONS))


# Built-in fictional labellers: share of their assignments to complete, and
# how many of those to flag instead of label.
_SIMULATED_LABELLERS: dict[str, tuple[float, int]] = {
    "alice": (0.70, 2),
    "bob": (0.50, 2),
    "carol": (0.35, 2),
}
_FLAG_COMMENTS = (
    "Not sure which department this belongs to.",
    "Could be neutral or negative - hard to tell.",
    "Not enough detail to judge the urgency.",
    "Mentions two different problems; which one counts?",
)
_DEVIATION_PROBABILITY = 0.15


class _Plan(NamedTuple):
    saves: list[tuple[str, dict[str, Any]]]
    flags: list[tuple[str, str]]


def _base_answers(row: pd.Series) -> dict[str, Any]:
    return {
        "sentiment": row["sim_sentiment"],
        "urgency": int(row["sim_urgency"]),
        "department": row["sim_department"],
        "action_required": row["sim_action_required"],
    }


def _deviate(field: str, value: Any, rng: np.random.Generator) -> Any:
    if field == "urgency":
        options = [u for u in (value - 1, value + 1) if 1 <= u <= 5]
        return int(rng.choice(options))
    options = [v for v in get_args(_DEMO_SCHEMA[field]) if v != value]
    return str(rng.choice(options))


def _simulate_labels(
    raw: pd.DataFrame,
    assignments: pd.DataFrame,
    labellers: list[str],
    seed: int,
) -> dict[str, _Plan]:
    """Plan the pre-filled labels for the built-in fictional labellers.

    Returns, per built-in labeller, the labels to save and the records to
    flag. Pure: nothing is written.
    """
    base = {
        row["feedback_id"]: _base_answers(row) for _, row in raw.iterrows()
    }
    data_order = {rid: i for i, rid in enumerate(raw["feedback_id"])}
    overlap_ids = sorted(
        assignments.loc[assignments["is_overlap"], "record_id"].unique(),
        key=data_order.__getitem__,
    )
    untouched = overlap_ids[0] if overlap_ids else None
    rng = np.random.default_rng(seed)
    plans: dict[str, _Plan] = {}

    for labeller in [lab for lab in labellers if lab in _SIMULATED_LABELLERS]:
        share, n_flags = _SIMULATED_LABELLERS[labeller]
        own = assignments.loc[
            assignments["labeller_id"] == labeller
        ].sort_values("position")
        target = min(len(own), int(np.floor(share * len(own) + 0.5)))
        overlap = own.loc[own["is_overlap"], "record_id"].tolist()
        others = own.loc[~own["is_overlap"], "record_id"].tolist()
        chosen = set(overlap) | set(others[: max(0, target - len(overlap))])

        saves = []
        for record_id in own["record_id"]:
            if record_id not in chosen:
                continue
            values = dict(base[record_id])
            if record_id != untouched:
                for field in _DEMO_SCHEMA:
                    if rng.random() < _DEVIATION_PROBABILITY:
                        values[field] = _deviate(field, values[field], rng)
            saves.append((record_id, values))

        candidates = [rid for rid, _ in saves if rid not in set(overlap)]
        picks = rng.choice(
            len(candidates), size=min(n_flags, len(candidates)), replace=False
        )
        flagged = {candidates[i] for i in picks}
        flags = [
            (rid, _FLAG_COMMENTS[i % len(_FLAG_COMMENTS)])
            for i, rid in enumerate(c for c in candidates if c in flagged)
        ]
        plans[labeller] = _Plan(
            [(rid, v) for rid, v in saves if rid not in flagged], flags
        )

    _ensure_disagreement(plans, overlap_ids)
    return plans


def _ensure_disagreement(plans: dict[str, _Plan], overlap_ids: list) -> None:
    """Make the last overlap record disagree if nothing else does."""
    if len(plans) < 2 or len(overlap_ids) < 2:
        return
    answers: dict[str, set[str]] = {}
    for plan in plans.values():
        for record_id, values in plan.saves:
            if record_id in overlap_ids:
                key = repr(sorted(values.items()))
                answers.setdefault(record_id, set()).add(key)
    if any(len(keys) > 1 for keys in answers.values()):
        return
    last_labeller = list(plans)[-1]
    for record_id, values in plans[last_labeller].saves:
        if record_id == overlap_ids[-1]:
            values["urgency"] = 2 if values["urgency"] == 1 else 1
            return


def create_demo_project(
    location: str,
    labellers: list[str] | None = None,
    *,
    n: int | None = None,
    overlap: float = 0.1,
    seed: int = 42,
    prefill: bool = True,
) -> "LabellingProject":
    """Create a labelling project from the demo data in one step.

    By default the project is pre-filled with labels from three fictional
    labellers (``alice``, ``bob`` and ``carol``). Their labels include
    agreements, disagreements, flagged records with comments and unfinished
    work, so progress, consensus and agreement show results straight away.
    The pre-filled labels are illustrative, not reference answers.

    Parameters
    ----------
    location : str
        Empty project root: a local folder or ``s3://bucket/prefix``.
    labellers : list[str], optional
        Labeller ids. Defaults to ``["alice", "bob", "carol"]``. Only those
        three names are pre-filled; any others start with nothing labelled.
    n : int, optional
        Number of demo records, from 1 to 200 (default all).
    overlap : float, default 0.1
        Proportion of records labelled by every labeller.
    seed : int, default 42
        Random seed for assignment and the pre-filled labels.
    prefill : bool, default True
        Whether to pre-fill labels for the built-in fictional labellers.

    Returns
    -------
    LabellingProject
        The new project.

    Raises
    ------
    LabellingError
        For invalid inputs, or if ``location`` already holds a project.

    Examples
    --------
    >>> from laurium.labelling import create_demo_project
    >>> project = create_demo_project("labelling-demo")  # doctest: +SKIP
    >>> project.progress()  # doctest: +SKIP
    """
    from laurium.labelling.project import LabellingProject
    from laurium.labelling.session import LabellingSession

    if labellers is None:
        labellers = list(_SIMULATED_LABELLERS)
    raw = _read_raw(n)
    data, schema, descriptions = load_demo(n)
    project = LabellingProject.create(
        data,
        schema,
        location,
        labellers,
        descriptions=descriptions,
        id_column="feedback_id",
        overlap=overlap,
        seed=seed,
    )
    if not prefill:
        return project

    plans = _simulate_labels(
        raw, project.assignments(), project.labellers, seed
    )
    for labeller, plan in plans.items():
        session = LabellingSession.open(project.location, labeller)
        index = {rid: i for i, rid in enumerate(session.record_ids)}
        for record_id, values in plan.saves:
            session.go_to(index[record_id])
            session.save(values)
        for record_id, comment in plan.flags:
            session.go_to(index[record_id])
            session.flag(comment)
    return project
