"""Set up a labelling demo job with simulated labels.

The job uses the made-up comments in
``data/labelling_demo/customer_feedback.csv`` and the customer feedback
schema from the README. Simulated labellers start from the reference answers
in the file and sometimes disagree. Every shared row is labelled, apart from
one skip and one "unsure", so agreement can be shown straight away. Half of
each labeller's own rows are left for you to label in the app.

Run it with::

    uv run --extra labelling python scripts/labelling_demo.py
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from laurium.labelling import (
    Job,
    LabelField,
    LabelRecord,
    agreement,
    create_job,
    open_storage,
    read_labels,
    save_label,
)
from laurium.labelling.storage import Storage

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "labelling_demo"
    / "customer_feedback.csv"
)
SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}
DESCRIPTIONS = {
    "sentiment": "Customer's emotional tone",
    "urgency": "How quickly this needs attention (1=low, 5=urgent)",
    "department": "Which department should handle this",
    "action_required": "Whether immediate action is needed",
}
DEFAULT_LABELLERS = ("alex", "sam", "kim")
OVERLAP_FRACTION = 0.3
SEED = 1
# The chance that a simulated labeller gives a different answer.
NOISE = 0.2


def load_feedback(path: Path = DATA_PATH) -> pd.DataFrame:
    """Return the demo comments and reference answers, all as text."""
    return pd.read_csv(path, dtype=str)


def simulate_answer(
    field: LabelField, reference: Any, rng: random.Random, noise: float
) -> Any:
    """Return the reference answer, or with chance ``noise`` another one.

    A different answer to a numeric scale is one step away from the
    reference, as people rarely disagree by more.
    """
    index = field.option_index(field.coerce(reference))
    if rng.random() >= noise:
        return field.options[index]
    if all(type(option) is int for option in field.options):
        steps = [
            step for step in (-1, 1) if 0 <= index + step < len(field.options)
        ]
        return field.options[index + rng.choice(steps)]
    others = [option for i, option in enumerate(field.options) if i != index]
    return rng.choice(others)


def simulate_labels(
    storage: Storage,
    job: Job,
    feedback: pd.DataFrame,
    noise: float = NOISE,
) -> None:
    """Save simulated labels for every labeller in the job.

    Every shared row is labelled, except that the first labeller skips the
    first shared row and the second is unsure about the second. The first
    half of each labeller's own rows is labelled.
    """
    reference = feedback.set_index("id")
    shared = job.allocation.shared
    for position, labeller in enumerate(job.allocation.labellers):
        rng = random.Random(f"{SEED}:{labeller}")
        own = job.allocation.assigned[labeller]
        for row_id in [*shared, *own[: len(own) // 2]]:
            values = {
                field.name: simulate_answer(
                    field, reference.loc[row_id, field.name], rng, noise
                )
                for field in job.fields
            }
            status = "labelled"
            if position == 0 and row_id == shared[0]:
                status, values = "skipped", {}
            elif position == 1 and len(shared) > 1 and row_id == shared[1]:
                status = "unsure"
                values = {"sentiment": values["sentiment"]}
            save_label(storage, job, labeller, "typed", row_id, status, values)


def set_up_demo(
    location: str | Path, labellers: Sequence[str] = DEFAULT_LABELLERS
) -> tuple[Job, list[LabelRecord]]:
    """Set up the demo job at ``location`` and save simulated labels.

    Raises
    ------
    ValueError
        If the location already holds a job or labels.
    """
    storage = open_storage(location)
    feedback = load_feedback()
    job = create_job(
        storage,
        feedback,
        text_column="text",
        schema=SCHEMA,
        descriptions=DESCRIPTIONS,
        labellers=labellers,
        overlap_fraction=OVERLAP_FRACTION,
        seed=SEED,
        id_column="id",
    )
    simulate_labels(storage, job, feedback)
    return job, read_labels(storage, job)


def main(argv: Sequence[str] | None = None) -> int:
    """Set up the demo, print agreement and say how to open the app."""
    parser = argparse.ArgumentParser(
        description="Set up a labelling demo job with simulated labels."
    )
    parser.add_argument(
        "location",
        nargs="?",
        default="labelling-demo",
        help="an empty folder or s3://bucket/prefix (default: %(default)s)",
    )
    parser.add_argument(
        "--labellers",
        default=",".join(DEFAULT_LABELLERS),
        help=(
            "comma-separated labeller names; include your platform username "
            "to label in an Analytical Platform workspace "
            "(default: %(default)s)"
        ),
    )
    args = parser.parse_args(argv)
    labellers = [name.strip() for name in args.labellers.split(",")]
    try:
        job, records = set_up_demo(args.location, labellers)
    except ValueError as exc:
        parser.error(str(exc))
    scores = agreement(job, records)
    columns = ["field", "method", "kappa", "n_rows", "n_excluded"]
    print(f"Demo job set up at {args.location} with {len(records)} labels.")
    print(scores[columns].to_string(index=False))
    print(
        "\nLabel the remaining rows as one of "
        f"{', '.join(job.allocation.labellers)} with:\n"
        f"  uv run --extra labelling python -m laurium.labelling "
        f"{args.location}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
