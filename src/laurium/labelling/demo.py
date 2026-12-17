"""Demonstration labelling projects built from fictional data.

Create a ready-to-use demo project, optionally with simulated labels, to try
the labelling interface and results without preparing any data::

    python -m laurium.labelling.demo labelling-demo --simulate 0.5

or from Python with :func:`create_demo_project`. All demo data is fictional.
"""

import argparse
import importlib.util
import math
import shlex
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from laurium.labelling._demo_data import REVIEWS, TICKETS
from laurium.labelling.errors import LabellingError, ProjectExistsError
from laurium.labelling.fields import fields_from_schema
from laurium.labelling.project import LabellingProject, create_project
from laurium.labelling.session import LabellerSession
from laurium.labelling.storage import Storage

DEFAULT_DATASET = "tickets"
DEFAULT_LABELLERS = ("alice", "bob", "carol")
DEFAULT_OVERLAP = 0.2
DEFAULT_DISAGREEMENT = 0.15


@dataclass(frozen=True, eq=False)
class DemoDataset:
    """A fictional dataset for trying the labelling workflow.

    Parameters
    ----------
    name : str
        Dataset name.
    data : pd.DataFrame
        Items to label: ``id``, ``text`` and any context columns.
    schema : dict[str, Any]
        Laurium schema for the labels.
    descriptions : dict[str, str]
        Description of each schema field.
    context_columns : tuple[str, ...]
        Columns of ``data`` shown to labellers as read-only context.
    reference : pd.DataFrame
        ``id`` and one column per schema field with the intended label.
    """

    name: str
    data: pd.DataFrame
    schema: dict[str, Any]
    descriptions: dict[str, str]
    context_columns: tuple[str, ...]
    reference: pd.DataFrame

    id_column = "id"
    text_column = "text"


def _reviews() -> DemoDataset:
    return DemoDataset(
        name="reviews",
        data=pd.DataFrame(
            {"id": [r[0] for r in REVIEWS], "text": [r[1] for r in REVIEWS]}
        ),
        schema={"ai_label": Literal[0, 1]},
        descriptions={
            "ai_label": "Sentiment classification (1=positive, 0=negative)"
        },
        context_columns=(),
        reference=pd.DataFrame(
            {
                "id": [r[0] for r in REVIEWS],
                "ai_label": [r[2] for r in REVIEWS],
            }
        ),
    )


def _tickets() -> DemoDataset:
    columns = list(zip(*TICKETS, strict=True))
    return DemoDataset(
        name="tickets",
        data=pd.DataFrame(
            {"id": columns[0], "text": columns[1], "channel": columns[2]}
        ),
        schema={
            "sentiment": Literal["positive", "negative", "neutral"],
            "urgency": Literal[1, 2, 3, 4, 5],
            "department": Literal[
                "IT", "Support", "Product", "Sales", "Other"
            ],
            "action_required": Literal["yes", "no"],
        },
        descriptions={
            "sentiment": "Overall tone of the message",
            "urgency": "How urgent the request is (1=not urgent, 5=critical)",
            "department": "Team that should handle the message",
            "action_required": "Whether someone needs to act on the message",
        },
        context_columns=("channel",),
        reference=pd.DataFrame(
            {
                "id": columns[0],
                "sentiment": columns[3],
                "urgency": columns[4],
                "department": columns[5],
                "action_required": columns[6],
            }
        ),
    )


_DATASETS = {"reviews": _reviews, "tickets": _tickets}


def available_datasets() -> list[str]:
    """Return the names of the built-in demo datasets."""
    return list(_DATASETS)


def load_demo_dataset(name: str) -> DemoDataset:
    """Load a built-in demo dataset.

    Parameters
    ----------
    name : {"reviews", "tickets"}
        ``reviews`` is binary sentiment; ``tickets`` has four fields per
        support ticket and a ``channel`` context column.

    Returns
    -------
    DemoDataset
        A fresh copy of the dataset.

    Raises
    ------
    ValueError
        If the name is not a built-in dataset.
    """
    try:
        return _DATASETS[name]()
    except KeyError:
        raise ValueError(
            f"Unknown demo dataset {name!r}. Choose from: "
            f"{', '.join(available_datasets())}."
        ) from None


def _check_rate(name: str, value: float) -> float:
    if isinstance(value, bool) or not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}.")
    return float(value)


def create_demo_project(
    storage_uri: "str | Path | Storage",
    *,
    dataset: str = DEFAULT_DATASET,
    labellers: Sequence[str] = DEFAULT_LABELLERS,
    overlap_fraction: float = DEFAULT_OVERLAP,
    seed: int = 0,
    simulate_fraction: float = 0.0,
    disagreement: float = DEFAULT_DISAGREEMENT,
    overwrite: bool = False,
) -> LabellingProject:
    """Create a labelling project from a demo dataset.

    Parameters
    ----------
    storage_uri : str, pathlib.Path or Storage
        Local directory or ``s3://bucket/prefix`` for the project.
    dataset : {"reviews", "tickets"}, default "tickets"
        The demo dataset to use.
    labellers : Sequence[str], default ("alice", "bob", "carol")
        Labeller IDs.
    overlap_fraction : float, default 0.2
        Fraction of items labelled by every labeller.
    seed : int, default 0
        Seed for the assignment and the simulated labels.
    simulate_fraction : float, default 0.0
        Fraction (0 to 1, rounded down to whole items) of each labeller's
        items to pre-label. Shared items are labelled first.
    disagreement : float, default 0.15
        Probability that each simulated field value differs from the
        reference label.
    overwrite : bool, default False
        Replace an existing project, including its saved labels.

    Returns
    -------
    LabellingProject
        The created project.

    Raises
    ------
    ValueError
        If the dataset, ``simulate_fraction`` or ``disagreement`` is
        invalid. Nothing is written in that case.
    ProjectExistsError
        If the location already holds a project and ``overwrite`` is False.
    """
    demo = load_demo_dataset(dataset)
    simulate_fraction = _check_rate("simulate_fraction", simulate_fraction)
    disagreement = _check_rate("disagreement", disagreement)

    project = create_project(
        demo.data,
        id_column=demo.id_column,
        text_column=demo.text_column,
        schema=demo.schema,
        descriptions=demo.descriptions,
        labellers=labellers,
        storage_uri=storage_uri,
        overlap_fraction=overlap_fraction,
        seed=seed,
        context_columns=list(demo.context_columns),
        overwrite=overwrite,
    )
    if simulate_fraction > 0:
        _simulate_labels(project, demo, simulate_fraction, disagreement)
    return project


def _simulate_labels(
    project: LabellingProject,
    demo: DemoDataset,
    simulate_fraction: float,
    disagreement: float,
) -> None:
    fields = fields_from_schema(demo.schema, demo.descriptions)
    reference = {
        str(row[demo.id_column]): {f.name: row[f.name] for f in fields}
        for row in demo.reference.to_dict("records")
    }
    shared = set(project.assignment.shared)
    for index, labeller in enumerate(project.labellers):
        rng = np.random.default_rng([project.seed, index])
        session = LabellerSession.open(project.storage, labeller)
        ordered = [i for i in session.items if i.id in shared] + [
            i for i in session.items if i.id not in shared
        ]
        count = math.floor(simulate_fraction * len(ordered))
        for item in ordered[:count]:
            values = {}
            for field in fields:
                value = reference[item.id][field.name]
                if rng.random() < disagreement:
                    others = [o for o in field.options if o != value]
                    value = others[int(rng.integers(len(others)))]
                values[field.name] = value
            session.save_label(item.id, values)


def compare_to_reference(
    project: LabellingProject, dataset: "str | DemoDataset"
) -> pd.DataFrame:
    """Compare consolidated human labels with a demo dataset's reference.

    Parameters
    ----------
    project : LabellingProject
        A project created from the demo dataset.
    dataset : str or DemoDataset
        The demo dataset, or its name.

    Returns
    -------
    pd.DataFrame
        One row per field with ``field``, ``n_items`` (items with a
        consolidated value), ``n_matching`` and ``match_rate`` (missing
        when ``n_items`` is 0).
    """
    demo = load_demo_dataset(dataset) if isinstance(dataset, str) else dataset
    consolidated = project.consolidated(include_unlabelled=True)
    merged = consolidated.merge(
        demo.reference,
        on=demo.id_column,
        how="left",
        suffixes=("", "_reference"),
        validate="one_to_one",
    )
    rows = []
    for field in demo.schema:
        labelled = merged[field].notna()
        n_items = int(labelled.sum())
        n_matching = int(
            (
                merged.loc[labelled, field].astype(object)
                == merged.loc[labelled, f"{field}_reference"].astype(object)
            ).sum()
        )
        rows.append(
            {
                "field": field,
                "n_items": n_items,
                "n_matching": n_matching,
                "match_rate": n_matching / n_items if n_items else np.nan,
            }
        )
    return pd.DataFrame(
        rows, columns=["field", "n_items", "n_matching", "match_rate"]
    )


def launch_command(location: "str | Path", labeller: str) -> str:
    """Return the shell command a labeller runs to open the interface."""
    return (
        f"python -m laurium.labelling {shlex.quote(str(location))} "
        f"--labeller {shlex.quote(labeller)}"
    )


def _fraction(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not between 0 and 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m laurium.labelling.demo",
        description=(
            "Create a demo labelling project from fictional data, then open "
            "the labelling interface with the printed commands."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "location",
        help="Where to create the project: a local folder or s3://bucket/prefix",
    )
    parser.add_argument(
        "--dataset",
        choices=available_datasets(),
        default=DEFAULT_DATASET,
        help="reviews: binary sentiment; tickets: four fields per ticket.",
    )
    parser.add_argument(
        "--labellers",
        nargs="+",
        default=list(DEFAULT_LABELLERS),
        metavar="ID",
        help="Labeller IDs.",
    )
    parser.add_argument(
        "--overlap",
        type=_fraction,
        default=DEFAULT_OVERLAP,
        help="Fraction of items labelled by every labeller (0 to 1).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--simulate",
        type=_fraction,
        default=0.0,
        metavar="FRACTION",
        help="Fraction of each labeller's items to pre-label (0 to 1).",
    )
    parser.add_argument(
        "--disagreement",
        type=_fraction,
        default=DEFAULT_DISAGREEMENT,
        metavar="RATE",
        help="Chance each simulated value differs from the reference.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing project and delete its labels.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Create a demo project from the command line.

    Parameters
    ----------
    argv : Sequence[str], optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        0 on success, 1 if the project could not be created.
    """
    args = build_parser().parse_args(argv)
    try:
        project = create_demo_project(
            args.location,
            dataset=args.dataset,
            labellers=args.labellers,
            overlap_fraction=args.overlap,
            seed=args.seed,
            simulate_fraction=args.simulate,
            disagreement=args.disagreement,
            overwrite=args.overwrite,
        )
    except ProjectExistsError:
        print(
            f"Error: {args.location} already contains a labelling project. "
            "Use --overwrite to replace it and delete its labels.",
            file=sys.stderr,
        )
        return 1
    except (LabellingError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    n_labelled = int(project.progress()["n_labelled"].sum())
    print(f"Created a '{args.dataset}' demo project at {project.uri}\n")
    print(project.summary().to_string(index=False))
    print(f"\nSimulated labels: {n_labelled}")
    print("\nEach labeller opens the labelling interface with:")
    for labeller in project.labellers:
        print(f"  {launch_command(args.location, labeller)}")
    if importlib.util.find_spec("marimo") is None:
        print("\nThe interface needs marimo: pip install 'laurium[labelling]'")
    return 0


if __name__ == "__main__":
    sys.exit(main())
