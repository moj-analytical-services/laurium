"""Demo data and a demo labelling project.

The demo uses 40 short, made-up customer feedback texts. No text comes from
a real person. Each text has *reference labels*: the labels that the text
was written to have. They are for demonstration only. They are not a gold
standard.

The demo project has four labellers:

- ``demo_user`` has no labels. Use this name to try the app.
- ``labeller_a``, ``labeller_b`` and ``labeller_c`` have simulated labels.
  They make mistakes at different rates, so they do not always agree.

Example::

    from laurium.labelling.demo import create_demo_project

    create_demo_project("./laurium-labelling-demo")
"""

from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from laurium.labelling.fields import FieldSpec
from laurium.labelling.labels import coerce_labels
from laurium.labelling.storage import (
    ProjectConfig,
    build_assignment_tables,
    create_labelling_project,
    is_s3_path,
    save_labeller_labels,
)

DEMO_DATA_FILE = Path(__file__).with_name("demo_data") / "feedback.csv"

DEMO_SCHEMA: dict[str, Any] = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}
DEMO_DESCRIPTIONS = {
    "sentiment": "Customer's emotional tone",
    "urgency": "How quickly this needs attention (1=low, 5=urgent)",
    "department": "Which department should handle this",
    "action_required": "Whether immediate action is needed",
}
DEMO_CONTEXT_COLUMNS = ["channel"]

DEMO_USER = "demo_user"
SIMULATED_ERROR_RATES = {
    "labeller_a": 0.1,
    "labeller_b": 0.2,
    "labeller_c": 0.35,
}
DEMO_LABELLERS = [DEMO_USER, *SIMULATED_ERROR_RATES]
DEMO_OVERLAP_FRACTION = 0.25
DEMO_SEED = 0
SKIP_NOTE = "Not sure about this one."

_START_TIME = pd.Timestamp("2026-01-05T09:00:00Z")


def load_demo_data() -> pd.DataFrame:
    """Load the demo texts and their reference labels.

    Returns
    -------
    pd.DataFrame
        One row per text. The columns are ``ref`` (a unique id), ``text``,
        ``channel`` (shown to labellers as context), and one column per
        field in ``DEMO_SCHEMA`` with the reference label.
    """
    return pd.read_csv(DEMO_DATA_FILE)


def _is_int_scale(values: list[Any]) -> bool:
    return all(
        isinstance(value, int) and not isinstance(value, bool)
        for value in values
    )


def _wrong_value(spec: FieldSpec, value: Any, rng: np.random.Generator) -> Any:
    """Return a different allowed value, as a labeller might choose."""
    if spec.kind == "bool":
        return not value
    if spec.kind != "literal":
        return value
    values = list(spec.values or [])
    ordered = sorted(values) if _is_int_scale(values) else values
    position = ordered.index(value)
    options = (
        [
            ordered[index]
            for index in (position - 1, position + 1)
            if 0 <= index < len(ordered)
        ]
        if _is_int_scale(values)
        else [option for option in values if option != value]
    )
    return options[rng.integers(len(options))] if options else value


def _simulate_one(
    assignment: pd.DataFrame,
    reference: pd.DataFrame,
    specs: list[FieldSpec],
    labeller: str,
    error_rate: float,
    skip_rate: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    ids = assignment["id"].tolist()
    expected = reference.set_index("id").loc[ids]
    count = len(ids)
    skipped = (rng.random(count) < skip_rate).tolist()
    values = {
        spec.name: [
            _wrong_value(spec, value, rng) if wrong else value
            for value, wrong in zip(
                expected[spec.name].tolist(),
                rng.random(count) < error_rate,
                strict=True,
            )
        ]
        for spec in specs
    }
    table = pd.DataFrame(
        {
            "id": ids,
            "labeller": labeller,
            "skipped": skipped,
            "note": [SKIP_NOTE if skip else None for skip in skipped],
            "labelled_at": _START_TIME
            + pd.to_timedelta(np.arange(count) * 2, unit="min"),
        }
        | {
            name: [
                None if skip else value
                for value, skip in zip(column, skipped, strict=True)
            ]
            for name, column in values.items()
        }
    )
    return coerce_labels(table, specs)


def simulate_labels(
    assignments: dict[str, pd.DataFrame],
    reference: pd.DataFrame,
    specs: list[FieldSpec],
    error_rates: dict[str, float],
    skip_rate: float = 0.05,
    seed: int = DEMO_SEED,
) -> dict[str, pd.DataFrame]:
    """Make labels that look like labels from people.

    Each simulated labeller starts from the reference labels and makes
    mistakes at random. A mistake in a ``Literal`` field of integers (for
    example a 1 to 5 scale) moves the value up or down by one step. A
    mistake in another ``Literal`` field chooses a different allowed
    value. A mistake in a ``bool`` field gives the other value. Other field
    types are copied from the reference without mistakes.

    Parameters
    ----------
    assignments : dict[str, pd.DataFrame]
        Maps labeller names to their assignment tables. Each table must
        have an ``id`` column.
    reference : pd.DataFrame
        The reference labels. It has an ``id`` column and one column per
        spec.
    specs : list[FieldSpec]
        The fields to label.
    error_rates : dict[str, float]
        Maps each simulated labeller to the chance (0 to 1) of a mistake in
        each field.
    skip_rate : float, optional
        The chance (0 to 1) that a labeller skips a text. Skipped texts
        have no field values and have a note. Default is 0.05.
    seed : int, optional
        Seed for the random choices. Default is 0.

    Returns
    -------
    dict[str, pd.DataFrame]
        Maps each labeller in ``error_rates`` to a label table, in the
        order of their assignment. The label times are fixed, so the same
        inputs always give the same tables.
    """
    return {
        labeller: _simulate_one(
            assignments[labeller],
            reference,
            specs,
            labeller,
            error_rate,
            skip_rate,
            np.random.default_rng([seed, index]),
        )
        for index, (labeller, error_rate) in enumerate(error_rates.items())
    }


def create_demo_project(
    project_path: str | Path, with_labels: bool = True
) -> ProjectConfig:
    """Create a local labelling project with the demo data.

    Parameters
    ----------
    project_path : str or pathlib.Path
        A new local folder.
    with_labels : bool, optional
        If True (the default), save simulated labels for ``labeller_a``,
        ``labeller_b`` and ``labeller_c``. ``demo_user`` never gets labels.

    Returns
    -------
    ProjectConfig
        The saved project settings.

    Raises
    ------
    ValueError
        If ``project_path`` is an S3 path.
    FileExistsError
        If a project already exists at ``project_path``.
    """
    if is_s3_path(project_path):
        raise ValueError(
            "The demo project must be a local folder, not an S3 path."
        )
    data = load_demo_data()
    config = create_labelling_project(
        data=data[["ref", "text", *DEMO_CONTEXT_COLUMNS]],
        schema=DEMO_SCHEMA,
        descriptions=DEMO_DESCRIPTIONS,
        labellers=DEMO_LABELLERS,
        project_path=project_path,
        text_column="text",
        id_column="ref",
        context_columns=DEMO_CONTEXT_COLUMNS,
        overlap_fraction=DEMO_OVERLAP_FRACTION,
        seed=DEMO_SEED,
    )
    if with_labels:
        simulated = simulate_labels(
            build_assignment_tables(data, config),
            data.rename(columns={"ref": "id"}),
            config.fields,
            SIMULATED_ERROR_RATES,
        )
        for labeller, table in simulated.items():
            save_labeller_labels(project_path, config, labeller, table)
    return config


def labels_to_csv(labels: pd.DataFrame) -> str:
    """Return a label table as CSV text.

    Parameters
    ----------
    labels : pd.DataFrame
        A label table, for example from
        ``laurium.labelling.results.load_labels``.

    Returns
    -------
    str
        The CSV text. Label times are in ISO 8601 form (UTC).
    """
    return labels.assign(
        labelled_at=labels["labelled_at"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    ).to_csv(index=False, lineterminator="\n")
