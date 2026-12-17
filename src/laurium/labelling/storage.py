"""Read and write labelling projects on local disk or in Amazon S3.

A labelling project is a folder with this layout::

    <project>/
        config.json                     # ProjectConfig
        assignments/<labeller>.parquet  # id, text, context columns, is_overlap
        labels/<labeller>.parquet       # see laurium.labelling.labels

Paths that start with ``s3://`` are read and written with boto3. Other paths
are local paths.
"""

import io
import numbers
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import boto3
import pandas as pd
from botocore.exceptions import ClientError
from pydantic import BaseModel

from laurium.labelling.assign import assign_items, check_labeller_names
from laurium.labelling.fields import FieldSpec, schema_to_specs
from laurium.labelling.labels import (
    check_label_table,
    coerce_labels,
    empty_labels,
)

ASSIGNMENT_COLUMNS = ("id", "text", "is_overlap")
INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


class ProjectConfig(BaseModel):
    """Settings for one labelling project.

    Attributes
    ----------
    fields : list[FieldSpec]
        The fields that labellers fill in.
    labellers : list[str]
        The labeller names.
    text_column : str
        The name of the text column in the original data.
    id_column : str or None
        The name of the id column in the original data. None means the
        data frame index was used.
    context_columns : list[str]
        Extra columns shown to the labeller next to the text.
    overlap_fraction : float
        Fraction of texts assigned to every labeller.
    seed : int
        Seed used to assign texts to labellers.
    created_at : datetime
        When the project was created (UTC).
    """

    fields: list[FieldSpec]
    labellers: list[str]
    text_column: str
    id_column: str | None
    context_columns: list[str]
    overlap_fraction: float
    seed: int
    created_at: datetime


def _join(base: str | Path, *parts: str) -> str:
    return "/".join([str(base).rstrip("/"), *parts])


def is_s3_path(path: str | Path) -> bool:
    """Return True if a path is an Amazon S3 path (``s3://...``)."""
    return str(path).startswith("s3://")


def _split_s3(path: str) -> tuple[str, str]:
    bucket, _, key = path.removeprefix("s3://").partition("/")
    return bucket, key


def _s3_client() -> Any:
    return boto3.client("s3")


def _exists(path: str) -> bool:
    if not is_s3_path(path):
        return Path(path).exists()
    bucket, key = _split_s3(path)
    try:
        _s3_client().head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
            return False
        raise
    return True


def _read_bytes(path: str) -> bytes:
    if not is_s3_path(path):
        return Path(path).read_bytes()
    bucket, key = _split_s3(path)
    return _s3_client().get_object(Bucket=bucket, Key=key)["Body"].read()


def _write_bytes(path: str, data: bytes) -> None:
    if not is_s3_path(path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)
        return
    bucket, key = _split_s3(path)
    _s3_client().put_object(Bucket=bucket, Key=key, Body=data)


def _read_parquet(path: str) -> pd.DataFrame:
    return pd.read_parquet(io.BytesIO(_read_bytes(path)))


def _write_parquet(data: pd.DataFrame, path: str) -> None:
    buffer = io.BytesIO()
    data.to_parquet(buffer, index=False)
    _write_bytes(path, buffer.getvalue())


def config_path(project_path: str | Path) -> str:
    """Return the path of the project config file."""
    return _join(project_path, "config.json")


def assignment_path(project_path: str | Path, labeller: str) -> str:
    """Return the path of a labeller's assignment file."""
    return _join(project_path, "assignments", f"{labeller}.parquet")


def labels_path(project_path: str | Path, labeller: str) -> str:
    """Return the path of a labeller's label file."""
    return _join(project_path, "labels", f"{labeller}.parquet")


def _check_columns(
    data: pd.DataFrame,
    text_column: str,
    id_column: str | None,
    context_columns: list[str],
) -> None:
    needed = [text_column, *context_columns] + (
        [id_column] if id_column else []
    )
    missing = [column for column in needed if column not in data.columns]
    if missing:
        raise ValueError(f"Columns {missing} are not in the data.")
    reserved = [c for c in context_columns if c in ASSIGNMENT_COLUMNS]
    if reserved:
        raise ValueError(
            f"Context columns {reserved} have reserved names. "
            f"Rename them; do not use {list(ASSIGNMENT_COLUMNS)}."
        )
    if data[text_column].isna().any():
        raise ValueError(f"Column '{text_column}' has missing text.")


def build_assignment_tables(
    data: pd.DataFrame,
    config: ProjectConfig,
) -> dict[str, pd.DataFrame]:
    """Build one assignment table per labeller.

    Parameters
    ----------
    data : pd.DataFrame
        The texts to label.
    config : ProjectConfig
        The project settings.

    Returns
    -------
    dict[str, pd.DataFrame]
        Maps each labeller name to a table with columns ``id``, ``text``,
        the context columns, and ``is_overlap``, in labelling order.

    Raises
    ------
    ValueError
        If columns are missing or reserved, text is missing, or ids are
        missing, not unique, or integers too large for int64.
    """
    _check_columns(
        data, config.text_column, config.id_column, config.context_columns
    )
    ids = (
        data[config.id_column] if config.id_column else data.index.to_series()
    )
    if ids.isna().any():
        raise ValueError("Ids must not be missing.")
    if any(
        isinstance(value, numbers.Integral)
        and not INT64_MIN <= int(value) <= INT64_MAX
        for value in ids.tolist()
    ):
        raise ValueError(
            "Integer ids must fit in a 64-bit signed integer (int64). "
            "Convert large ids to strings."
        )
    items = pd.DataFrame(
        {"id": ids.to_numpy(), "text": data[config.text_column].to_numpy()}
        | {c: data[c].to_numpy() for c in config.context_columns}
    )
    assignments = assign_items(
        ids.tolist(), config.labellers, config.overlap_fraction, config.seed
    )
    merged = assignments.merge(items, on="id", how="left", sort=False)
    columns = ["id", "text", *config.context_columns, "is_overlap"]
    return {
        labeller: merged.loc[
            merged["labeller"] == labeller, columns
        ].reset_index(drop=True)
        for labeller in config.labellers
    }


def create_labelling_project(
    data: pd.DataFrame,
    schema: dict[str, Any],
    descriptions: dict[str, str],
    labellers: list[str],
    project_path: str | Path,
    text_column: str = "text",
    id_column: str | None = None,
    context_columns: list[str] | None = None,
    overlap_fraction: float = 0.0,
    seed: int = 0,
) -> ProjectConfig:
    """Create a labelling project and assign texts to labellers.

    Each labeller also gets an empty label file. Then a labeller only needs
    permission to read and write their own files, not to list the folder.

    Parameters
    ----------
    data : pd.DataFrame
        The texts to label.
    schema : dict[str, Any]
        The Laurium schema. Maps field names to ``Literal[...]``, ``bool``,
        ``str``, ``int`` or ``float``.
    descriptions : dict[str, str]
        Maps field names to descriptions. These are shown to labellers.
    labellers : list[str]
        Labeller names. On the Analytical Platform, use each person's
        Analytical Platform username.
    project_path : str or pathlib.Path
        A new local folder or an ``s3://`` path.
    text_column : str, optional
        The column with the text to label. Default is "text".
    id_column : str, optional
        A column with unique ids. If None, the data frame index is used.
    context_columns : list[str], optional
        Extra columns to show next to the text.
    overlap_fraction : float, optional
        Fraction of texts assigned to every labeller. Default is 0.
    seed : int, optional
        Seed for assigning texts. Default is 0.

    Returns
    -------
    ProjectConfig
        The saved project settings.

    Raises
    ------
    FileExistsError
        If a project already exists at ``project_path``.
    ValueError
        If the inputs are not valid.
    TypeError
        If a schema field type is not supported.
    """
    project_path = str(project_path)
    if _exists(config_path(project_path)):
        raise FileExistsError(
            f"A labelling project already exists at {project_path}."
        )
    check_labeller_names(labellers)
    config = ProjectConfig(
        fields=schema_to_specs(schema, descriptions),
        labellers=list(labellers),
        text_column=text_column,
        id_column=id_column,
        context_columns=list(context_columns or []),
        overlap_fraction=overlap_fraction,
        seed=seed,
        created_at=datetime.now(UTC),
    )
    tables = build_assignment_tables(data, config)
    for labeller, table in tables.items():
        _write_parquet(table, assignment_path(project_path, labeller))
        _write_parquet(
            empty_labels(config.fields), labels_path(project_path, labeller)
        )
    _write_bytes(
        config_path(project_path),
        config.model_dump_json(indent=2).encode("utf-8"),
    )
    return config


def load_config(project_path: str | Path) -> ProjectConfig:
    """Load the settings of a labelling project.

    Parameters
    ----------
    project_path : str or pathlib.Path
        The project folder or ``s3://`` path.

    Returns
    -------
    ProjectConfig
        The project settings.
    """
    return ProjectConfig.model_validate_json(
        _read_bytes(config_path(str(project_path)))
    )


def _check_known_labeller(config: ProjectConfig, labeller: str) -> None:
    if labeller not in config.labellers:
        raise ValueError(
            f"'{labeller}' is not a labeller in this project. "
            "Ask the project owner to add you."
        )


def load_assignment(
    project_path: str | Path, config: ProjectConfig, labeller: str
) -> pd.DataFrame:
    """Load the texts assigned to one labeller.

    Parameters
    ----------
    project_path : str or pathlib.Path
        The project folder or ``s3://`` path.
    config : ProjectConfig
        The project settings.
    labeller : str
        The labeller name.

    Returns
    -------
    pd.DataFrame
        The assignment table, in labelling order.

    Raises
    ------
    ValueError
        If ``labeller`` is not in the project.
    """
    _check_known_labeller(config, labeller)
    return _read_parquet(assignment_path(str(project_path), labeller))


def load_labeller_labels(
    project_path: str | Path, config: ProjectConfig, labeller: str
) -> pd.DataFrame:
    """Load the labels saved by one labeller.

    Parameters
    ----------
    project_path : str or pathlib.Path
        The project folder or ``s3://`` path.
    config : ProjectConfig
        The project settings.
    labeller : str
        The labeller name.

    Returns
    -------
    pd.DataFrame
        The label table. It is empty if the labeller has not saved any
        labels yet.

    Raises
    ------
    ValueError
        If ``labeller`` is not in the project.
    """
    _check_known_labeller(config, labeller)
    path = labels_path(str(project_path), labeller)
    if not _exists(path):
        return empty_labels(config.fields)
    return coerce_labels(_read_parquet(path), config.fields)


def save_labeller_labels(
    project_path: str | Path,
    config: ProjectConfig,
    labeller: str,
    labels: pd.DataFrame,
) -> None:
    """Save all labels for one labeller, replacing the old file.

    Parameters
    ----------
    project_path : str or pathlib.Path
        The project folder or ``s3://`` path.
    config : ProjectConfig
        The project settings.
    labeller : str
        The labeller name.
    labels : pd.DataFrame
        The full label table for this labeller.

    Raises
    ------
    ValueError
        If ``labeller`` is not in the project, the table has rows for
        another labeller, or the table is not valid (see
        ``laurium.labelling.labels.check_label_table``).
    """
    _check_known_labeller(config, labeller)
    table = coerce_labels(labels, config.fields)
    check_label_table(table, config.fields)
    if not (table["labeller"] == labeller).all():
        raise ValueError("All rows must belong to the given labeller.")
    _write_parquet(table, labels_path(str(project_path), labeller))
