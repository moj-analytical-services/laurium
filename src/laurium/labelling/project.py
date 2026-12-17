"""Create and open human labelling projects."""

import datetime as dt
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from laurium.labelling._jsonio import (
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from laurium.labelling.agreement import agreement_table
from laurium.labelling.assignment import Assignment, assign
from laurium.labelling.errors import (
    ProjectExistsError,
    ProjectValidationError,
)
from laurium.labelling.fields import (
    FieldSpec,
    fields_from_schema,
    schema_from_fields,
)
from laurium.labelling.results import (
    collect_labels,
    consolidated_table,
    labels_table,
    progress_table,
)
from laurium.labelling.storage import (
    ADMIN_ITEMS_KEY,
    ASSIGNMENT_KEY,
    PROJECT_KEY,
    Storage,
    area_name,
    labeller_items_key,
    labeller_prefix,
    manifest_key,
    storage_from_uri,
)

FORMAT_VERSION = 1
RESERVED_COLUMNS = frozenset({"labeller", "saved_at", "n_labellers"})


class LabellingProject:
    """An analyst's view of a labelling project.

    Use :func:`create_project` or :func:`open_project` rather than creating
    this class directly. Opening a project needs access to the whole project
    location, including the admin area.

    Parameters
    ----------
    storage : Storage
        Storage rooted at the project location.
    config : dict
        The contents of ``admin/project.json``.
    assignment : Assignment
        The project's assignment.
    """

    def __init__(
        self, storage: Storage, config: dict[str, Any], assignment: Assignment
    ):
        self.storage = storage
        self.config = config
        self.assignment = assignment
        self.fields = [FieldSpec.from_dict(f) for f in config["fields"]]
        self._items: pd.DataFrame | None = None
        self._raw: list[dict[str, Any]] | None = None

    @property
    def uri(self) -> str:
        """The project location."""
        return self.storage.uri

    @property
    def labellers(self) -> list[str]:
        """Labeller IDs, as given at creation."""
        return list(self.config["labellers"])

    @property
    def schema(self) -> dict[str, Any]:
        """The Laurium schema, with original types."""
        return schema_from_fields(self.fields)

    @property
    def descriptions(self) -> dict[str, str]:
        """Field descriptions."""
        return {f.name: f.description for f in self.fields}

    @property
    def id_column(self) -> str:
        """Name of the item ID column."""
        return self.config["id_column"]

    @property
    def text_column(self) -> str:
        """Name of the text column."""
        return self.config["text_column"]

    @property
    def context_columns(self) -> list[str]:
        """Names of read-only context columns shown to labellers."""
        return list(self.config["context_columns"])

    @property
    def overlap_fraction(self) -> float:
        """Fraction of items labelled by every labeller."""
        return self.config["overlap_fraction"]

    @property
    def seed(self) -> int:
        """Random seed used for the assignment."""
        return self.config["seed"]

    def summary(self) -> pd.DataFrame:
        """Summarise assigned and shared items per labeller.

        Returns
        -------
        pd.DataFrame
            Columns ``labeller``, ``n_assigned`` and ``n_shared``.
        """
        return self.assignment.summary()

    def labeller_prefixes(self) -> dict[str, str]:
        """Return the storage location each labeller needs access to.

        Grant each labeller read and write access to their own location
        only. Never grant labellers access to the ``admin/`` area.

        Returns
        -------
        dict[str, str]
            Labeller ID to their storage location.
        """
        return {
            labeller: f"{self.uri}/{labeller_prefix(labeller)}"
            for labeller in self.labellers
        }

    def items(self) -> pd.DataFrame:
        """Return every item in the project.

        Returns
        -------
        pd.DataFrame
            The ID, text and context columns, in the original dataset
            order, with IDs restored to their original type.
        """
        if self._items is None:
            rows = self._raw_items()
            df = pd.DataFrame(
                {
                    self.id_column: [r["id"] for r in rows],
                    self.text_column: [r["text"] for r in rows],
                    **{
                        c: [r["context"].get(c) for r in rows]
                        for c in self.context_columns
                    },
                }
            )
            df[self.id_column] = self.restore_ids(df[self.id_column])
            self._items = df
        return self._items.copy()

    def _raw_items(self) -> list[dict[str, Any]]:
        """Return stored item records, in the original dataset order."""
        if self._raw is None:
            self._raw = read_jsonl(self.storage, ADMIN_ITEMS_KEY)
        return self._raw

    def progress(self) -> pd.DataFrame:
        """Report how many items each labeller has labelled.

        Returns
        -------
        pd.DataFrame
            Columns ``labeller``, ``n_assigned`` and ``n_labelled``.
        """
        return progress_table(self)

    def labels(self) -> pd.DataFrame:
        """Return every saved label, one row per labeller and item.

        Returns
        -------
        pd.DataFrame
            The ID column, ``labeller``, one column per schema field (in
            the field's type) and ``saved_at``.
        """
        return labels_table(self)

    def consolidated(self, include_unlabelled: bool = False) -> pd.DataFrame:
        """Return one row per item, resolving overlaps by majority vote.

        Where labellers disagree the most common value is used. Ties are
        left missing.

        Parameters
        ----------
        include_unlabelled : bool, default False
            Include items nobody has labelled, with missing field values.

        Returns
        -------
        pd.DataFrame
            The ID and text columns, one column per schema field named
            exactly as in the schema, and ``n_labellers``.
        """
        return consolidated_table(self, include_unlabelled)

    def agreement(self) -> pd.DataFrame:
        """Measure inter-rater agreement on the shared subset.

        Only shared items labelled by every labeller are used. Cohen's
        kappa is reported for two labellers and Fleiss' kappa for three or
        more. Free-text fields are marked not applicable.

        Returns
        -------
        pd.DataFrame
            One row per field with ``field``, ``n_items``, ``n_excluded``,
            ``percent_agreement`` (0 to 100), ``kappa``, ``kappa_type``
            and ``note``.
        """
        return agreement_table(
            self.fields,
            self.labellers,
            self.assignment.shared,
            collect_labels(self),
        )

    def restore_ids(self, ids: pd.Series) -> pd.Series:
        """Convert stored string IDs back to the original ID type.

        Parameters
        ----------
        ids : pd.Series
            IDs as stored (strings).

        Returns
        -------
        pd.Series
            IDs with the dtype of the original ID column where possible.
        """
        dtype = self.config.get("id_dtype", "object")
        try:
            if pd.api.types.is_bool_dtype(dtype):
                return ids.map({"True": True, "False": False}).astype(dtype)
            if pd.api.types.is_numeric_dtype(dtype):
                return ids.astype(dtype)
        except (TypeError, ValueError):
            pass
        return ids.astype(object)

    def __repr__(self) -> str:
        """Return a short description of the project."""
        return (
            f"LabellingProject(uri={self.uri!r}, "
            f"labellers={len(self.labellers)}, "
            f"fields={[f.name for f in self.fields]})"
        )


def _jsonable(value: Any) -> Any:
    if value is None or (np.isscalar(value) and pd.isna(value)):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _validate_inputs(
    df: pd.DataFrame,
    id_column: str,
    text_column: str,
    fields: list[FieldSpec],
    labellers: Sequence[str],
    overlap_fraction: float,
    seed: int,
    context_columns: list[str],
) -> list[str]:
    if not isinstance(df, pd.DataFrame):
        raise ProjectValidationError("df must be a pandas DataFrame.")
    if len(df) == 0:
        raise ProjectValidationError("The dataset has no rows.")
    for column in [id_column, text_column, *context_columns]:
        if column not in df.columns:
            raise ProjectValidationError(
                f"Column '{column}' is not in the dataset."
            )
    if id_column == text_column or {id_column, text_column} & set(
        context_columns
    ):
        raise ProjectValidationError(
            "The ID, text and context columns must all be different."
        )

    ids = df[id_column]
    if ids.isna().any():
        raise ProjectValidationError(
            f"ID column '{id_column}' contains missing values."
        )
    str_ids = [str(_jsonable(i)) for i in ids]
    if any(i == "" for i in str_ids):
        raise ProjectValidationError(
            f"ID column '{id_column}' contains empty values."
        )
    if len(set(str_ids)) != len(str_ids):
        raise ProjectValidationError(
            f"ID column '{id_column}' contains duplicate values."
        )
    if df[text_column].isna().any():
        raise ProjectValidationError(
            f"Text column '{text_column}' contains missing values."
        )

    taken = {id_column, text_column, *context_columns} | RESERVED_COLUMNS
    clashes = [f.name for f in fields if f.name in taken]
    if clashes:
        raise ProjectValidationError(
            f"Schema fields {clashes} clash with dataset columns or the "
            f"reserved names {sorted(RESERVED_COLUMNS)}."
        )

    if isinstance(labellers, str) or not labellers:
        raise ProjectValidationError("Give a list of at least 1 labeller.")
    areas = [area_name(labeller) for labeller in labellers]
    if len(set(areas)) != len(areas):
        raise ProjectValidationError(
            "Labeller IDs must be unique (ignoring case)."
        )

    if (
        isinstance(overlap_fraction, bool)
        or not isinstance(overlap_fraction, (int, float))
        or not 0 <= overlap_fraction <= 1
    ):
        raise ProjectValidationError(
            "overlap_fraction must be a number between 0 and 1."
        )
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ProjectValidationError("seed must be an integer.")
    return str_ids


def create_project(
    df: pd.DataFrame,
    *,
    id_column: str,
    text_column: str,
    schema: dict[str, Any],
    labellers: Sequence[str],
    storage_uri: "str | Path | Storage",
    descriptions: dict[str, str] | None = None,
    overlap_fraction: float = 0.0,
    seed: int = 0,
    context_columns: Sequence[str] | None = None,
    overwrite: bool = False,
) -> LabellingProject:
    """Create a labelling project and write it to storage.

    Parameters
    ----------
    df : pd.DataFrame
        The items to label.
    id_column : str
        Column with a unique ID for each item.
    text_column : str
        Column with the text to label.
    schema : dict[str, Any]
        Laurium schema: field name to ``Literal[...]``, ``bool``, ``int`` or
        ``str``.
    labellers : Sequence[str]
        Labeller IDs, for example email addresses.
    storage_uri : str, pathlib.Path or Storage
        Local directory or ``s3://bucket/prefix`` for the project.
    descriptions : dict[str, str], optional
        Guidance for each field, shown to labellers.
    overlap_fraction : float, default 0.0
        Fraction of items labelled by every labeller, for measuring
        inter-rater agreement. For example 0.1 shares 10% of items.
    seed : int, default 0
        Random seed for the assignment.
    context_columns : Sequence[str], optional
        Extra columns shown read-only to labellers.
    overwrite : bool, default False
        Replace an existing project, including its saved labels.

    Returns
    -------
    LabellingProject
        The created project.

    Raises
    ------
    ProjectValidationError
        If any input is invalid. Nothing is written in that case.
    ProjectExistsError
        If the location already holds labelling data and ``overwrite`` is
        False.
    """
    context_columns = list(context_columns or [])
    fields = fields_from_schema(schema, descriptions)
    str_ids = _validate_inputs(
        df,
        id_column,
        text_column,
        fields,
        labellers,
        overlap_fraction,
        seed,
        context_columns,
    )
    labellers = list(labellers)
    storage = storage_from_uri(storage_uri)

    if storage.list("admin/") or storage.list("labellers/"):
        if not overwrite:
            raise ProjectExistsError(
                f"{storage.uri} already contains a labelling project. Use "
                "overwrite=True to replace it and delete its labels."
            )
        storage.delete_prefix("admin/")
        storage.delete_prefix("labellers/")

    items = {
        item_id: {
            "id": item_id,
            "text": str(text),
            "context": {c: _jsonable(row[c]) for c in context_columns},
        }
        for item_id, text, (_, row) in zip(
            str_ids,
            df[text_column],
            df[context_columns].iterrows(),
            strict=True,
        )
    }
    assignment = assign(str_ids, labellers, float(overlap_fraction), seed)
    field_dicts = [f.to_dict() for f in fields]

    for labeller in labellers:
        write_json(
            storage,
            manifest_key(labeller),
            {
                "format_version": FORMAT_VERSION,
                "labeller": labeller,
                "fields": field_dicts,
                "context_columns": context_columns,
            },
        )
        write_jsonl(
            storage,
            labeller_items_key(labeller),
            (items[i] for i in assignment.orders[labeller]),
        )

    write_jsonl(storage, ADMIN_ITEMS_KEY, items.values())
    write_json(storage, ASSIGNMENT_KEY, assignment.to_dict())
    config = {
        "format_version": FORMAT_VERSION,
        "created_at": dt.datetime.now(dt.UTC).isoformat(),
        "fields": field_dicts,
        "labellers": labellers,
        "overlap_fraction": float(overlap_fraction),
        "seed": int(seed),
        "id_column": id_column,
        "id_dtype": str(df[id_column].dtype),
        "text_column": text_column,
        "context_columns": context_columns,
    }
    # Written last: its presence marks the project as complete.
    write_json(storage, PROJECT_KEY, config)
    return LabellingProject(storage, config, assignment)


def open_project(storage_uri: "str | Path | Storage") -> LabellingProject:
    """Open an existing labelling project as an analyst.

    Parameters
    ----------
    storage_uri : str, pathlib.Path or Storage
        Local directory or ``s3://bucket/prefix`` of the project.

    Returns
    -------
    LabellingProject
        The project.
    """
    storage = storage_from_uri(storage_uri)
    config = read_json(storage, PROJECT_KEY)
    assignment = Assignment.from_dict(read_json(storage, ASSIGNMENT_KEY))
    return LabellingProject(storage, config, assignment)
