"""Coordinator API for creating and analysing labelling projects.

Example
-------
>>> project = LabellingProject.create(  # doctest: +SKIP
...     data, schema, "s3://bucket/labelling/feedback",
...     labellers=["alice", "bob"], descriptions=descriptions, overlap=0.1,
... )
>>> project.progress()  # doctest: +SKIP
>>> results = project.collect()  # doctest: +SKIP
"""

import json
import uuid
import warnings
from collections.abc import Sequence
from typing import Any

import pandas as pd

from laurium.labelling import LabellingError
from laurium.labelling.agreement import agreement_report
from laurium.labelling.assign import (
    assign_records,
    overlap_only_labellers,
    validate_overlap,
)
from laurium.labelling.identity import validate_labeller_id
from laurium.labelling.schema import (
    FieldSpec,
    fields_from_json,
    fields_to_json,
    schema_hash,
    schema_to_fields,
)
from laurium.labelling.session import (
    FORMAT_VERSION,
    labeller_prefix,
    load_labels,
    utc_now,
)
from laurium.labelling.storage import ProjectStore, open_store

# Columns that collect() adds itself; input columns must not reuse them.
_RESULT_COLUMNS = {
    "record_id",
    "text",
    "labeller_id",
    "is_overlap",
    "status",
    "comment",
    "saved_at",
}

_KIND_DTYPES = {
    "text": "string",
    "integer": "Int64",
    "number": "Float64",
    "boolean": "boolean",
}


def field_dtype(field: FieldSpec) -> str:
    """Return the pandas dtype used for a field's output column.

    Parameters
    ----------
    field : FieldSpec
        Field to describe.

    Returns
    -------
    str
        A nullable pandas dtype, so values keep their type alongside nulls;
        ``object`` for choices that mix value types.
    """
    if field.kind != "choice":
        return _KIND_DTYPES[field.kind]
    types = {type(v) for v in field.allowed_values or ()}
    if types == {str}:
        return "string"
    if types == {bool}:
        return "boolean"
    if types == {int}:
        return "Int64"
    if types <= {int, float}:
        return "Float64"
    return "object"


def _typed_column(values: list[Any], field: FieldSpec) -> pd.Series:
    series = pd.Series(values, dtype="object")
    try:
        return series.astype(field_dtype(field))
    except (TypeError, ValueError):
        return series


def _validate_labellers(labellers: Sequence[str]) -> list[str]:
    if isinstance(labellers, str) or not isinstance(labellers, Sequence):
        raise LabellingError("labellers must be a list of labeller ids.")
    labellers = [validate_labeller_id(lab) for lab in labellers]
    if not labellers:
        raise LabellingError("At least one labeller is required.")
    if len(set(labellers)) != len(labellers):
        raise LabellingError("Each labeller must be listed only once.")
    return labellers


def _record_ids(data: pd.DataFrame, id_column: str | None) -> list[str]:
    if id_column is None:
        width = max(6, len(str(len(data) - 1)))
        return [f"{i:0{width}d}" for i in range(len(data))]
    if id_column not in data.columns:
        raise LabellingError(
            f"The id column '{id_column}' is not in the data."
        )
    column = data[id_column]
    if column.isna().any():
        raise LabellingError(
            f"The id column '{id_column}' has empty values; every record "
            "needs an id."
        )
    ids = column.astype(str).tolist()
    if len(set(ids)) != len(ids):
        raise LabellingError(
            f"Values in the id column '{id_column}' must be unique."
        )
    return ids


class LabellingProject:
    """A human labelling project stored under one location.

    Create with :meth:`create` or load with :meth:`open`; the constructor is
    internal.

    Parameters
    ----------
    store : ProjectStore
        Project store.
    config : dict
        Contents of ``project.json``.
    """

    def __init__(self, store: ProjectStore, config: dict[str, Any]) -> None:
        self._store = store
        self._config = config
        self._fields = fields_from_json(config["schema"])
        self._assignments: pd.DataFrame | None = None
        self._records: pd.DataFrame | None = None

    @classmethod
    def create(
        cls,
        data: pd.DataFrame,
        schema: dict[str, Any],
        location: str,
        labellers: list[str],
        *,
        descriptions: dict[str, str] | None = None,
        text_column: str = "text",
        id_column: str | None = None,
        overlap: float = 0.0,
        seed: int = 0,
    ) -> "LabellingProject":
        """Create a labelling project and assign records to labellers.

        Parameters
        ----------
        data : pandas.DataFrame
            Records to label. Columns other than the text and id columns are
            kept for the coordinator only and never shown to labellers.
        schema : dict[str, type]
            Laurium schema, e.g. ``{"label": Literal[0, 1]}``.
        location : str
            Empty project root: ``s3://bucket/prefix`` or a local path.
        labellers : list[str]
            Labeller ids (Analytical Platform usernames).
        descriptions : dict[str, str], optional
            Guidance for each field, shown to labellers.
        text_column : str, default "text"
            Column holding the text to label.
        id_column : str, optional
            Column of unique record ids; zero-padded row positions
            (``"000000"``, ``"000001"``, ...) are used if omitted.
        overlap : float, default 0.0
            Proportion of records labelled by every labeller, in [0, 1].
        seed : int, default 0
            Random seed for assignment.

        Returns
        -------
        LabellingProject
            The new project.

        Raises
        ------
        LabellingError
            For invalid inputs or if ``location`` already holds a project.

        Warns
        -----
        UserWarning
            If some labellers receive only overlap records.
        """
        if not isinstance(data, pd.DataFrame):
            raise LabellingError("data must be a pandas DataFrame.")
        if data.empty:
            raise LabellingError("The dataset is empty; nothing to label.")
        if text_column not in data.columns:
            raise LabellingError(
                f"The text column '{text_column}' is not in the data. "
                f"Columns: {', '.join(map(str, data.columns))}."
            )
        fields = schema_to_fields(schema, descriptions)
        labellers = _validate_labellers(labellers)
        overlap = validate_overlap(overlap)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise LabellingError("seed must be an integer.")
        ids = _record_ids(data, id_column)

        passthrough = data.drop(
            columns=[text_column] + ([id_column] if id_column else [])
        ).reset_index(drop=True)
        reserved = _RESULT_COLUMNS | {f.name for f in fields}
        clashes = reserved & set(passthrough.columns)
        if clashes:
            raise LabellingError(
                f"Rename column(s) {', '.join(sorted(clashes))}: they clash "
                "with output columns (or pass id_column / text_column)."
            )
        records = pd.concat(
            [
                pd.DataFrame(
                    {
                        "record_id": ids,
                        "text": [
                            None if pd.isna(t) else str(t)
                            for t in data[text_column]
                        ],
                    }
                ),
                passthrough,
            ],
            axis=1,
        )

        store = open_store(location)
        if store.exists("project.json"):
            raise LabellingError(
                f"{location} already contains a labelling project; choose "
                "an empty location or open it with LabellingProject.open."
            )

        assignments = assign_records(ids, labellers, overlap, seed)
        only_overlap = overlap_only_labellers(assignments)
        if only_overlap:
            warnings.warn(
                f"{len(only_overlap)} labeller(s) received only overlap "
                f"records ({', '.join(only_overlap)}) because there are more "
                "labellers than non-overlap records.",
                UserWarning,
                stacklevel=2,
            )

        project_id = str(uuid.uuid4())
        hashed = schema_hash(fields)
        config = {
            "format_version": FORMAT_VERSION,
            "project_id": project_id,
            "created_at": utc_now(),
            "text_column": text_column,
            "id_column": id_column,
            "labellers": labellers,
            "overlap": overlap,
            "seed": seed,
            "schema": fields_to_json(fields),
            "schema_hash": hashed,
        }

        store.write_parquet("records.parquet", records)
        store.write_parquet("assignments.parquet", assignments)
        texts = records[["record_id", "text"]]
        for labeller in labellers:
            prefix = labeller_prefix(labeller)
            own = assignments.loc[assignments["labeller_id"] == labeller]
            own = own.merge(texts, on="record_id", how="left")
            store.write_parquet(
                f"{prefix}/records.parquet",
                own[["record_id", "text", "position", "is_overlap"]]
                .sort_values("position")
                .reset_index(drop=True),
            )
            store.write_json(
                f"{prefix}/task.json",
                {
                    "format_version": FORMAT_VERSION,
                    "project_id": project_id,
                    "labeller_id": labeller,
                    "schema": config["schema"],
                    "schema_hash": hashed,
                },
            )
        # Written last so a failed create can simply be re-run.
        store.write_json("project.json", config)
        return cls(store, config)

    @classmethod
    def open(cls, location: str) -> "LabellingProject":
        """Open an existing project (coordinator access required).

        Parameters
        ----------
        location : str
            Project root.

        Returns
        -------
        LabellingProject
            The project.

        Raises
        ------
        LabellingError
            If no project exists there or its format is unsupported.
        """
        store = open_store(location)
        if not store.exists("project.json"):
            raise LabellingError(f"No labelling project found at {location}.")
        config = store.read_json("project.json")
        if config.get("format_version") != FORMAT_VERSION:
            raise LabellingError(
                f"Unsupported project format_version "
                f"{config.get('format_version')!r}; update laurium."
            )
        return cls(store, config)

    @property
    def location(self) -> str:
        """Project root location."""
        return self._store.location

    @property
    def project_id(self) -> str:
        """Unique project id."""
        return self._config["project_id"]

    @property
    def labellers(self) -> list[str]:
        """Labeller ids, in the order given at creation."""
        return list(self._config["labellers"])

    @property
    def overlap(self) -> float:
        """Proportion of records labelled by every labeller."""
        return self._config["overlap"]

    @property
    def seed(self) -> int:
        """Random seed used for assignment."""
        return self._config["seed"]

    @property
    def schema(self) -> list[FieldSpec]:
        """Labelling fields, in display order."""
        return list(self._fields)

    @property
    def schema_hash(self) -> str:
        """SHA-256 hash identifying the schema."""
        return self._config["schema_hash"]

    def assignments(self) -> pd.DataFrame:
        """Return the full assignment table.

        Returns
        -------
        pandas.DataFrame
            Columns ``record_id``, ``labeller_id``, ``is_overlap`` and
            ``position``.
        """
        if self._assignments is None:
            self._assignments = self._store.read_parquet("assignments.parquet")
        return self._assignments.copy()

    def _record_table(self) -> pd.DataFrame:
        if self._records is None:
            self._records = self._store.read_parquet("records.parquet")
        return self._records

    def _all_labels(self) -> dict[tuple[str, str], dict[str, Any]]:
        labels = {}
        for labeller in self.labellers:
            for record_id, label in load_labels(self._store, labeller).items():
                labels[labeller, record_id] = label
        return labels

    def access_paths(self) -> dict[str, str]:
        """Return the storage path to grant each labeller.

        Grant each labeller read/write access restricted to this path (for
        example in the Analytical Platform Control Panel).

        Returns
        -------
        dict[str, str]
            Labeller id mapped to ``<location>/labellers/<labeller_id>``.
        """
        return {
            labeller: f"{self.location}/{labeller_prefix(labeller)}"
            for labeller in self.labellers
        }

    def progress(self) -> pd.DataFrame:
        """Summarise each labeller's progress.

        Returns
        -------
        pandas.DataFrame
            Columns ``labeller_id``, ``assigned``, ``labelled``, ``flagged``
            and ``remaining``.
        """
        assignments = self.assignments()
        labels = self._all_labels()
        rows = []
        for labeller in self.labellers:
            own = assignments.loc[
                assignments["labeller_id"] == labeller, "record_id"
            ]
            statuses = [
                labels[labeller, rid]["status"]
                for rid in own
                if (labeller, rid) in labels
            ]
            labelled = statuses.count("labelled")
            flagged = statuses.count("flagged")
            rows.append(
                {
                    "labeller_id": labeller,
                    "assigned": len(own),
                    "labelled": labelled,
                    "flagged": flagged,
                    "remaining": len(own) - labelled - flagged,
                }
            )
        return pd.DataFrame(rows)

    def collect(self) -> pd.DataFrame:
        """Combine every labeller's labels into one table.

        Returns
        -------
        pandas.DataFrame
            One row per assignment, ordered by record (as in the input data)
            then labeller: ``record_id``, ``text``, ``labeller_id``,
            ``is_overlap``, ``status`` (``unlabelled``, ``labelled`` or
            ``flagged``), one column per field (null unless labelled, using
            nullable dtypes), ``comment``, ``saved_at`` (UTC) and any extra
            columns from the input data.

        Warns
        -----
        UserWarning
            If any label was saved under a different schema version.
        """
        records = self._record_table()[["record_id", "text"]]
        record_order = {rid: i for i, rid in enumerate(records["record_id"])}
        labeller_order = {lab: i for i, lab in enumerate(self.labellers)}
        rows = self.assignments().merge(records, on="record_id", how="left")
        rows = rows.assign(
            _r=rows["record_id"].map(record_order),
            _l=rows["labeller_id"].map(labeller_order),
        ).sort_values(["_r", "_l"], ignore_index=True)

        labels = self._all_labels()
        found = [
            labels.get(key)
            for key in zip(rows["labeller_id"], rows["record_id"], strict=True)
        ]
        mismatched = sum(
            1
            for label in found
            if label and label.get("schema_hash") != self.schema_hash
        )
        if mismatched:
            warnings.warn(
                f"{mismatched} label(s) were saved with a different schema "
                "version than the project; check those values.",
                UserWarning,
                stacklevel=2,
            )

        def values_of(label: dict | None) -> dict:
            if label and label.get("status") == "labelled":
                return label.get("values") or {}
            return {}

        result = pd.DataFrame(
            {
                "record_id": rows["record_id"],
                "text": rows["text"],
                "labeller_id": rows["labeller_id"],
                "is_overlap": rows["is_overlap"].astype(bool),
                "status": [
                    label["status"] if label else "unlabelled"
                    for label in found
                ],
            }
        )
        for field in self._fields:
            result[field.name] = _typed_column(
                [values_of(label).get(field.name) for label in found], field
            )
        result["comment"] = [
            label.get("comment") if label else None for label in found
        ]
        result["saved_at"] = pd.to_datetime(
            [label.get("saved_at") if label else None for label in found],
            utc=True,
            format="ISO8601",
        )
        extra = self._record_table().drop(columns=["text"])
        if len(extra.columns) > 1:
            result = result.merge(extra, on="record_id", how="left")
        return result

    def consensus(self) -> pd.DataFrame:
        """Return one row per record with a single value per field.

        Returns
        -------
        pandas.DataFrame
            ``record_id``, ``text`` and, for each field, the value and a
            ``<field>__agreement`` column: ``single`` (exactly one
            non-flagged label), ``agreed`` (two or more labels, all equal),
            ``disagreed`` (labels differ; value is null) or ``missing`` (no
            non-flagged label yet).
        """
        collected = self.collect()
        labelled = collected.loc[collected["status"] == "labelled"]
        groups = dict(tuple(labelled.groupby("record_id", sort=False)))
        records = self._record_table()[["record_id", "text"]]
        result = records.reset_index(drop=True).copy()
        for field in self._fields:
            values, status = [], []
            for rid in records["record_id"]:
                group = groups.get(rid)
                answers = (
                    []
                    if group is None
                    else group[field.name].dropna().tolist()
                )
                distinct = {json.dumps(_plain(v)) for v in answers}
                if not answers:
                    values.append(None)
                    status.append("missing")
                elif len(distinct) > 1:
                    values.append(None)
                    status.append("disagreed")
                else:
                    values.append(answers[0])
                    status.append("single" if len(answers) == 1 else "agreed")
            result[field.name] = _typed_column(values, field)
            result[f"{field.name}__agreement"] = status
        return result

    def agreement(self) -> pd.DataFrame:
        """Compute inter-rater agreement per field on overlap records.

        Returns
        -------
        pandas.DataFrame
            One row per field; see
            :func:`laurium.labelling.agreement.agreement_report`. Never
            raises when agreement cannot be computed; the ``note`` column
            explains why.
        """
        return agreement_report(self.collect(), self._fields)


def _plain(value: Any) -> Any:
    return value.item() if hasattr(value, "item") else value
