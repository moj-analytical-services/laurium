"""Create labelling Assignments and work through them."""

import math
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from laurium.labelling import _storage
from laurium.labelling._fields import (
    FieldSpec,
    parse_schema,
    validate_values,
)

PROJECT_FILE = "project.json"
GENERATED_ID_COLUMN = "record_id"
RESERVED_COLUMNS = ("labeller", "skipped", "skip_reason", "timestamp")
_LABELLER_NAME = re.compile(r"[A-Za-z0-9._-]+")


@dataclass(frozen=True)
class Record:
    """One unit of data to be labelled.

    Attributes
    ----------
    id : Any
        The Record's identifier, from the ID column.
    text : str
        The text to be labelled.
    context : dict
        Display-only values from the context columns, keyed by column name.
    """

    id: Any
    text: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Response:
    """What a Labeller last recorded for one Record: a label or a Skip.

    Attributes
    ----------
    record_id : Any
        The ID of the Record this Response is for.
    values : dict or None
        Field values keyed by Field name, or ``None`` for a Skip.
    skipped : bool
        Whether the Labeller Skipped the Record.
    skip_reason : str or None
        The Labeller's optional reason for a Skip.
    timestamp : str
        When the Response was saved, as an ISO 8601 UTC timestamp.
    """

    record_id: Any
    values: dict[str, Any] | None
    skipped: bool
    skip_reason: str | None
    timestamp: str


def create_assignments(
    df: pd.DataFrame,
    schema: dict[str, Any],
    descriptions: dict[str, str],
    labellers: list[str],
    location: str | Path,
    *,
    text_column: str,
    id_column: str | None = None,
    context_columns: list[str] | None = None,
    guidelines: str | None = None,
    overlap: float = 0.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Allocate Records to Labellers and write one Assignment each.

    Every Labeller labels the Overlap Subset; all other Records are split
    as evenly as possible so that each is labelled by exactly one Labeller.
    Each Labeller sees their Records in their own random order, so Overlap
    Subset Records cannot be told apart from the rest.

    Parameters
    ----------
    df : pandas.DataFrame
        The data to label, one Record per row.
    schema : dict[str, type]
        The Schema, mapping Field names to types, as used for LLM
        extraction. Supported types are ``Literal[...]``, ``bool``, ``str``,
        ``int``, ``float`` (optionally with bounds, e.g.
        ``Annotated[int, Field(ge=1, le=5)]``), ``list[Literal[...]]``, and
        ``Optional`` versions of these. Other constraints, such as
        ``max_length`` or ``pattern``, are rejected.
    descriptions : dict[str, str]
        Field descriptions, shown to Labellers alongside each Field.
    labellers : list[str]
        Unique Labeller names, using only letters, digits, ``.``, ``_`` and
        ``-``.
    location : str or pathlib.Path
        A local directory or ``s3://`` prefix to write the project to. It
        must not already contain a project: Assignments are fixed once
        created.
    text_column : str
        The column holding the text to label. It must have no missing
        values.
    id_column : str, optional
        A column of unique Record IDs, as text or integers. If not given, a
        ``record_id`` column of random UUIDs is generated and added to the
        returned DataFrame.
    context_columns : list[str], optional
        Extra columns shown to Labellers alongside the text. Don't include
        model predictions, which would bias the labels.
    guidelines : str, optional
        Markdown Guidelines shown to Labellers.
    overlap : float, default 0.0
        The fraction of Records, between 0 and 1, that every Labeller
        labels so agreement can be measured. Rounded half-up to a whole
        number of Records. Needs more than one Labeller if above 0.
    seed : int, optional
        Seed for allocation, ordering and generated IDs; the same inputs and
        seed always give the same Assignments.

    Returns
    -------
    pandas.DataFrame
        `df`, with the generated ``record_id`` column added if `id_column`
        was not given. Use it to join human labels back to your data.

    Raises
    ------
    TypeError
        If a Field type or constraint is not supported, or IDs are not text
        or integers.
    ValueError
        If IDs are not unique, any text is missing, Labeller names are
        invalid, `overlap` is out of range, or a Field name clashes with an
        output column.
    FileExistsError
        If a project already exists at `location`.
    """
    _check_allocation(labellers, overlap)
    fields = parse_schema(schema, descriptions)
    project_path = _storage.join(location, PROJECT_FILE)
    if _storage.exists(project_path):
        raise FileExistsError(
            f"A labelling project already exists at {location}. Assignments "
            "are fixed once created; use a new location instead."
        )
    context_columns = list(context_columns or [])
    rng = np.random.default_rng(seed)
    if id_column is None:
        id_column = GENERATED_ID_COLUMN
        if id_column in df.columns:
            raise ValueError(
                f"The data already has a {id_column!r} column; pass "
                f"id_column={id_column!r} to use it, or rename it."
            )
        df = df.assign(
            **{id_column: [_generate_id(rng) for _ in range(len(df))]}
        )
    elif not df[id_column].is_unique:
        raise ValueError(f"ID column {id_column!r} must be unique.")
    elif not all(_is_id(v) for v in df[id_column]):
        raise TypeError(
            f"ID column {id_column!r} must hold text or integers, so labels "
            "can be joined back to your data."
        )
    n_missing = int(df[text_column].isna().sum())
    if n_missing:
        raise ValueError(
            f"Text column {text_column!r} is missing for {n_missing} "
            "Records; remove them or fill them in."
        )
    reserved = {id_column, text_column, *RESERVED_COLUMNS}
    for f in fields:
        if f.name in reserved:
            raise ValueError(
                f"Field name {f.name!r} clashes with an output column; "
                "rename the Field."
            )

    records = [
        {
            "id": _plain(row[id_column]),
            "text": str(row[text_column]),
            "context": {c: _plain(row[c]) for c in context_columns},
        }
        for _, row in df.iterrows()
    ]
    order = rng.permutation(len(records))
    n_overlap = _round_half_up(Decimal(str(overlap)) * len(records))
    overlap_part = order[:n_overlap]
    shares = np.array_split(order[n_overlap:], len(labellers))

    _storage.write_json(
        project_path,
        {
            "labellers": labellers,
            "fields": [f.to_json() for f in fields],
            "guidelines": guidelines,
            "id_column": id_column,
            "text_column": text_column,
            "context_columns": context_columns,
            "overlap_ids": [records[i]["id"] for i in overlap_part],
        },
    )
    for labeller, share in zip(labellers, shares, strict=True):
        indices = rng.permutation(np.concatenate([overlap_part, share]))
        _storage.write_json(
            _assignment_path(location, labeller),
            {"records": [records[i] for i in indices]},
        )
    return df


class Assignment:
    """The Records allocated to one Labeller, and their Responses so far.

    Every :meth:`submit` and :meth:`skip` is saved immediately, so a Labeller
    can stop at any point and resume later.
    """

    def __init__(self, location: str | Path, labeller: str):
        project = _storage.read_json(_storage.join(location, PROJECT_FILE))
        if labeller not in project["labellers"]:
            raise ValueError(
                f"No Assignment for {labeller!r} at {location}. Labellers "
                f"are: {', '.join(project['labellers'])}."
            )
        data = _storage.read_json(_assignment_path(location, labeller))
        self.labeller = labeller
        self.guidelines: str | None = project["guidelines"]
        self.fields = [FieldSpec.from_json(f) for f in project["fields"]]
        self.records = [
            Record(r["id"], r["text"], r["context"]) for r in data["records"]
        ]
        self._by_id = {r.id: r for r in self.records}
        self._responses_path = _responses_path(location, labeller)
        self._responses: dict[Any, Response] = {}
        if _storage.exists(self._responses_path):
            for r in _storage.read_json(self._responses_path)["responses"]:
                response = Response(**r)
                if not response.skipped:
                    validate_values(self.fields, response.values or {})
                self._responses[response.record_id] = response

    def response(self, record_id: Any) -> Response | None:
        """Return the latest Response for a Record, or ``None``."""
        self._record(record_id)
        return self._responses.get(record_id)

    def next_unlabelled(self) -> Record | None:
        """Return the first Record with no Response, or ``None`` if done."""
        return next(
            (r for r in self.records if r.id not in self._responses), None
        )

    def submit(self, record_id: Any, values: dict[str, Any]) -> None:
        """Save a label for a Record, replacing any earlier Response.

        Parameters
        ----------
        record_id : Any
            The ID of the Record being labelled.
        values : dict
            A value for every Field, keyed by Field name. Optional Fields
            may be left out.

        Raises
        ------
        LabelValidationError
            If any value does not fit the Schema; nothing is saved.
        """
        checked = validate_values(self.fields, values)
        self._save(
            Response(
                record_id=record_id,
                values=checked,
                skipped=False,
                skip_reason=None,
                timestamp=_now(),
            )
        )

    def skip(self, record_id: Any, reason: str | None = None) -> None:
        """Save a Skip for a Record, replacing any earlier Response."""
        self._save(
            Response(
                record_id=record_id,
                values=None,
                skipped=True,
                skip_reason=reason or None,
                timestamp=_now(),
            )
        )

    def _record(self, record_id: Any) -> Record:
        try:
            return self._by_id[record_id]
        except KeyError:
            raise KeyError(
                f"Record {record_id!r} is not in {self.labeller}'s Assignment."
            ) from None

    def _save(self, response: Response) -> None:
        self._record(response.record_id)
        self._responses[response.record_id] = response
        _storage.write_json(
            self._responses_path,
            {"responses": [asdict(r) for r in self._responses.values()]},
        )


def open_assignment(location: str | Path, labeller: str) -> Assignment:
    """Open a Labeller's Assignment.

    Parameters
    ----------
    location : str or pathlib.Path
        The local directory or ``s3://`` prefix passed to
        :func:`create_assignments`.
    labeller : str
        The Labeller whose Assignment to open.

    Returns
    -------
    Assignment
        The Assignment, with any Responses saved so far.
    """
    return Assignment(location, labeller)


def _assignment_path(location: str | Path, labeller: str) -> str:
    return _storage.join(location, "assignments", f"{labeller}.json")


def _check_allocation(labellers: list[str], overlap: float) -> None:
    if not labellers:
        raise ValueError("At least one Labeller is required.")
    # Names become file names, which some filesystems treat case-blindly.
    if len({name.casefold() for name in labellers}) != len(labellers):
        raise ValueError("Labeller names must be unique, ignoring case.")
    for name in labellers:
        if not _LABELLER_NAME.fullmatch(name):
            raise ValueError(
                f"Labeller name {name!r} may only contain letters, digits, "
                "'.', '_' and '-'."
            )
    if not 0 <= overlap <= 1:
        raise ValueError("overlap must be between 0 and 1.")
    if overlap > 0 and len(labellers) < 2:
        raise ValueError("overlap needs more than one Labeller.")


def _responses_path(location: str | Path, labeller: str) -> str:
    return _storage.join(location, "responses", f"{labeller}.json")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _plain(value: Any) -> Any:
    """Convert a DataFrame cell to a JSON-compatible Python value."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _is_id(value: Any) -> bool:
    if isinstance(value, np.generic):
        value = value.item()
    return isinstance(value, (str, int)) and not isinstance(value, bool)


def _round_half_up(value: Decimal) -> int:
    return int(value.quantize(Decimal(1), rounding=ROUND_HALF_UP))


def _generate_id(rng: np.random.Generator) -> str:
    return str(uuid.UUID(bytes=rng.bytes(16), version=4))
