"""Set up labelling jobs, and save and read labels at a labelling location.

A location holds ``job.json`` (the field definitions, the allocation and the
row IDs and text to label) and one JSON record per saved label under
``labels/<labeller>/``. Records are only ever added, never changed, so
labellers working at the same time can't overwrite each other.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal
from urllib.parse import quote, unquote

import pandas as pd

from laurium.labelling.allocation import Allocation, allocate_rows
from laurium.labelling.schema import LabelField, load_fields
from laurium.labelling.storage import Storage

logger = logging.getLogger(__name__)

JOB_KEY = "job.json"
LABELS_PREFIX = "labels/"
FORMAT_VERSION = 1
# labels/<labeller>/<name>.json, ignoring hidden files and folder markers.
_RECORD_KEY = re.compile(rf"{LABELS_PREFIX}[^/]+/[^/.][^/]*\.json")

Status = Literal["labelled", "skipped", "unsure"]
IdentitySource = Literal["platform", "typed"]
STATUSES: tuple[Status, ...] = ("labelled", "skipped", "unsure")
IDENTITY_SOURCES: tuple[IdentitySource, ...] = ("platform", "typed")

LatestLabels = Mapping[tuple[str, str], "LabelRecord"]


@dataclass(frozen=True)
class Job:
    """A labelling job read from a labelling location.

    Attributes
    ----------
    fields : tuple[LabelField, ...]
        The fields to label, in schema order.
    allocation : Allocation
        Which rows each labeller labels.
    texts : dict[str, str]
        Row IDs mapped to the text to label, in input order.
    created_at : datetime
        When the job was set up, in UTC.
    """

    fields: tuple[LabelField, ...]
    allocation: Allocation
    texts: dict[str, str]
    created_at: datetime


@dataclass(frozen=True)
class LabelRecord:
    """One saved label.

    Attributes
    ----------
    row_id : str
        The labelled row.
    labeller : str
        The labeller's name as spelt in the allocation.
    identity_source : IdentitySource
        ``platform`` if the name came from the platform username, or
        ``typed`` if the labeller typed it.
    status : Status
        ``labelled``, ``skipped`` or ``unsure``.
    values : dict[str, Any]
        Field values. A labelled row has every field, an unsure row may have
        some, and a skipped row has none.
    saved_at : datetime
        When the label was saved, in UTC.
    """

    row_id: str
    labeller: str
    identity_source: IdentitySource
    status: Status
    values: dict[str, Any]
    saved_at: datetime


def create_job(
    storage: Storage,
    data: pd.DataFrame,
    text_column: str,
    schema: dict[str, Any],
    descriptions: dict[str, str],
    labellers: Sequence[str],
    overlap_fraction: float,
    seed: int,
    id_column: str | None = None,
    now: datetime | None = None,
) -> Job:
    """Set up a labelling job at an empty labelling location.

    Parameters
    ----------
    storage : Storage
        The labelling location, from `open_storage`.
    data : pandas.DataFrame
        The rows to label. Only the row ID and text are stored.
    text_column : str
        The column holding the text to label.
    schema : dict[str, Any]
        Field names mapped to types, as used for extraction.
    descriptions : dict[str, str]
        Field names mapped to the guidance shown to labellers.
    labellers : Sequence[str]
        Labeller names. Use platform usernames so labellers are recognised
        automatically.
    overlap_fraction : float
        The share of rows every labeller labels, from 0 to 1.
    seed : int
        Seed for allocating rows.
    id_column : str, optional
        The column holding unique row IDs. Row positions are used if not
        given.
    now : datetime, optional
        The creation time; defaults to the current UTC time.

    Returns
    -------
    Job
        The job as written.

    Raises
    ------
    ValueError
        If the location already holds a job or labels, a column is missing,
        or the schema, rows or labellers aren't valid.
    """
    if storage.exists(JOB_KEY):
        raise ValueError("the labelling location already holds a job")
    if storage.list(LABELS_PREFIX):
        raise ValueError("the labelling location already holds labels")
    fields = tuple(load_fields(schema, descriptions))
    row_ids, texts = _row_ids_and_texts(data, text_column, id_column)
    allocation = allocate_rows(row_ids, labellers, overlap_fraction, seed)
    job = Job(
        fields=fields,
        allocation=allocation,
        texts=dict(zip(row_ids, texts, strict=True)),
        created_at=_utc(now),
    )
    try:
        storage.write_new(JOB_KEY, _to_json(_job_to_dict(job)))
    except FileExistsError as exc:
        raise ValueError("the labelling location already holds a job") from exc
    logger.info(
        f"labelling job created rows={len(job.texts)} "
        f"fields={len(fields)} labellers={len(allocation.labellers)}"
    )
    return job


def load_job(storage: Storage) -> Job:
    """Read the job from a labelling location.

    Raises
    ------
    ValueError
        If the job file is from an unknown format version.
    """
    data = json.loads(storage.read(JOB_KEY))
    if data.get("format_version") != FORMAT_VERSION:
        raise ValueError("the job file has an unknown format version")
    job = Job(
        fields=tuple(LabelField.from_dict(item) for item in data["fields"]),
        allocation=Allocation.from_dict(data["allocation"]),
        texts={row["row_id"]: row["text"] for row in data["rows"]},
        created_at=datetime.fromisoformat(data["created_at"]),
    )
    logger.info(f"labelling job loaded rows={len(job.texts)}")
    return job


def save_label(
    storage: Storage,
    job: Job,
    labeller: str,
    identity_source: IdentitySource,
    row_id: str,
    status: Status,
    values: Mapping[str, Any],
    now: datetime | None = None,
) -> LabelRecord:
    """Save a new label record for one row.

    Parameters
    ----------
    storage : Storage
        The labelling location.
    job : Job
        The job being labelled.
    labeller : str
        The labeller's name, matched to the allocation ignoring case.
    identity_source : IdentitySource
        How the name was obtained: ``platform`` or ``typed``.
    row_id : str
        The row being labelled; it must be one of the labeller's rows.
    status : Status
        ``labelled`` needs a value for every field, ``unsure`` keeps any
        values given (``None`` values are dropped) and ``skipped`` takes
        none.
    values : Mapping[str, Any]
        Field names mapped to values, converted to the fields' types.
    now : datetime, optional
        The save time; defaults to the current UTC time.

    Returns
    -------
    LabelRecord
        The saved record.

    Raises
    ------
    ValueError
        If the labeller, row, status or values aren't valid.
    """
    name = job.allocation.find_labeller(labeller)
    if name is None:
        raise ValueError("the labeller isn't part of this job")
    if row_id not in job.allocation.rows_for(name):
        raise ValueError(f"row_id={row_id} isn't one of the labeller's rows")
    if identity_source not in IDENTITY_SOURCES:
        raise ValueError(f"identity_source must be one of {IDENTITY_SOURCES}")
    record = LabelRecord(
        row_id=row_id,
        labeller=name,
        identity_source=identity_source,
        status=status,
        values=_check_values(job.fields, status, values),
        saved_at=_utc(now),
    )
    key = (
        f"{_labeller_prefix(name)}"
        f"{record.saved_at:%Y%m%dT%H%M%S%fZ}-{uuid.uuid4().hex}.json"
    )
    storage.write_new(key, _to_json(_record_to_dict(record)))
    logger.info(f"label saved row_id={row_id} labeller={name} status={status}")
    return record


def read_labels(
    storage: Storage, job: Job, labeller: str | None = None
) -> list[LabelRecord]:
    """Read every saved label record, oldest first.

    Parameters
    ----------
    storage : Storage
        The labelling location.
    job : Job
        The job being labelled.
    labeller : str, optional
        Read only this labeller's records.

    Returns
    -------
    list[LabelRecord]
        Every record, including ones replaced by later edits, with values
        converted to the fields' types. Keys that aren't shaped like a
        record, such as folder markers or hidden files, are skipped.

    Raises
    ------
    ValueError
        If the labeller isn't part of the job, or a record isn't valid.
    """
    prefix = LABELS_PREFIX
    if labeller is not None:
        name = job.allocation.find_labeller(labeller)
        if name is None:
            raise ValueError("the labeller isn't part of this job")
        prefix = _labeller_prefix(name)
    keys = storage.list(prefix)
    record_keys = [key for key in keys if _RECORD_KEY.fullmatch(key)]
    if len(record_keys) < len(keys):
        logger.warning(
            f"label keys skipped count={len(keys) - len(record_keys)}"
        )
    keyed = [
        (key, _parse_record(key, storage.read(key), job))
        for key in record_keys
    ]
    keyed.sort(key=lambda item: (item[1].saved_at, item[0]))
    logger.info(f"labels read records={len(keyed)}")
    return [record for _, record in keyed]


def latest_labels(
    records: Iterable[LabelRecord],
) -> dict[tuple[str, str], LabelRecord]:
    """Keep the latest record for each labeller and row.

    Returns
    -------
    dict[tuple[str, str], LabelRecord]
        ``(labeller, row_id)`` mapped to the latest record.
    """
    latest: dict[tuple[str, str], LabelRecord] = {}
    for record in sorted(records, key=lambda record: record.saved_at):
        latest[(record.labeller, record.row_id)] = record
    return latest


def rows_to_label(job: Job, labeller: str, latest: LatestLabels) -> list[str]:
    """Order a labeller's rows with unlabelled rows first.

    A row with any saved record, including a skip, counts as labelled.
    """
    rows = job.allocation.rows_for(labeller)
    return [row for row in rows if (labeller, row) not in latest] + [
        row for row in rows if (labeller, row) in latest
    ]


def next_unlabelled(
    rows: Sequence[str],
    labeller: str,
    latest: LatestLabels,
    after: str | None = None,
) -> str | None:
    """Return the next row with no saved record.

    Parameters
    ----------
    rows : Sequence[str]
        The labeller's rows in the order shown.
    labeller : str
        The labeller.
    latest : LatestLabels
        The latest records, from `latest_labels`.
    after : str, optional
        Start looking after this row, wrapping round to the start.

    Returns
    -------
    str or None
        The next unlabelled row, or None if every row has a record.
    """
    start = rows.index(after) + 1 if after in rows else 0
    for row in [*rows[start:], *rows[:start]]:
        if (labeller, row) not in latest:
            return row
    return None


def _row_ids_and_texts(
    data: pd.DataFrame, text_column: str, id_column: str | None
) -> tuple[list[str], list[str]]:
    for column in (text_column, id_column):
        if column is not None and column not in data.columns:
            raise ValueError(f"column={column} isn't in the data")
    texts = data[text_column].tolist()
    not_text = sum(not isinstance(text, str) for text in texts)
    if not_text:
        raise ValueError(
            f"column={text_column} has {not_text} values that aren't text"
        )
    if id_column is None:
        return [str(position) for position in range(len(data))], texts
    ids = data[id_column].tolist()
    if any(pd.isna(row_id) for row_id in ids):
        raise ValueError(f"column={id_column} has missing row IDs")
    return [str(row_id) for row_id in ids], texts


def _check_values(
    fields: Sequence[LabelField], status: str, values: Mapping[str, Any]
) -> dict[str, Any]:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    by_name = {field.name: field for field in fields}
    unknown = sorted(set(values) - set(by_name))
    if unknown:
        raise ValueError(f"values have unknown fields {unknown}")
    given = {
        name: value for name, value in values.items() if value is not None
    }
    if status == "skipped":
        if given:
            raise ValueError("a skipped row can't have values")
        return {}
    if status == "labelled":
        missing = [field.name for field in fields if field.name not in given]
        if missing:
            raise ValueError(f"fields need a value: {missing}")
    return {
        field.name: field.coerce(given[field.name])
        for field in fields
        if field.name in given
    }


def _parse_record(key: str, raw: bytes, job: Job) -> LabelRecord:
    try:
        data = json.loads(raw)
        folder = unquote(key.removeprefix(LABELS_PREFIX).split("/")[0])
        name = job.allocation.find_labeller(folder)
        if data["labeller"] != folder or name != folder:
            raise ValueError("labeller doesn't match the record's folder")
        if data["row_id"] not in job.allocation.rows_for(name):
            raise ValueError("row isn't one of the labeller's rows")
        if data["identity_source"] not in IDENTITY_SOURCES:
            raise ValueError("unknown identity source")
        return LabelRecord(
            row_id=data["row_id"],
            labeller=name,
            identity_source=data["identity_source"],
            status=data["status"],
            values=_check_values(job.fields, data["status"], data["values"]),
            saved_at=_utc(datetime.fromisoformat(data["saved_at"])),
        )
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"label record key={key} isn't valid") from exc


def _labeller_prefix(name: str) -> str:
    return f"{LABELS_PREFIX}{quote(name, safe='')}/"


def _utc(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC)
    if now.tzinfo is None:
        raise ValueError("times must include a time zone")
    return now.astimezone(UTC)


def _to_json(data: dict[str, Any]) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False).encode()


def _job_to_dict(job: Job) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "created_at": job.created_at.isoformat(),
        "fields": [field.to_dict() for field in job.fields],
        "allocation": job.allocation.to_dict(),
        "rows": [
            {"row_id": row_id, "text": text}
            for row_id, text in job.texts.items()
        ],
    }


def _record_to_dict(record: LabelRecord) -> dict[str, Any]:
    return {
        "format_version": FORMAT_VERSION,
        "row_id": record.row_id,
        "labeller": record.labeller,
        "identity_source": record.identity_source,
        "status": record.status,
        "values": record.values,
        "saved_at": record.saved_at.isoformat(),
    }
