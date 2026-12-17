"""Labeller-side session: navigate, save and flag assigned records.

A session reads and writes only inside ``labellers/<labeller_id>/`` of the
project, which is the only path a labeller is granted on the Analytical
Platform. The marimo app is a thin interface over this class.
"""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from laurium.labelling import LabellingError
from laurium.labelling.identity import validate_labeller_id
from laurium.labelling.schema import (
    FieldSpec,
    fields_from_json,
    schema_hash,
    validate_values,
)
from laurium.labelling.storage import (
    ProjectStore,
    StorageNotFoundError,
    decode_record_id,
    encode_record_id,
    open_store,
)

FORMAT_VERSION = 1


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string ending in ``Z``.

    Returns
    -------
    str
        Timestamp such as ``2026-12-17T15:05:00.123456Z``.
    """
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def labeller_prefix(labeller_id: str) -> str:
    """Return the storage prefix owned by a labeller.

    Parameters
    ----------
    labeller_id : str
        Labeller id.

    Returns
    -------
    str
        ``labellers/<labeller_id>``.
    """
    return f"labellers/{labeller_id}"


def label_key(labeller_id: str, record_id: str) -> str:
    """Return the storage key of one label.

    Parameters
    ----------
    labeller_id : str
        Labeller id.
    record_id : str
        Record id.

    Returns
    -------
    str
        ``labellers/<labeller_id>/labels/<encoded_record_id>.json``.
    """
    encoded = encode_record_id(record_id)
    return f"{labeller_prefix(labeller_id)}/labels/{encoded}.json"


def load_labels(store: ProjectStore, labeller_id: str) -> dict[str, dict]:
    """Load every saved label for one labeller.

    Parameters
    ----------
    store : ProjectStore
        Project store.
    labeller_id : str
        Labeller id.

    Returns
    -------
    dict[str, dict]
        Record id mapped to the label object.
    """
    keys = [
        k
        for k in store.list(f"{labeller_prefix(labeller_id)}/labels")
        if k.endswith(".json")
    ]
    labels = {}
    for key, data in store.read_many(keys).items():
        record_id = decode_record_id(key.rsplit("/", 1)[-1][: -len(".json")])
        labels[record_id] = json.loads(data)
    return labels


@dataclass(frozen=True)
class CurrentRecord:
    """The record a labeller is looking at.

    Parameters
    ----------
    position : int
        Zero-based position in the labeller's list.
    record_id : str
        Record id.
    text : str
        Record text (empty string when missing).
    label : dict or None
        Saved label, or ``None`` if unlabelled.
    """

    position: int
    record_id: str
    text: str
    label: dict[str, Any] | None


class LabellingSession:
    """One labeller's view of a labelling project.

    Use :meth:`open` (or :meth:`from_store`) rather than the constructor.
    On opening, the session is positioned at the first unlabelled record.

    Parameters
    ----------
    store : ProjectStore
        Project store.
    labeller_id : str
        Labeller id.
    """

    def __init__(self, store: ProjectStore, labeller_id: str) -> None:
        self._store = store
        self.labeller_id = validate_labeller_id(labeller_id)
        prefix = labeller_prefix(labeller_id)
        try:
            task = store.read_json(f"{prefix}/task.json")
            records = store.read_parquet(f"{prefix}/records.parquet")
        except StorageNotFoundError:
            raise LabellingError(
                f"'{labeller_id}' is not a labeller in the project at "
                f"{store.location}. Check the location and your username, "
                "or ask your coordinator."
            ) from None
        if task.get("format_version") != FORMAT_VERSION:
            raise LabellingError(
                "This project uses an unsupported storage format; update "
                "laurium."
            )
        self.project_id: str = task["project_id"]
        self.fields: list[FieldSpec] = fields_from_json(task["schema"])
        self.schema_hash: str = task["schema_hash"]
        if schema_hash(self.fields) != self.schema_hash:
            raise LabellingError(
                "The project schema is inconsistent; ask your coordinator."
            )
        records = records.sort_values("position")
        self.record_ids: list[str] = records["record_id"].astype(str).tolist()
        self._texts = [
            "" if t is None or t != t else str(t)  # t != t catches NaN
            for t in records["text"].tolist()
        ]
        self._labels = load_labels(store, labeller_id)
        self.index = 0
        first = self._next_unlabelled_from(0)
        if first is not None:
            self.index = first

    @classmethod
    def open(cls, location: str, labeller_id: str) -> "LabellingSession":
        """Open a labeller's session on a project.

        Parameters
        ----------
        location : str
            Project root (``s3://bucket/prefix`` or a local path).
        labeller_id : str
            Labeller id.

        Returns
        -------
        LabellingSession
            Session positioned at the first unlabelled record.

        Raises
        ------
        LabellingError
            If the project or labeller cannot be found or accessed.
        """
        validate_labeller_id(labeller_id)
        return cls(open_store(location), labeller_id)

    @classmethod
    def from_store(
        cls, store: ProjectStore, labeller_id: str
    ) -> "LabellingSession":
        """Open a session on an existing store.

        Parameters
        ----------
        store : ProjectStore
            Project store.
        labeller_id : str
            Labeller id.

        Returns
        -------
        LabellingSession
            Session positioned at the first unlabelled record.
        """
        return cls(store, labeller_id)

    @property
    def total(self) -> int:
        """Number of records assigned to this labeller."""
        return len(self.record_ids)

    @property
    def completed(self) -> int:
        """Number of assigned records labelled or flagged."""
        return sum(rid in self._labels for rid in self.record_ids)

    @property
    def is_complete(self) -> bool:
        """Whether every assigned record is labelled or flagged."""
        return self.completed == self.total

    @property
    def current(self) -> CurrentRecord:
        """The record at the current position."""
        record_id = self.record_ids[self.index]
        return CurrentRecord(
            position=self.index,
            record_id=record_id,
            text=self._texts[self.index],
            label=self._labels.get(record_id),
        )

    def go_to(self, index: int) -> CurrentRecord:
        """Move to a zero-based position.

        Parameters
        ----------
        index : int
            Position between 0 and ``total - 1``.

        Returns
        -------
        CurrentRecord
            The new current record.
        """
        if not 0 <= index < self.total:
            raise LabellingError(
                f"Record number must be between 1 and {self.total}."
            )
        self.index = int(index)
        return self.current

    def go_next(self) -> CurrentRecord:
        """Move to the next record, staying on the last one.

        Returns
        -------
        CurrentRecord
            The new current record.
        """
        self.index = min(self.index + 1, self.total - 1)
        return self.current

    def go_previous(self) -> CurrentRecord:
        """Move to the previous record, staying on the first one.

        Returns
        -------
        CurrentRecord
            The new current record.
        """
        self.index = max(self.index - 1, 0)
        return self.current

    def go_next_unlabelled(self) -> CurrentRecord:
        """Move to the next unlabelled record, wrapping round to the start.

        Stays put if every record is labelled or flagged.

        Returns
        -------
        CurrentRecord
            The new current record.
        """
        found = self._next_unlabelled_from(self.index + 1)
        if found is not None:
            self.index = found
        return self.current

    def _next_unlabelled_from(self, start: int) -> int | None:
        for offset in range(self.total):
            i = (start + offset) % self.total
            if self.record_ids[i] not in self._labels:
                return i
        return None

    def _write(
        self, status: str, values: dict[str, Any], comment: str | None
    ) -> dict[str, Any]:
        record_id = self.record_ids[self.index]
        label = {
            "record_id": record_id,
            "labeller_id": self.labeller_id,
            "status": status,
            "values": values,
            "comment": comment or None,
            "saved_at": utc_now(),
            "schema_hash": self.schema_hash,
        }
        self._store.write_json(label_key(self.labeller_id, record_id), label)
        self._labels[record_id] = label
        return label

    def save(
        self, values: dict[str, Any], comment: str | None = None
    ) -> dict[str, Any]:
        """Validate and save a label for the current record.

        Parameters
        ----------
        values : dict
            One value per field.
        comment : str, optional
            Optional note.

        Returns
        -------
        dict
            The saved label.

        Raises
        ------
        LabellingError
            Naming every missing or invalid field; nothing is saved.
        """
        return self._write(
            "labelled", validate_values(self.fields, values), comment
        )

    def flag(self, comment: str | None = None) -> dict[str, Any]:
        """Flag the current record as unsure or unlabellable.

        Parameters
        ----------
        comment : str, optional
            Why the record was flagged.

        Returns
        -------
        dict
            The saved label.
        """
        return self._write("flagged", {}, comment)
