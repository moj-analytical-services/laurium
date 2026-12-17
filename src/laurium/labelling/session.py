"""A single labeller's view of a labelling project.

A session only ever reads and writes the labeller's own storage area.
"""

import datetime as dt
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from laurium.labelling._jsonio import (
    read_json,
    read_jsonl,
    read_many_json,
    write_json,
)
from laurium.labelling.errors import (
    AccessDeniedError,
    LabellingError,
    LabelSaveError,
    NotALabellerError,
    StorageAccessDeniedError,
    StorageError,
    StorageNotFoundError,
)
from laurium.labelling.fields import FieldSpec, validate_label
from laurium.labelling.storage import (
    Storage,
    label_key,
    labeller_items_key,
    labels_prefix,
    manifest_key,
    storage_from_uri,
    validate_labeller_id,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Item:
    """An item assigned to a labeller.

    Parameters
    ----------
    id : str
        The item ID.
    text : str
        The text to label.
    context : dict[str, Any]
        Read-only context values.
    """

    id: str
    text: str
    context: dict[str, Any] = field(default_factory=dict)


class LabellerSession:
    """Read and label one labeller's assigned items.

    Use :meth:`open` to create a session.

    Parameters
    ----------
    storage : Storage
        Storage rooted at the project location.
    labeller_id : str
        The labeller ID.
    manifest : dict
        The labeller's manifest.
    items : list[Item]
        Assigned items, in presentation order.
    labels : dict[str, dict]
        Saved labels keyed by item ID.
    """

    def __init__(
        self,
        storage: Storage,
        labeller_id: str,
        manifest: dict[str, Any],
        items: list[Item],
        labels: dict[str, dict[str, Any]],
    ):
        self.storage = storage
        self.labeller_id = labeller_id
        self.fields = [FieldSpec.from_dict(f) for f in manifest["fields"]]
        self.context_columns = list(manifest.get("context_columns", []))
        self.items = items
        self._positions = {item.id: i for i, item in enumerate(items)}
        self._labels = labels

    @classmethod
    def open(
        cls, storage_uri: "str | Path | Storage", labeller_id: str
    ) -> "LabellerSession":
        """Open a labeller's session.

        Parameters
        ----------
        storage_uri : str, pathlib.Path or Storage
            The project location.
        labeller_id : str
            The labeller ID (case-insensitive).

        Returns
        -------
        LabellerSession
            The session.

        Raises
        ------
        NotALabellerError
            If the labeller has no area in the project.
        AccessDeniedError
            If storage permissions do not allow access to the area.
        """
        validate_labeller_id(labeller_id)
        storage = storage_from_uri(storage_uri)
        try:
            manifest = read_json(storage, manifest_key(labeller_id))
            rows = read_jsonl(storage, labeller_items_key(labeller_id))
            label_keys = storage.list(labels_prefix(labeller_id))
            saved = read_many_json(storage, label_keys)
        except StorageNotFoundError:
            raise NotALabellerError(
                "This labeller is not part of the labelling project."
            ) from None
        except StorageAccessDeniedError:
            raise AccessDeniedError(
                "Access denied: you do not have permission to open this "
                "labeller's items."
            ) from None

        items = [Item(r["id"], r["text"], r.get("context", {})) for r in rows]
        assigned = {item.id for item in items}
        labels = {
            label["item_id"]: label
            for label in saved
            if label.get("item_id") in assigned
        }
        return cls(storage, manifest["labeller"], manifest, items, labels)

    def __len__(self) -> int:
        """Return the number of assigned items."""
        return len(self.items)

    def index_of(self, item_id: str) -> int:
        """Return an item's position in the presentation order.

        Parameters
        ----------
        item_id : str
            The item ID.

        Returns
        -------
        int
            Zero-based position.
        """
        try:
            return self._positions[item_id]
        except KeyError:
            raise LabellingError(
                f"Item {item_id} is not assigned to this labeller."
            ) from None

    def is_labelled(self, item_id: str) -> bool:
        """Return whether the labeller has saved a label for the item.

        Parameters
        ----------
        item_id : str
            The item ID.

        Returns
        -------
        bool
            True if a label has been saved.
        """
        return item_id in self._labels

    def get_label(self, item_id: str) -> dict[str, Any] | None:
        """Return the labeller's saved values for an item.

        Parameters
        ----------
        item_id : str
            The item ID.

        Returns
        -------
        dict[str, Any] or None
            Field values, or None if the item has not been labelled.
        """
        label = self._labels.get(item_id)
        return dict(label["values"]) if label else None

    def save_label(
        self, item_id: str, values: dict[str, Any]
    ) -> dict[str, Any]:
        """Validate and save a label, replacing any earlier label.

        Parameters
        ----------
        item_id : str
            The item ID.
        values : dict[str, Any]
            Field name to value.

        Returns
        -------
        dict[str, Any]
            The validated values that were saved.

        Raises
        ------
        LabelValidationError
            If the values do not match the schema. Nothing is saved.
        LabelSaveError
            If storage could not be written.
        """
        self.index_of(item_id)
        cleaned = validate_label(self.fields, values)
        label = {
            "item_id": item_id,
            "labeller": self.labeller_id,
            "values": cleaned,
            "saved_at": dt.datetime.now(dt.UTC).isoformat(),
        }
        try:
            write_json(
                self.storage, label_key(self.labeller_id, item_id), label
            )
        except StorageError as exc:
            logger.warning("Saving label for item %s failed: %s", item_id, exc)
            raise LabelSaveError(
                f"Could not save the label for item {item_id}: {exc}"
            ) from None
        self._labels[item_id] = label
        return dict(cleaned)

    def progress(self) -> tuple[int, int]:
        """Return the number of labelled and assigned items.

        Returns
        -------
        tuple[int, int]
            ``(n_labelled, n_assigned)``.
        """
        return len(self._labels), len(self.items)

    @property
    def is_complete(self) -> bool:
        """Whether every assigned item has a saved label."""
        return len(self._labels) == len(self.items)

    def first_unlabelled(self) -> int | None:
        """Return the position of the first unlabelled item.

        Returns
        -------
        int or None
            Zero-based position, or None if every item is labelled.
        """
        return next(
            (
                i
                for i, item in enumerate(self.items)
                if item.id not in self._labels
            ),
            None,
        )

    def next_unlabelled(self, index: int) -> int | None:
        """Return the next unlabelled item after ``index``, wrapping round.

        Parameters
        ----------
        index : int
            The current position.

        Returns
        -------
        int or None
            Zero-based position, or None if every item is labelled.
        """
        n = len(self.items)
        for step in range(1, n + 1):
            candidate = (index + step) % n
            if self.items[candidate].id not in self._labels:
                return candidate
        return None
