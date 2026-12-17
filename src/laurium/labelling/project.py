"""Create and manage human labelling projects."""

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from laurium.labelling import agreement, storage
from laurium.labelling.assignment import assign_items
from laurium.labelling.schema import FieldSpec, parse_schema, validate_record

MANIFEST_FILE = "project.json"
ITEMS_FILE = "items.csv"
ASSIGNMENT_FILE = "assignment.csv"
LABELLERS_DIR = "labellers"
LABELS_FILE = "labels.csv"
# Created first and never removed: whoever creates it owns the project root
CLAIM_FILE = ".laurium-claim"
MANIFEST_VERSION = 1

ID_COLUMN = "item_id"
TEXT_COLUMN = "text"
META_COLUMNS = ("labeller", "skipped", "comment", "labelled_at")
EXPORT_COLUMNS = ("n_assigned", "n_labels", "agreed")
RESERVED_COLUMNS = (ID_COLUMN, TEXT_COLUMN, *META_COLUMNS, *EXPORT_COLUMNS)

_LABELLER_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def _check_labeller_name(name: str) -> None:
    if not isinstance(name, str) or not _LABELLER_PATTERN.match(name):
        raise ValueError(
            f"Invalid labeller name {name!r}: use letters, numbers, '_', '.' "
            "or '-', starting with a letter or number"
        )


def _check_labeller_names(names: list[str]) -> None:
    for name in names:
        _check_labeller_name(name)
    # Names differing only by case would share a folder on some filesystems
    if len({name.lower() for name in names}) != len(names):
        raise ValueError(
            "Labeller names must be unique, ignoring upper/lower case"
        )


@dataclass
class LabellingProject:
    """A set of items to be labelled by humans against a Laurium schema.

    A project is stored under a root directory (local or ``s3://``)::

        root/project.json                  # settings and fields (no data)
        root/items.csv                     # all items       (admin only)
        root/assignment.csv                # who labels what (admin only)
        root/labellers/<name>/items.csv    # that labeller's items only
        root/labellers/<name>/labels.csv   # that labeller's labels

    Each labeller only needs read access to ``project.json`` and read/write
    access to their own ``labellers/<name>/`` folder, so access to data can be
    restricted per labeller with filesystem or S3/IAM permissions.

    Use `LabellingProject.create` to start a project and
    `LabellingProject.load` to open an existing one.

    Parameters
    ----------
    root : str
        Local directory or ``s3://bucket/prefix`` holding the project.
    fields : list[FieldSpec]
        Fields to be labelled.
    labellers : list[str]
        Names of the labellers.
    display_columns : list[str], optional
        Extra item columns shown to labellers alongside the text.
    instructions : str, optional
        Guidance shown to labellers.
    overlap_fraction : float, optional
        Fraction of items assigned to every labeller.
    seed : int, optional
        Random seed used for the assignment.
    created_at : str, optional
        ISO timestamp of project creation.
    """

    root: str
    fields: list[FieldSpec]
    labellers: list[str]
    display_columns: list[str] = field(default_factory=list)
    instructions: str = ""
    overlap_fraction: float = 0.0
    seed: int | None = None
    created_at: str = ""

    @classmethod
    def create(
        cls,
        root: str | Path,
        data: pd.DataFrame,
        text_column: str,
        schema: dict[str, Any],
        labellers: Sequence[str],
        descriptions: dict[str, str] | None = None,
        overlap_fraction: float = 0.0,
        seed: int | None = None,
        id_column: str | None = None,
        display_columns: Sequence[str] | None = None,
        instructions: str = "",
    ) -> "LabellingProject":
        """Create a new labelling project and write it to storage.

        Parameters
        ----------
        root : str or pathlib.Path
            Local directory or ``s3://bucket/prefix`` to store the project in.
            Must not already contain a project.
        data : pd.DataFrame
            The items to label.
        text_column : str
            Column of ``data`` containing the text shown to labellers.
        schema : dict[str, Any]
            Laurium schema mapping field names to types, e.g.
            ``{"sentiment": Literal["positive", "negative"]}``. Supported
            types are ``Literal``, ``bool``, ``list[Literal]``, ``str``,
            ``int`` and ``float``, optionally wrapped in ``Optional``.
        labellers : Sequence[str]
            Unique labeller names (letters, numbers, ``_``, ``.``, ``-``).
        descriptions : dict[str, str], optional
            Field descriptions shown to labellers.
        overlap_fraction : float, optional
            Fraction of items labelled by every labeller, so inter-rater
            reliability can be measured; by default 0.0.
        seed : int, optional
            Random seed for a reproducible assignment.
        id_column : str, optional
            Column of unique item identifiers. If None, the index is used.
        display_columns : Sequence[str], optional
            Extra columns shown to labellers. Only these and the text are
            copied into labellers' folders.
        instructions : str, optional
            Guidance shown to labellers.

        Returns
        -------
        LabellingProject
            The created project.

        Raises
        ------
        FileExistsError
            If a project already exists at ``root``.
        ValueError
            If any argument is invalid.
        """
        root = str(root)
        display_columns = list(display_columns or [])
        labellers = list(labellers)
        _check_labeller_names(labellers)
        fields = parse_schema(schema, descriptions)

        clashes = {f.name for f in fields} & set(RESERVED_COLUMNS)
        if clashes:
            raise ValueError(
                f"Field names {sorted(clashes)} are reserved; please rename"
            )
        missing = {text_column, *display_columns} - set(data.columns)
        if id_column is not None and id_column not in data.columns:
            missing.add(id_column)
        if missing:
            raise ValueError(f"Columns not found in data: {sorted(missing)}")
        reserved_display = set(display_columns) & set(RESERVED_COLUMNS)
        if reserved_display:
            raise ValueError(
                f"Display columns {sorted(reserved_display)} are reserved"
            )
        shared = set(display_columns) & {f.name for f in fields}
        if shared:
            raise ValueError(
                f"Display columns {sorted(shared)} have the same names as "
                "schema fields; please rename them"
            )
        if len(data) == 0:
            raise ValueError("data must contain at least one row")

        ids = data[id_column] if id_column is not None else data.index
        items = pd.DataFrame(
            {
                ID_COLUMN: [str(i) for i in ids],
                TEXT_COLUMN: data[text_column].fillna("").astype(str).values,
            }
        )
        for col in display_columns:
            items[col] = data[col].fillna("").astype(str).values
        if items[ID_COLUMN].duplicated().any():
            raise ValueError("Item IDs must be unique")

        assignment = assign_items(
            items[ID_COLUMN], labellers, overlap_fraction, seed
        )

        project = cls(
            root=root,
            fields=fields,
            labellers=labellers,
            display_columns=display_columns,
            instructions=instructions,
            overlap_fraction=overlap_fraction,
            seed=seed,
            created_at=_now(),
        )
        if storage.exists(project._path(MANIFEST_FILE)):
            raise FileExistsError(f"A project already exists at {root}")
        # Claim the root before writing anything, so two people creating a
        # project in the same place can't mix up each other's files
        try:
            storage.create_bytes(project._path(CLAIM_FILE), b"")
        except FileExistsError:
            raise FileExistsError(
                f"A project is being created (or creation failed) at {root}."
                " Use a different root, or delete the folder if it holds"
                " no project."
            ) from None

        storage.write_csv(project._path(ITEMS_FILE), items)
        storage.write_csv(project._path(ASSIGNMENT_FILE), assignment)
        empty_labels = project._encode_labels(
            pd.DataFrame(columns=project.label_columns)
        )
        for name in labellers:
            ids = assignment.loc[assignment["labeller"] == name, ID_COLUMN]
            subset = items.set_index(ID_COLUMN).loc[ids].reset_index()
            storage.write_csv(project._labeller_path(name, ITEMS_FILE), subset)
            # Created up front so labellers only ever need to read and
            # overwrite files in their own folder
            storage.write_csv(
                project._labeller_path(name, LABELS_FILE), empty_labels
            )
        # Written last so a partially created project can't be loaded
        storage.write_json(project._path(MANIFEST_FILE), project._manifest())
        return project

    @classmethod
    def load(cls, root: str | Path) -> "LabellingProject":
        """Open an existing project.

        Parameters
        ----------
        root : str or pathlib.Path
            Local directory or ``s3://bucket/prefix`` containing the project.

        Returns
        -------
        LabellingProject
            The loaded project.
        """
        root = str(root)
        manifest = storage.read_json(storage.join_path(root, MANIFEST_FILE))
        if manifest.get("version") != MANIFEST_VERSION:
            raise ValueError(
                f"Unsupported project version {manifest.get('version')!r}"
            )
        return cls(
            root=root,
            fields=[FieldSpec.from_dict(f) for f in manifest["fields"]],
            labellers=list(manifest["labellers"]),
            display_columns=list(manifest.get("display_columns", [])),
            instructions=manifest.get("instructions", ""),
            overlap_fraction=manifest.get("overlap_fraction", 0.0),
            seed=manifest.get("seed"),
            created_at=manifest.get("created_at", ""),
        )

    def _manifest(self) -> dict[str, Any]:
        return {
            "version": MANIFEST_VERSION,
            "fields": [f.to_dict() for f in self.fields],
            "labellers": self.labellers,
            "display_columns": self.display_columns,
            "instructions": self.instructions,
            "overlap_fraction": self.overlap_fraction,
            "seed": self.seed,
            "created_at": self.created_at,
        }

    def _path(self, *parts: str) -> str:
        return storage.join_path(self.root, *parts)

    def _labeller_path(self, labeller: str, filename: str) -> str:
        self._check_labeller(labeller)
        return self._path(LABELLERS_DIR, labeller, filename)

    def _check_labeller(self, labeller: str) -> None:
        _check_labeller_name(labeller)
        if labeller not in self.labellers:
            raise ValueError(f"{labeller!r} is not a labeller on this project")

    @property
    def label_columns(self) -> list[str]:
        """Columns of the labels returned by `labels_for`."""
        return [ID_COLUMN, *(f.name for f in self.fields), *META_COLUMNS]

    def items_for(self, labeller: str) -> pd.DataFrame:
        """Return the items assigned to a labeller, in labelling order.

        Parameters
        ----------
        labeller : str
            Labeller name.

        Returns
        -------
        pd.DataFrame
            Columns ``item_id``, ``text`` and any display columns (as text).
        """
        return storage.read_csv(self._labeller_path(labeller, ITEMS_FILE))

    def labels_for(self, labeller: str) -> pd.DataFrame:
        """Return the labels saved so far by a labeller.

        Parameters
        ----------
        labeller : str
            Labeller name.

        Returns
        -------
        pd.DataFrame
            One row per labelled item with columns ``item_id``, one column
            per field (decoded to Python values; None if empty), ``labeller``,
            ``skipped``, ``comment`` and ``labelled_at``.
        """
        try:
            raw = storage.read_csv(self._labeller_path(labeller, LABELS_FILE))
        except FileNotFoundError:
            return pd.DataFrame(columns=self.label_columns)
        return self._decode_labels(raw, labeller)

    def _decode_labels(self, raw: pd.DataFrame, labeller: str) -> pd.DataFrame:
        labels = pd.DataFrame({ID_COLUMN: raw[ID_COLUMN]})
        for f in self.fields:
            column = raw[f.name] if f.name in raw else [""] * len(raw)
            labels[f.name] = pd.Series(
                [f.decode(v) for v in column], index=raw.index, dtype=object
            )
        labels["labeller"] = labeller
        labels["skipped"] = raw["skipped"].str.lower().eq("true")
        labels["comment"] = raw["comment"]
        labels["labelled_at"] = raw["labelled_at"]
        return labels[self.label_columns]

    def _encode_labels(self, labels: pd.DataFrame) -> pd.DataFrame:
        encoded = pd.DataFrame({ID_COLUMN: labels[ID_COLUMN]})
        for f in self.fields:
            encoded[f.name] = [f.encode(v) for v in labels[f.name]]
        encoded["skipped"] = labels["skipped"].astype(bool)
        encoded["comment"] = labels["comment"]
        encoded["labelled_at"] = labels["labelled_at"]
        return encoded

    def save_label(
        self,
        labeller: str,
        item_id: Any,
        values: dict[str, Any] | None = None,
        skipped: bool = False,
        comment: str = "",
    ) -> dict[str, Any]:
        """Validate and save (or replace) a labeller's label for an item.

        Parameters
        ----------
        labeller : str
            Labeller name.
        item_id : Any
            ID of an item assigned to the labeller.
        values : dict[str, Any], optional
            Mapping of field names to values. Ignored if ``skipped``.
        skipped : bool, optional
            Mark the item as skipped (e.g. unclear or unsuitable).
        comment : str, optional
            Free-text note from the labeller.

        Returns
        -------
        dict[str, Any]
            The saved label.

        Raises
        ------
        ValueError
            If the item is not assigned to the labeller or values are invalid.
        """
        item_id = str(item_id)
        if item_id not in set(self.items_for(labeller)[ID_COLUMN]):
            raise ValueError(f"Item {item_id!r} is not assigned to {labeller}")
        if skipped:
            cleaned = {f.name: None for f in self.fields}
        else:
            cleaned = validate_record(self.fields, values or {})
        label = {
            ID_COLUMN: item_id,
            **cleaned,
            "labeller": labeller,
            "skipped": skipped,
            "comment": comment or "",
            "labelled_at": _now(),
        }

        new_row = pd.DataFrame([label], columns=self.label_columns)

        def add_label(current: bytes | None) -> bytes:
            if current is None:
                labels = new_row
            else:
                labels = self._decode_labels(
                    storage.csv_from_bytes(current), labeller
                )
                labels = labels[labels[ID_COLUMN] != item_id]
                labels = (
                    pd.concat([labels, new_row], ignore_index=True)
                    if len(labels)
                    else new_row
                )
            return storage.csv_to_bytes(self._encode_labels(labels))

        storage.update_bytes(
            self._labeller_path(labeller, LABELS_FILE), add_label
        )
        return label

    def collect_labels(
        self, labellers: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Combine labels from several labellers.

        Parameters
        ----------
        labellers : Sequence[str], optional
            Labellers to include; by default all of them.

        Returns
        -------
        pd.DataFrame
            Saved labels in the format returned by `labels_for`. Labels for
            items not assigned to that labeller are ignored, as are all but
            the latest label if an item was labelled twice.
        """
        names = labellers or self.labellers
        frames = [self.labels_for(name) for name in names]
        frames = [df for df in frames if len(df)]
        if not frames:
            return pd.DataFrame(columns=self.label_columns)
        labels = pd.concat(frames, ignore_index=True)
        assignment = storage.read_csv(self._path(ASSIGNMENT_FILE))
        assigned = labels.merge(
            assignment[[ID_COLUMN, "labeller"]], on=[ID_COLUMN, "labeller"]
        )
        return assigned.drop_duplicates(
            [ID_COLUMN, "labeller"], keep="last"
        ).reset_index(drop=True)

    def progress(self) -> pd.DataFrame:
        """Summarise each labeller's progress.

        Returns
        -------
        pd.DataFrame
            Columns ``labeller``, ``assigned``, ``labelled``, ``skipped`` and
            ``remaining``.
        """
        assignment = storage.read_csv(self._path(ASSIGNMENT_FILE))
        labels = self.collect_labels()
        rows = []
        for name in self.labellers:
            assigned = set(
                assignment.loc[assignment["labeller"] == name, ID_COLUMN]
            )
            mine = labels[
                (labels["labeller"] == name) & labels[ID_COLUMN].isin(assigned)
            ]
            n_skipped = int(mine["skipped"].sum())
            rows.append(
                {
                    "labeller": name,
                    "assigned": len(assigned),
                    "labelled": len(mine) - n_skipped,
                    "skipped": n_skipped,
                    "remaining": len(assigned) - len(mine),
                }
            )
        return pd.DataFrame(rows)

    def agreement_report(self) -> pd.DataFrame:
        """Measure inter-rater agreement on items labelled more than once.

        Returns
        -------
        pd.DataFrame
            Output of `laurium.labelling.agreement.agreement_report`.
        """
        return agreement.agreement_report(self.collect_labels(), self.fields)

    def export(
        self,
        column_map: dict[str, str] | None = None,
        long: bool = False,
    ) -> pd.DataFrame:
        """Export labelled items with their text.

        Parameters
        ----------
        column_map : dict[str, str], optional
            Renames for field columns, e.g. ``{"ai_label": "human_label"}``.
        long : bool, optional
            If True, return every individual label (one row per item and
            labeller). Otherwise (default), return one row per labelled item
            with the consensus of its labels.

        Returns
        -------
        pd.DataFrame
            Columns ``item_id``, ``text``, display columns and field columns.
            Wide output also has ``n_assigned`` (labellers the item was given
            to), ``n_labels`` (non-skipped labels so far) and ``agreed``
            (whether every field was unanimous). Fields without a majority
            are None; for multi-choice fields, options chosen by at most half
            of the labellers are left out. Filter on ``n_labels ==
            n_assigned`` to keep only fully labelled items.
        """
        items = storage.read_csv(self._path(ITEMS_FILE))
        labels = self.collect_labels()
        if long:
            result = items.merge(labels, on=ID_COLUMN, how="inner")
        else:
            assignment = storage.read_csv(self._path(ASSIGNMENT_FILE))
            n_assigned = (
                assignment.groupby(ID_COLUMN).size().rename("n_assigned")
            )
            result = items.merge(
                n_assigned, left_on=ID_COLUMN, right_index=True
            ).merge(
                agreement.consensus(labels, self.fields),
                on=ID_COLUMN,
                how="inner",
            )
        return result.rename(columns=column_map or {})


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
