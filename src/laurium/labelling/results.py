"""Merge Labellers' work and measure agreement between them."""

import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd

from laurium.labelling import _storage
from laurium.labelling._fields import FieldSpec
from laurium.labelling.assignments import (
    PROJECT_FILE,
    Assignment,
    open_assignment,
)

_RESPONSE_COLUMNS = ["skipped", "skip_reason", "timestamp"]
# Field kinds whose values are categories, so kappa makes sense.
_CATEGORICAL_KINDS = ("choice", "bool", "int")


@dataclass(frozen=True)
class Merged:
    """Every Labeller's Responses so far, combined.

    Attributes
    ----------
    labels : pandas.DataFrame
        One row per (Record, Labeller) Response, with columns for the ID,
        ``labeller``, each Field (named as in the Schema), ``skipped``,
        ``skip_reason`` and ``timestamp``. Skips have empty Field values.
        Records without a Response yet are not included.
    progress : pandas.DataFrame
        One row per Labeller, with counts of Records ``assigned``,
        ``labelled``, ``skipped`` and ``remaining``.
    """

    labels: pd.DataFrame
    progress: pd.DataFrame
    _assignments: dict[str, Assignment] = field(repr=False, compare=False)
    _project: dict[str, Any] = field(repr=False, compare=False)

    @property
    def _fields(self) -> list[FieldSpec]:
        return next(iter(self._assignments.values())).fields

    def to_wide(
        self, on_overlap: Literal["error", "exclude"] = "error"
    ) -> pd.DataFrame:
        """Return one row per labelled Record: ID, text and each Field.

        Skipped and not-yet-labelled Records are left out. Overlap Subset
        Records may have several Labellers' values, and v1 does not choose
        between them.

        Parameters
        ----------
        on_overlap : {"error", "exclude"}, default "error"
            What to do with labelled Overlap Subset Records: raise a
            ``ValueError``, or leave them out of the result.

        Returns
        -------
        pandas.DataFrame
            Columns are the ID column, the text column and each Field.
        """
        if on_overlap not in ("error", "exclude"):
            raise ValueError("on_overlap must be 'error' or 'exclude'.")
        id_column = self._project["id_column"]
        labelled = self.labels[~self.labels["skipped"].astype(bool)]
        in_overlap = labelled[id_column].isin(self._project["overlap_ids"])
        n_overlap = labelled.loc[in_overlap, id_column].nunique()
        if n_overlap and on_overlap == "error":
            raise ValueError(
                f"{n_overlap} Records have labels from the Overlap Subset, "
                "where Labellers may disagree. Pass on_overlap='exclude' to "
                "leave them out."
            )
        labelled = labelled[~in_overlap]

        texts = {
            r.id: r.text for a in self._assignments.values() for r in a.records
        }
        text_column = self._project["text_column"]
        field_names = [f.name for f in self._fields]
        return pd.DataFrame(
            {
                id_column: labelled[id_column],
                text_column: labelled[id_column].map(texts),
                **{name: labelled[name] for name in field_names},
            }
        ).reset_index(drop=True)

    def agreement(self) -> pd.DataFrame:
        """Measure agreement between Labellers on the Overlap Subset.

        Only Overlap Subset Records that every Labeller has labelled are
        used. Records that any Labeller Skipped are left out and counted in
        ``n_skipped``.

        Returns
        -------
        pandas.DataFrame
            One row per Field, with columns:

            - ``field``: the Field name.
            - ``method``: ``"cohen"`` (two Labellers) or ``"fleiss"`` (three
              or more) for single-choice, ``bool`` and ``int`` Fields, with
              each value treated as a separate category. Missing for other
              Fields, where only raw agreement is reported, and when no
              Records can be compared yet.
            - ``kappa``: Cohen's or Fleiss' kappa, or NaN if not
              applicable or undefined (e.g. everyone gave the same value
              throughout).
            - ``percent_agreement``: the share of Records where every
              Labeller gave exactly the same value, or NaN if no Records
              can be compared yet.
            - ``n_records``: the number of Records compared.
            - ``n_skipped``: Overlap Subset Records left out due to a Skip.

        Raises
        ------
        ValueError
            If the project has no Overlap Subset.
        """
        overlap_ids = self._project["overlap_ids"]
        if not overlap_ids:
            raise ValueError(
                "This project has no Overlap Subset, so agreement cannot be "
                "measured."
            )
        labellers = list(self._assignments)
        id_column = self._project["id_column"]
        responses = self.labels[self.labels[id_column].isin(overlap_ids)]
        skipped_ids = set(
            responses.loc[responses["skipped"].astype(bool), id_column]
        )
        counts = responses[id_column].value_counts()
        complete_ids = [
            i
            for i in overlap_ids
            if counts.get(i, 0) == len(labellers) and i not in skipped_ids
        ]
        by_record = responses.set_index([id_column, "labeller"])

        rows = []
        for spec in self._fields:
            values_by_record = [
                [
                    _comparable(by_record.loc[(i, name), spec.name])
                    for name in labellers
                ]
                for i in complete_ids
            ]
            method, kappa = None, math.nan
            if spec.kind in _CATEGORICAL_KINDS and values_by_record:
                method = "cohen" if len(labellers) == 2 else "fleiss"
                kappa = _KAPPAS[method](values_by_record)
            rows.append(
                {
                    "field": spec.name,
                    "method": method,
                    "kappa": kappa,
                    "percent_agreement": (
                        sum(len(set(r)) == 1 for r in values_by_record)
                        / len(values_by_record)
                        if values_by_record
                        else math.nan
                    ),
                    "n_records": len(values_by_record),
                    "n_skipped": len(skipped_ids),
                }
            )
        return pd.DataFrame(rows)


def _comparable(value: Any) -> Any:
    """Make a Field value hashable, ignoring order in multi-choice lists."""
    if isinstance(value, list):
        return tuple(sorted(value, key=repr))
    return (type(value).__name__, value)


def _cohen_kappa(values: list[list[Any]]) -> float:
    n = len(values)
    first = Counter(r[0] for r in values)
    second = Counter(r[1] for r in values)
    observed = sum(a == b for a, b in values) / n
    expected = sum(first[k] * second[k] for k in first) / n**2
    return _kappa(observed, expected)


def _fleiss_kappa(values: list[list[Any]]) -> float:
    n_records, n_labellers = len(values), len(values[0])
    per_record = [Counter(r) for r in values]
    totals: Counter = sum(per_record, Counter())
    expected = sum(
        (count / (n_records * n_labellers)) ** 2 for count in totals.values()
    )
    observed = (
        sum(
            (sum(c**2 for c in counts.values()) - n_labellers)
            / (n_labellers * (n_labellers - 1))
            for counts in per_record
        )
        / n_records
    )
    return _kappa(observed, expected)


def _kappa(observed: float, expected: float) -> float:
    if expected == 1:
        return math.nan
    return (observed - expected) / (1 - expected)


_KAPPAS = {"cohen": _cohen_kappa, "fleiss": _fleiss_kappa}


def merge_assignments(location: str | Path) -> Merged:
    """Combine every Labeller's Responses, whether finished or not.

    Parameters
    ----------
    location : str or pathlib.Path
        The local directory or ``s3://`` prefix passed to
        :func:`~laurium.labelling.create_assignments`.

    Returns
    -------
    Merged
        The long ``labels`` table and per-Labeller ``progress``.
    """
    project = _storage.read_json(_storage.join(location, PROJECT_FILE))
    assignments = {
        name: open_assignment(location, name) for name in project["labellers"]
    }
    field_names = [f["name"] for f in project["fields"]]
    columns = [project["id_column"], "labeller", *field_names]

    rows = []
    progress = []
    for name, assignment in assignments.items():
        responses = [
            r
            for r in (
                assignment.response(rec.id) for rec in assignment.records
            )
            if r is not None
        ]
        for r in responses:
            values = r.values or {}
            rows.append(
                [r.record_id, name, *(values.get(f) for f in field_names)]
                + [r.skipped, r.skip_reason, r.timestamp]
            )
        n_skipped = sum(r.skipped for r in responses)
        progress.append(
            {
                "labeller": name,
                "assigned": len(assignment.records),
                "labelled": len(responses) - n_skipped,
                "skipped": n_skipped,
                "remaining": len(assignment.records) - len(responses),
            }
        )

    return Merged(
        labels=pd.DataFrame(
            rows, columns=columns + _RESPONSE_COLUMNS, dtype=object
        ),
        progress=pd.DataFrame(progress),
        _assignments=assignments,
        _project=project,
    )
