"""Turn saved labels into tables."""

from __future__ import annotations

import logging
from collections.abc import Iterable

import pandas as pd

from laurium.labelling.store import Job, LabelRecord, latest_labels

logger = logging.getLogger(__name__)

LONG_COLUMNS = ["row_id", "labeller", "field", "value", "status"]


def wide_table(job: Job, records: Iterable[LabelRecord]) -> pd.DataFrame:
    """Return one row per labelled row and labeller.

    Parameters
    ----------
    job : Job
        The labelling job.
    records : Iterable[LabelRecord]
        Saved records, from `read_labels`; only the latest record for each
        labeller and row is used.

    Returns
    -------
    pandas.DataFrame
        Columns ``row_id``, ``text``, ``labeller`` and ``status``, then one
        column per schema field named as in the schema. A shared row appears
        once for each labeller. Fields with no value are None. Rows are in
        input order, then allocation order of labellers.
    """
    latest = latest_labels(records)
    field_names = [field.name for field in job.fields]
    rows = []
    for row_id, text in job.texts.items():
        for labeller in job.allocation.labellers:
            record = latest.get((labeller, row_id))
            if record is None:
                continue
            rows.append(
                [row_id, text, labeller, record.status]
                + [record.values.get(name) for name in field_names]
            )
    columns = ["row_id", "text", "labeller", "status", *field_names]
    table = pd.DataFrame(rows, columns=columns)
    # Object columns keep each value's own type, so an int option stays an
    # int even when another row has no value.
    for name in field_names:
        table[name] = pd.Series(
            [row[columns.index(name)] for row in rows], dtype=object
        )
    logger.info(f"wide table built rows={len(table)}")
    return table


def long_table(job: Job, records: Iterable[LabelRecord]) -> pd.DataFrame:
    """Return the shared rows' labels with one row per field.

    Returns
    -------
    pandas.DataFrame
        Columns ``row_id``, ``labeller``, ``field``, ``value`` and
        ``status``, with one row per shared row, labeller and field. Fields
        with no value are None.
    """
    latest = latest_labels(records)
    rows = []
    for row_id in job.allocation.shared:
        for labeller in job.allocation.labellers:
            record = latest.get((labeller, row_id))
            if record is None:
                continue
            rows.extend(
                [
                    row_id,
                    labeller,
                    field.name,
                    record.values.get(field.name),
                    record.status,
                ]
                for field in job.fields
            )
    table = pd.DataFrame(rows, columns=LONG_COLUMNS)
    table["value"] = pd.Series([row[3] for row in rows], dtype=object)
    logger.info(f"long table built rows={len(table)}")
    return table
