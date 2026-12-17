"""Measure how well labellers agree on the shared rows."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from typing import Any

import pandas as pd
from sklearn.metrics import cohen_kappa_score
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

from laurium.labelling.schema import LabelField
from laurium.labelling.store import Job, LabelRecord, latest_labels

logger = logging.getLogger(__name__)

COLUMNS = [
    "field",
    "option",
    "method",
    "kappa",
    "n_rows",
    "n_excluded",
    "reason",
]
_UNSCORED_KINDS = {"str", "int", "float"}


def agreement(job: Job, records: Iterable[LabelRecord]) -> pd.DataFrame:
    """Score agreement between labellers on the shared rows.

    Two labellers get Cohen's kappa and three or more get Fleiss' kappa.
    Each option of a multiple-choice field is scored as a separate yes/no
    answer. A shared row counts only if every labeller's latest record for
    it has the status ``labelled``.

    Parameters
    ----------
    job : Job
        The labelling job.
    records : Iterable[LabelRecord]
        Saved records, from `read_labels`.

    Returns
    -------
    pandas.DataFrame
        One row per field, or per option of a multiple-choice field, with
        columns ``field``, ``option`` (None unless multiple choice),
        ``method`` (``cohen``, ``fleiss`` or None if not scored), ``kappa``
        (missing when it can't be calculated), ``n_rows`` (shared rows used),
        ``n_excluded`` (shared rows left out because a labeller skipped, was
        unsure or hasn't labelled them yet) and ``reason`` (why ``kappa`` is
        missing).
    """
    latest = latest_labels(records)
    labellers = job.allocation.labellers
    method = _method(len(labellers))
    results = []
    for field in job.fields:
        answers, n_excluded = _shared_answers(field, job, latest)
        if field.kind in _UNSCORED_KINDS:
            results.append(
                [
                    field.name,
                    None,
                    None,
                    None,
                    len(answers),
                    n_excluded,
                    "free-text and numeric fields aren't scored",
                ]
            )
            continue
        for option, categories, to_category in _questions(field):
            matrix = [[to_category(value) for value in row] for row in answers]
            kappa, reason = _kappa(matrix, len(labellers), categories)
            results.append(
                [
                    field.name,
                    option,
                    method,
                    kappa,
                    len(matrix),
                    n_excluded,
                    reason,
                ]
            )
    table = pd.DataFrame(results, columns=COLUMNS)
    table["option"] = pd.Series([row[1] for row in results], dtype=object)
    logger.info(
        f"agreement calculated scores={table['kappa'].notna().sum()} "
        f"shared_rows={len(job.allocation.shared)}"
    )
    return table


def _method(n_labellers: int) -> str | None:
    if n_labellers < 2:
        return None
    return "cohen" if n_labellers == 2 else "fleiss"


def _shared_answers(
    field: LabelField,
    job: Job,
    latest: dict[tuple[str, str], LabelRecord],
) -> tuple[list[list[Any]], int]:
    answers = []
    for row_id in job.allocation.shared:
        records = [
            latest.get((labeller, row_id))
            for labeller in job.allocation.labellers
        ]
        if all(
            record is not None and record.status == "labelled"
            for record in records
        ):
            answers.append([record.values[field.name] for record in records])
    return answers, len(job.allocation.shared) - len(answers)


def _questions(
    field: LabelField,
) -> list[tuple[Any, int, Callable[[Any], int]]]:
    if field.kind == "multi_literal":
        return [
            (
                option,
                2,
                lambda chosen, index=index: int(
                    index in {field.option_index(item) for item in chosen}
                ),
            )
            for index, option in enumerate(field.options)
        ]
    return [(None, len(field.options), field.option_index)]


def _kappa(
    matrix: list[list[int]],
    n_labellers: int,
    n_categories: int,
) -> tuple[float | None, str | None]:
    if n_labellers < 2:
        return None, "fewer than two labellers"
    if len(matrix) < 2:
        return None, "fewer than two shared rows labelled by everyone"
    if len({category for row in matrix for category in row}) < 2:
        return None, "every answer is the same, so kappa is undefined"
    if n_labellers == 2:
        first, second = zip(*matrix, strict=True)
        score = cohen_kappa_score(
            first, second, labels=list(range(n_categories))
        )
    else:
        table, _ = aggregate_raters(matrix, n_cat=n_categories)
        score = fleiss_kappa(table)
    return float(score), None
