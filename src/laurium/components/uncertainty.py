"""Uncertainty of a model's answers from how much repeated answers differ.

The model is asked the same question several times, with some randomness. If
it gives the same answer every time it is certain; if its answers differ it is
not. How much "differ" matters depends on the data: for a 1 to 5 scale, 4 and 5
are nearly the same answer but 1 and 5 are not, whereas different topics are
all equally different. The similarity between classes comes from a
:class:`~laurium.components.similarity.SimilarityTable`.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from laurium.components.similarity import SimilarityTable

_EIGENVALUE_FLOOR = 1e-12


def kernel_language_entropy(
    samples: Sequence[Any], table: SimilarityTable
) -> float | None:
    """Measure the uncertainty of repeated answers to one field.

    This is the von Neumann entropy of the kernel of the answers (Nikitin et
    al., 2024, "Kernel Language Entropy"): the similarity between every pair of
    answers is put in a table, the table is scaled so its diagonal sums to 1,
    and the Shannon entropy of the table's eigenvalues is taken.

    The result is 0 when every answer is the same. When all classes are
    equally different (nominal) it equals the Shannon entropy of the share of
    answers given to each class. When classes are partly similar it is lower
    than that, because answers that are close count as less different.
    ``exp(entropy)`` is the effective number of different answers.

    Parameters
    ----------
    samples : Sequence[Any]
        The repeated answers. Each is converted with ``str`` and must be one
        of the table's classes. ``None`` (a draw that failed) is left out and
        is never treated as an answer.
    table : SimilarityTable
        How similar the field's classes are.

    Returns
    -------
    float or None
        The entropy in nats (natural logarithm), between 0 and the log of the
        number of answers. ``None`` if fewer than two answers are left.

    Raises
    ------
    ValueError
        If an answer is not one of the table's classes.
    """
    answers = [str(sample) for sample in samples if sample is not None]
    if len(answers) < 2:
        return None
    index = {name: i for i, name in enumerate(table.classes)}
    unknown = sorted({a for a in answers if a not in index})
    if unknown:
        raise ValueError(f"Answers not among the classes: {unknown}")
    positions = np.array([index[answer] for answer in answers])
    kernel = table.matrix[np.ix_(positions, positions)] / len(answers)
    eigenvalues = np.linalg.eigvalsh(kernel)
    eigenvalues = eigenvalues[eigenvalues > _EIGENVALUE_FLOOR]
    entropy = float(-np.sum(eigenvalues * np.log(eigenvalues)))
    # Identical answers give rounding error (such as 2e-16 or -0.0), not 0
    return entropy if entropy > _EIGENVALUE_FLOOR else 0.0


def kernel_language_entropy_per_field(
    draws: Sequence[Mapping[str, Any] | None],
    tables: Mapping[str, SimilarityTable],
) -> dict[str, float | None]:
    """Measure the uncertainty of each field separately.

    Parameters
    ----------
    draws : Sequence[Mapping[str, Any] or None]
        One mapping of field name to answer for each repeated run of the
        model. ``None`` is a run that failed, and is left out.
    tables : Mapping[str, SimilarityTable]
        The similarity table of each field to measure.

    Returns
    -------
    dict[str, float or None]
        The entropy of each field in ``tables``, as in
        :func:`kernel_language_entropy`.
    """
    runs = [draw for draw in draws if draw is not None]
    return {
        field: kernel_language_entropy([run.get(field) for run in runs], table)
        for field, table in tables.items()
    }
