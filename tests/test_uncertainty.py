"""Tests for the uncertainty of repeated answers."""

import numpy as np
import pytest

from laurium.components import similarity as sim
from laurium.components import uncertainty as unc

SCALE = ["1", "2", "3", "4", "5"]


def shannon(labels):
    """Return the Shannon entropy (nats) of how often each label occurs."""
    _, counts = np.unique(labels, return_counts=True)
    share = counts / counts.sum()
    return float(-np.sum(share * np.log(share)))


def test_identical_answers_have_no_uncertainty():
    """Giving the same answer every time is zero uncertainty."""
    for table in (
        sim.nominal_similarity(SCALE),
        sim.ordinal_similarity(SCALE),
    ):
        assert unc.kernel_language_entropy(["3"] * 10, table) == pytest.approx(
            0
        )


def test_certainty_is_exactly_zero_not_negative_zero():
    """A certain answer prints as 0.0, never -0.0."""
    table = sim.nominal_similarity(["a", "b"])
    value = unc.kernel_language_entropy(["a", "a", "a"], table)
    assert value == 0.0 and str(value) == "0.0"


def test_nominal_classes_give_the_shannon_entropy_of_the_answers():
    """With every class equally different it is ordinary entropy."""
    table = sim.nominal_similarity(["billing", "service", "other"])
    answers = ["billing"] * 6 + ["service"] * 3 + ["other"]
    assert unc.kernel_language_entropy(answers, table) == pytest.approx(
        shannon(answers)
    )


def test_two_equally_different_answers_give_log_two():
    """Half and half between two unrelated classes is ln 2."""
    table = sim.nominal_similarity(["a", "b"])
    assert unc.kernel_language_entropy(
        ["a"] * 5 + ["b"] * 5, table
    ) == pytest.approx(np.log(2))


def test_similar_answers_count_as_less_uncertain():
    """Splitting between 4 and 5 is less uncertain than between 1 and 5."""
    table = sim.ordinal_similarity(SCALE)
    near = unc.kernel_language_entropy(["4"] * 5 + ["5"] * 5, table)
    far = unc.kernel_language_entropy(["1"] * 5 + ["5"] * 5, table)
    assert near < far
    assert far == pytest.approx(np.log(2))  # 1 and 5 are completely different


def test_two_answers_with_known_similarity_match_the_hand_calculation():
    """Two answers with similarity c have eigenvalues (1 +/- c) / 2."""
    c = 0.8
    table = sim.SimilarityTable(
        ("a", "b"), np.array([[1, c], [c, 1]]), sim.OTHER
    )
    expected = -sum(v * np.log(v) for v in ((1 + c) / 2, (1 - c) / 2))
    assert unc.kernel_language_entropy(["a", "b"], table) == pytest.approx(
        expected
    )
    # the same shares repeated give the same value
    assert unc.kernel_language_entropy(
        ["a"] * 4 + ["b"] * 4, table
    ) == pytest.approx(expected)


def test_entropy_is_between_zero_and_the_log_of_the_number_of_answers():
    """The value never leaves its possible range."""
    rng = np.random.default_rng(0)
    table = sim.ordinal_similarity(SCALE)
    for _ in range(20):
        answers = [
            str(v) for v in rng.integers(1, 6, size=int(rng.integers(2, 15)))
        ]
        value = unc.kernel_language_entropy(answers, table)
        assert -1e-9 <= value <= np.log(len(answers)) + 1e-9


def test_numbers_are_matched_by_their_text_and_failed_draws_are_left_out():
    """Numeric answers match class names; None is never an answer."""
    table = sim.ordinal_similarity(SCALE)
    assert unc.kernel_language_entropy([4, 4, 5, None], table) == (
        pytest.approx(unc.kernel_language_entropy(["4", "4", "5"], table))
    )


def test_fewer_than_two_answers_cannot_be_scored():
    """One answer, or only failed draws, gives no value."""
    table = sim.nominal_similarity(["a", "b"])
    assert unc.kernel_language_entropy(["a"], table) is None
    assert unc.kernel_language_entropy([None, None, "a"], table) is None
    assert unc.kernel_language_entropy([], table) is None


def test_an_answer_outside_the_classes_is_an_error():
    """A label the table does not know is reported, not guessed."""
    table = sim.nominal_similarity(["a", "b"])
    with pytest.raises(ValueError, match="not among the classes"):
        unc.kernel_language_entropy(["a", "z"], table)


def test_each_field_is_measured_separately_and_failed_runs_are_left_out():
    """One value per field, from the runs that succeeded."""
    tables = {
        "category": sim.nominal_similarity(["billing", "service"]),
        "score": sim.ordinal_similarity(["1", "2", "3"]),
    }
    draws = [
        {"category": "billing", "score": 1},
        {"category": "service", "score": 1},
        None,
        {"category": "billing", "score": 1},
    ]
    result = unc.kernel_language_entropy_per_field(draws, tables)
    assert result["score"] == pytest.approx(0)
    assert result["category"] == pytest.approx(
        shannon(["billing", "service", "billing"])
    )
