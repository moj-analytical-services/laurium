"""Tests for the similarity tables built from what the user says."""

from typing import Literal

import numpy as np
import pytest

from laurium.components import similarity as sim

SCALE = ["1", "2", "3", "4", "5"]
RELATIONS = ["child", "daughter", "son", "step-daughter"]
RELATION_TREE = """
child
    female
        daughter
        step-daughter
    male
        son
"""


def assert_valid_kernel(table):
    """Check a table has every property a kernel needs."""
    matrix = table.matrix
    assert matrix.shape == (len(table.classes), len(table.classes))
    assert np.allclose(matrix, matrix.T)
    assert np.allclose(np.diag(matrix), 1.0)
    assert matrix.min() >= -1e-12 and matrix.max() <= 1 + 1e-12
    assert np.linalg.eigvalsh(matrix).min() >= -1e-8


def scripted(*replies):
    """Return an `ask` that gives the replies in order, and the prompts."""
    remaining = iter(replies)
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return next(remaining)

    return ask, prompts


def test_nominal_classes_are_all_equally_different():
    """Nominal classes get the identity table."""
    table = sim.nominal_similarity(["a", "b", "c"])
    assert np.array_equal(table.matrix, np.eye(3))
    assert_valid_kernel(table)


def test_ordinal_neighbours_are_alike_and_the_ends_are_not():
    """Ordinal similarity falls with distance along the order."""
    table = sim.ordinal_similarity(SCALE)
    assert table.similarity("1", "2") == pytest.approx(
        table.similarity("4", "5")
    )
    assert table.similarity("1", "2") > table.similarity("1", "3")
    assert table.similarity("1", "5") == pytest.approx(0.0)
    assert_valid_kernel(table)
    assert table.shrinkage == 0.0


def test_ordinal_gaps_change_the_table_and_their_scale_does_not_matter():
    """Unequal gaps change the table; their scale does not."""
    equal = sim.ordinal_similarity(["low", "mid", "high"])
    wide = sim.ordinal_similarity(["low", "mid", "high"], gaps=[1, 9])
    assert wide.similarity("low", "mid") > wide.similarity("mid", "high")
    assert equal.similarity("low", "mid") == pytest.approx(
        equal.similarity("mid", "high")
    )
    rescaled = sim.ordinal_similarity(["low", "mid", "high"], gaps=[100, 900])
    assert np.allclose(wide.matrix, rescaled.matrix)


@pytest.mark.parametrize("gaps", [[1], [1, 1, 1], [1, 0], [1, -2]])
def test_ordinal_rejects_unusable_gaps(gaps):
    """Gaps of the wrong number or not positive are rejected."""
    with pytest.raises(ValueError):
        sim.ordinal_similarity(["a", "b", "c"], gaps=gaps)


def test_tree_puts_siblings_closer_than_cousins():
    """Classes close in the tree are more similar than distant ones."""
    table = sim.tree_similarity(RELATIONS, sim.parse_tree_text(RELATION_TREE))
    assert table.similarity("daughter", "step-daughter") > table.similarity(
        "daughter", "son"
    )
    # "child" is a class and also the parent of the others
    assert table.similarity("child", "daughter") > table.similarity(
        "daughter", "son"
    )
    assert_valid_kernel(table)


def test_tree_accepts_tabs_and_several_top_level_groups():
    """Tabs and several top-level groups are read correctly."""
    text = "custodial\n\timmediate custody\nnon-custodial\n\tfine\n\tdischarge"
    classes = ["immediate custody", "fine", "discharge"]
    table = sim.tree_similarity(classes, sim.parse_tree_text(text))
    assert table.similarity("fine", "discharge") > table.similarity(
        "fine", "immediate custody"
    )
    assert_valid_kernel(table)


def test_tree_rejects_missing_and_repeated_names():
    """Classes missing from the tree and repeated names are rejected."""
    tree = sim.parse_tree_text("a\n    b\n    c")
    with pytest.raises(ValueError, match="not found"):
        sim.tree_similarity(["b", "z"], tree)
    with pytest.raises(ValueError, match="twice"):
        sim.tree_similarity(["b", "c"], sim.parse_tree_text("a\n b\n c\n b"))


def test_pairwise_values_on_any_scale_give_the_same_table():
    """Pairwise differences on any scale give the same table."""
    pairs = {("a", "b"): 1, ("a", "c"): 4, ("b", "c"): 3}
    small = sim.pairwise_similarity(["a", "b", "c"], pairs)
    large = sim.pairwise_similarity(
        ["a", "b", "c"], {key: value * 1000 for key, value in pairs.items()}
    )
    assert np.allclose(small.matrix, large.matrix)
    assert small.similarity("a", "b") > small.similarity("a", "c")
    assert_valid_kernel(small)


def test_pairwise_pair_order_does_not_matter_but_conflicts_do():
    """Pairs may be given in either order, but not with two values."""
    forward = sim.pairwise_similarity(["a", "b"], {("a", "b"): 2})
    backward = sim.pairwise_similarity(["a", "b"], {("b", "a"): 2})
    assert np.allclose(forward.matrix, backward.matrix)
    with pytest.raises(ValueError, match="Two different values"):
        sim.pairwise_similarity(["a", "b"], {("a", "b"): 2, ("b", "a"): 3})


def test_pairwise_rejects_gaps_negatives_and_all_zero():
    """Missing pairs, negative values and all-zero values are rejected."""
    with pytest.raises(ValueError, match="Every pair"):
        sim.pairwise_similarity(["a", "b", "c"], {("a", "b"): 1})
    with pytest.raises(ValueError, match="not negative"):
        sim.pairwise_similarity(["a", "b"], {("a", "b"): -1})
    with pytest.raises(ValueError, match="must differ"):
        sim.pairwise_similarity(["a", "b"], {("a", "b"): 0})


def test_inconsistent_differences_are_repaired_without_reordering():
    """Impossible differences are made valid and keep their order."""
    # a is near b, b is near c, but a is far from c: not a valid kernel as is
    pairs = {("a", "b"): 1, ("b", "c"): 1, ("a", "c"): 10}
    table = sim.pairwise_similarity(["a", "b", "c"], pairs)
    assert table.shrinkage > 0
    assert_valid_kernel(table)
    assert table.similarity("a", "b") > table.similarity("a", "c")
    assert table.similarity("a", "b") == pytest.approx(
        table.similarity("b", "c")
    )


def test_classes_must_be_unique_and_at_least_two():
    """A field needs at least two uniquely named classes."""
    with pytest.raises(ValueError, match="at least two"):
        sim.nominal_similarity(["a"])
    with pytest.raises(ValueError, match="unique"):
        sim.nominal_similarity(["a", "a"])


def test_elicit_nominal_asks_nothing_more():
    """Choosing nominal asks no further questions."""
    ask, prompts = scripted("1")
    table = sim.elicit_similarity(["a", "b"], ask=ask, say=lambda _: None)
    assert table.data_type == sim.NOMINAL
    assert len(prompts) == 1


def test_elicit_ordinal_with_equal_steps_and_a_bad_first_answer():
    """A wrong ordering is explained and asked again."""
    messages = []
    ask, _ = scripted("ordinal", "1, 2, 3", "1, 2, 3, 4, 5", "y")
    table = sim.elicit_similarity(SCALE, ask=ask, say=messages.append)
    assert table.data_type == sim.ORDINAL
    assert any("exactly once" in message for message in messages)
    assert table.similarity("4", "5") > table.similarity("3", "5")


def test_elicit_ordinal_with_unequal_steps():
    """Unequal steps are asked for and used."""
    ask, _ = scripted("2", "low, mid, high", "n", "1", "9")
    table = sim.elicit_similarity(
        ["low", "mid", "high"], ask=ask, say=lambda _: None
    )
    assert table.similarity("low", "mid") > table.similarity("mid", "high")


def test_elicit_tree_builds_it_from_one_line_answers():
    """Each class is asked for its group, and new groups are asked about."""
    messages = []
    ask, prompts = scripted(
        "tree",
        "",  # child: top level
        "female",  # daughter
        "female",  # step-daughter
        "male",  # son
        "child",  # female
        "child",  # male
        "y",
    )
    table = sim.elicit_similarity(
        ["child", "daughter", "step-daughter", "son"],
        ask=ask,
        say=messages.append,
    )
    assert table.data_type == sim.TREE
    assert table.similarity("daughter", "step-daughter") > table.similarity(
        "daughter", "son"
    )
    assert any("female" in prompt for prompt in prompts)
    assert any("    female" in message for message in messages)


def test_elicit_tree_rejects_loops_and_starts_again_if_not_right():
    """A loop is explained and asked again; "n" redoes the whole tree."""
    messages = []
    ask, _ = scripted(
        "tree",
        "b",  # a is inside b
        "a",  # b inside a: a loop
        "",  # b: top level
        "",  # c: top level
        "n",  # not right
        "",  # a: top level
        "a",  # b inside a
        "a",  # c inside a
        "y",
    )
    table = sim.elicit_similarity(
        ["a", "b", "c"], ask=ask, say=messages.append
    )
    assert any("loop" in message for message in messages)
    assert table.similarity("a", "b") > table.similarity("b", "c")


def test_elicit_other_asks_for_each_pair_and_rejects_non_numbers():
    """Each pair is asked for, and non-numbers are asked again."""
    messages = []
    ask, prompts = scripted("4", "1", "x", "5", "3")
    table = sim.elicit_similarity(
        ["a", "b", "c"], ask=ask, say=messages.append
    )
    assert table.data_type == sim.OTHER
    assert any("number" in message for message in messages)
    assert table.similarity("a", "b") > table.similarity("a", "c")
    assert len([p for p in prompts if " vs " in p]) == 4  # one was repeated


def test_one_table_per_literal_field_and_other_fields_are_skipped():
    """Each Literal field gets a table; other fields are skipped."""
    schema = {
        "category": Literal["billing", "technical"],
        "score": Literal[1, 2, 3],
        "summary": str,
    }
    messages = []
    ask, _ = scripted("nominal", "ordinal", "1, 2, 3", "y")
    tables = sim.elicit_similarities_for_schema(
        schema, ask=ask, say=messages.append
    )
    assert list(tables) == ["category", "score"]
    assert tables["score"].classes == ("1", "2", "3")
    assert any("Skipping 'summary'" in message for message in messages)
