"""Elicit how similar a field's classes are, and build a valid kernel.

Uncertainty measures such as semantic entropy, kernel language entropy and
similarity-sensitive entropy need to know how similar two answers are. For free
text this comes from a model, but for a fixed list of classes only the user
knows: the classes of a 1 to 5 scale are ordered, the outcomes of a sentence
are partly alike, and unrelated topics are all equally different.

This module asks the user what kind of classes they have (nominal, ordinal,
tree or other), asks only the follow-up questions that kind needs, and turns
the answers into a similarity table. Every table has a unit diagonal, entries
between 0 and 1, and is positive semi-definite, so it can be used as a kernel
whatever scale the user typed their answers on.

Every function works on one field. Each field of a schema gets its own table.
"""

import typing
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

NOMINAL = "nominal"
ORDINAL = "ordinal"
TREE = "tree"
OTHER = "other"
DATA_TYPES = (NOMINAL, ORDINAL, TREE, OTHER)

_TOLERANCE = 1e-9
_ROOT = "(root)"


@dataclass(frozen=True)
class SimilarityTable:
    """The similarity between every pair of classes of one field.

    Attributes
    ----------
    classes : tuple[str, ...]
        The class names, in the order of the rows and columns.
    matrix : numpy.ndarray
        Square table of similarities. The diagonal is 1, entries lie between 0
        and 1 (0 meaning completely different), and the table is positive
        semi-definite.
    data_type : str
        The kind of classes the table was built for.
    shrinkage : float
        How far the user's values were pulled towards "all classes equally
        different" to make the table valid, between 0 (not at all) and 1.
        A large value means the values given could not be represented as
        similarities and the table is mostly nominal.
    """

    classes: tuple[str, ...]
    matrix: np.ndarray
    data_type: str
    shrinkage: float = 0.0

    def similarity(self, first: str, second: str) -> float:
        """Return the similarity between two classes.

        Parameters
        ----------
        first : str
            A class name.
        second : str
            A class name.

        Returns
        -------
        float
            Similarity between 0 and 1.
        """
        index = {name: i for i, name in enumerate(self.classes)}
        return float(self.matrix[index[first], index[second]])


def _check_classes(classes: Sequence[str]) -> tuple[str, ...]:
    names = tuple(str(name) for name in classes)
    if len(names) < 2:
        raise ValueError("A field needs at least two classes.")
    if len(set(names)) != len(names):
        raise ValueError("Class names must be unique.")
    return names


def make_valid_kernel(similarity: np.ndarray) -> tuple[np.ndarray, float]:
    """Make a similarity table a valid kernel without losing its ordering.

    If the table has negative eigenvalues it is mixed with the identity (the
    "all classes equally different" table) by the smallest amount that
    removes them. This keeps the diagonal at 1, keeps every entry between 0
    and 1 and keeps the order of the similarities.

    Parameters
    ----------
    similarity : numpy.ndarray
        Square, symmetric table with a unit diagonal and entries between 0 and
        1.

    Returns
    -------
    tuple[numpy.ndarray, float]
        The valid table, and the shrinkage that was needed (0 if none).
    """
    table = (similarity + similarity.T) / 2
    np.fill_diagonal(table, 1.0)
    smallest = float(np.linalg.eigvalsh(table).min())
    if smallest >= -_TOLERANCE:
        return table, 0.0
    shrinkage = min(1.0, -smallest / (1.0 - smallest) + _TOLERANCE)
    mixed = (1.0 - shrinkage) * table + shrinkage * np.eye(len(table))
    return mixed, shrinkage


def _from_distances(
    classes: tuple[str, ...], distances: np.ndarray, data_type: str
) -> SimilarityTable:
    """Turn pairwise differences, on any scale, into a similarity table."""
    distances = np.asarray(distances, dtype=float)
    size = len(classes)
    if distances.shape != (size, size):
        raise ValueError("Differences must cover every pair of classes.")
    if not np.all(np.isfinite(distances)) or np.any(distances < 0):
        raise ValueError("Differences must be finite and not negative.")
    if not np.allclose(distances, distances.T):
        raise ValueError(
            "The difference between two classes must not depend "
            "on the order they are given in."
        )
    if not np.allclose(np.diag(distances), 0):
        raise ValueError("A class must have difference 0 from itself.")
    largest = distances.max()
    if largest <= 0:
        raise ValueError("At least one pair of classes must differ.")
    # Dividing by the largest difference makes the scale the user typed on
    # irrelevant: the most different pair is always completely different.
    similarity = 1.0 - distances / largest
    matrix, shrinkage = make_valid_kernel(similarity)
    return SimilarityTable(classes, matrix, data_type, shrinkage)


def nominal_similarity(classes: Sequence[str]) -> SimilarityTable:
    """Build the table for classes that are all equally different.

    Parameters
    ----------
    classes : Sequence[str]
        The class names.

    Returns
    -------
    SimilarityTable
        Table with 1 on the diagonal and 0 elsewhere.
    """
    names = _check_classes(classes)
    return SimilarityTable(names, np.eye(len(names)), NOMINAL)


def ordinal_similarity(
    ordered_classes: Sequence[str], gaps: Sequence[float] | None = None
) -> SimilarityTable:
    """Build the table for classes with a natural order.

    Similarity falls in proportion to the distance along the order.

    Parameters
    ----------
    ordered_classes : Sequence[str]
        The class names from lowest to highest.
    gaps : Sequence[float], optional
        The size of each step between neighbouring classes, one fewer than the
        classes. By default every step is the same size.

    Returns
    -------
    SimilarityTable
        The similarity table, in the order given.
    """
    names = _check_classes(ordered_classes)
    steps = [1.0] * (len(names) - 1) if gaps is None else list(gaps)
    if len(steps) != len(names) - 1:
        raise ValueError("Give one gap for each pair of neighbouring classes.")
    if any(step <= 0 for step in steps):
        raise ValueError("Gaps must be positive.")
    position = np.concatenate([[0.0], np.cumsum(steps)])
    distances = np.abs(position[:, None] - position[None, :])
    return _from_distances(names, distances, ORDINAL)


Tree = Mapping[str, "Tree | None"]


def _tree_paths(tree: Tree) -> dict[str, tuple[str, ...]]:
    """Map every node name to the names on the path from the root to it."""
    paths: dict[str, tuple[str, ...]] = {}

    def walk(node: Tree, above: tuple[str, ...]) -> None:
        for name, children in node.items():
            if name in paths:
                raise ValueError(
                    f"The name '{name}' appears twice in the tree."
                )
            paths[name] = (*above, name)
            walk(children or {}, paths[name])

    walk(tree, ())
    return paths


def tree_similarity(classes: Sequence[str], tree: Tree) -> SimilarityTable:
    """Build the table for classes arranged in a tree.

    Two classes are more similar the fewer steps there are between them
    through the tree. Any node of the tree can be a class, so a class may be
    the parent of other classes (for example "child" above "daughter").

    Parameters
    ----------
    classes : Sequence[str]
        The class names. Each must be a node of the tree.
    tree : Mapping
        Nested mapping of node name to its children, with ``None`` or an empty
        mapping for a node with no children. Several top-level nodes are
        treated as sitting under one shared root.

    Returns
    -------
    SimilarityTable
        The similarity table.
    """
    names = _check_classes(classes)
    paths = _tree_paths({_ROOT: tree} if len(tree) != 1 else tree)
    missing = [name for name in names if name not in paths]
    if missing:
        raise ValueError(f"Classes not found in the tree: {missing}")

    def steps_between(first: str, second: str) -> int:
        one, two = paths[first], paths[second]
        shared = sum(1 for a, b in zip(one, two, strict=False) if a == b)
        return len(one) + len(two) - 2 * shared

    distances = np.array(
        [[steps_between(a, b) for b in names] for a in names], dtype=float
    )
    return _from_distances(names, distances, TREE)


def parse_tree_text(text: str) -> dict:
    """Read a tree written as an indented outline.

    Parameters
    ----------
    text : str
        One node per line. A line indented further than the line above is its
        child. Blank lines are ignored.

    Returns
    -------
    dict
        Nested mapping suitable for :func:`tree_similarity`.

    Raises
    ------
    ValueError
        If a name is written more than once.
    """
    root: dict = {}
    seen: set[str] = set()
    stack: list[tuple[int, dict]] = [(-1, root)]
    for line in text.expandtabs(4).splitlines():
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        name = line.strip().lstrip("-*").strip()
        if not name:
            continue
        if name in seen:
            raise ValueError(f"The name '{name}' appears twice in the tree.")
        seen.add(name)
        while stack[-1][0] >= indent:
            stack.pop()
        node: dict = {}
        stack[-1][1][name] = node
        stack.append((indent, node))
    return root


def pairwise_similarity(
    classes: Sequence[str],
    differences: Mapping[tuple[str, str], float] | np.ndarray,
) -> SimilarityTable:
    """Build the table from how different the user says each pair is.

    Parameters
    ----------
    classes : Sequence[str]
        The class names.
    differences : Mapping or numpy.ndarray
        Either a mapping from ``(class, class)`` to how different the two are
        (0 for identical, any larger number for more different, on any
        scale), with every pair present in one order or both, or a square
        array in the order of ``classes``.

    Returns
    -------
    SimilarityTable
        The similarity table.
    """
    names = _check_classes(classes)
    if isinstance(differences, Mapping):
        size = len(names)
        index = {name: i for i, name in enumerate(names)}
        distances = np.full((size, size), np.nan)
        np.fill_diagonal(distances, 0.0)
        for (first, second), value in differences.items():
            if first not in index or second not in index:
                raise ValueError(f"Unknown class in pair ({first}, {second})")
            i, j = index[first], index[second]
            if not np.isnan(distances[i, j]) and i != j:
                if distances[i, j] != value:
                    raise ValueError(
                        f"Two different values given for ({first}, {second})."
                    )
            distances[i, j] = distances[j, i] = value
        if np.isnan(distances).any():
            raise ValueError("Every pair of classes needs a difference.")
    else:
        distances = np.asarray(differences, dtype=float)
    return _from_distances(names, distances, OTHER)


def _ask_choice(ask: Callable[[str], str], say: Callable[[str], None]) -> str:
    say(
        "What kind of classes are these?\n"
        "  1. nominal  - no order; every pair is equally different\n"
        "  2. ordinal  - they have an order (for example a 1 to 5 scale)\n"
        "  3. tree     - they group into broader categories\n"
        "  4. other    - I will say how different each pair is"
    )
    while True:
        answer = ask("Type 1-4 or the name: ").strip().lower()
        if answer in DATA_TYPES:
            return answer
        if answer in {"1", "2", "3", "4"}:
            return DATA_TYPES[int(answer) - 1]
        say("Please type 1, 2, 3 or 4.")


def _ask_number(
    ask: Callable[[str], str], say: Callable[[str], None], prompt: str
) -> float:
    while True:
        try:
            value = float(ask(prompt))
        except ValueError:
            say("Please type a number.")
            continue
        if value >= 0 and np.isfinite(value):
            return value
        say("Please type a number that is not negative.")


def elicit_similarity(
    classes: Sequence[str],
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
    field_name: str | None = None,
) -> SimilarityTable:
    """Ask the user how similar a field's classes are, and build the table.

    The user says whether the classes are nominal, ordinal, a tree or other,
    and is then asked only what that kind needs: nothing for nominal, the
    order for ordinal, the tree for tree, and how different each pair is for
    other. Answers that cannot be used are explained and asked again.

    Parameters
    ----------
    classes : Sequence[str]
        The class names.
    ask : Callable[[str], str], optional
        Shows a prompt and returns the user's reply, by default ``input``.
    say : Callable[[str], None], optional
        Shows a message, by default ``print``.
    field_name : str, optional
        Name of the field, shown to the user.

    Returns
    -------
    SimilarityTable
        The similarity table.
    """
    names = _check_classes(classes)
    say(
        f"Field{f' {field_name!r}' if field_name else ''} has these classes: "
        f"{', '.join(names)}"
    )
    data_type = _ask_choice(ask, say)
    if data_type == NOMINAL:
        return nominal_similarity(names)
    if data_type == ORDINAL:
        return _elicit_ordinal(names, ask, say)
    if data_type == TREE:
        return _elicit_tree(names, ask, say)
    return _elicit_pairwise(names, ask, say)


def _elicit_ordinal(
    names: tuple[str, ...],
    ask: Callable[[str], str],
    say: Callable[[str], None],
) -> SimilarityTable:
    while True:
        reply = ask(
            "Type the classes from lowest to highest, separated by commas: "
        )
        ordered = [part.strip() for part in reply.split(",") if part.strip()]
        if sorted(ordered) == sorted(names):
            break
        say(f"Use each of these exactly once: {', '.join(names)}")
    equal = (
        ask(
            "Are the steps between neighbouring classes the same size? (y/n): "
        )
        .strip()
        .lower()
        .startswith("y")
    )
    gaps = None
    if not equal:
        say("Give the size of each step (any scale; larger = bigger step).")
        gaps = []
        for low, high in zip(ordered, ordered[1:], strict=False):
            while True:
                size = _ask_number(ask, say, f"  {low} -> {high}: ")
                if size > 0:
                    break
                say("A step must be bigger than 0.")
            gaps.append(size)
    return ordinal_similarity(ordered, gaps)


def _group_loops(
    parents: dict[str, str | None], name: str, group: str
) -> bool:
    """Say whether putting ``name`` under ``group`` would make a loop."""
    current: str | None = group
    while current is not None:
        if current == name:
            return True
        current = parents.get(current)
    return False


def _tree_from_parents(parents: dict[str, str | None]) -> dict:
    """Nest the names under the group each one was said to belong to."""

    def below(group: str | None) -> dict:
        return {
            name: below(name)
            for name, parent in parents.items()
            if parent == group
        }

    return below(None)


def _format_tree(tree: dict, depth: int = 0) -> list[str]:
    lines = []
    for name, children in tree.items():
        lines.append("    " * depth + name)
        lines.extend(_format_tree(children, depth + 1))
    return lines


def _elicit_tree(
    names: tuple[str, ...],
    ask: Callable[[str], str],
    say: Callable[[str], None],
) -> SimilarityTable:
    say(
        "For each class, type the broader group it belongs to, or press "
        "Enter if it is at the top. A group can have any name (for example "
        "'female'); each group you name is then asked about too, so you can "
        "build the tree up level by level."
    )
    while True:
        parents: dict[str, str | None] = {}
        queue = list(names)
        while queue:
            name = queue.pop(0)
            while True:
                group = ask(f"Broader group of '{name}' (Enter if none): ")
                group = group.strip()
                if group == name:
                    say("Something cannot be its own group.")
                elif group and _group_loops(parents, name, group):
                    say(f"'{group}' is inside '{name}': that is a loop.")
                else:
                    break
            parents[name] = group or None
            if group and group not in parents and group not in queue:
                queue.append(group)
        tree = _tree_from_parents(parents)
        say("The tree is:\n" + "\n".join(_format_tree(tree)))
        reply = ask("Is this right? (y/n): ").strip().lower()
        if reply.startswith("y"):
            return tree_similarity(names, tree)
        say("Let's go through it again.")


def _elicit_pairwise(
    names: tuple[str, ...],
    ask: Callable[[str], str],
    say: Callable[[str], None],
) -> SimilarityTable:
    say(
        "How different is each pair? Use 0 for identical and larger numbers "
        "for more different, on any scale you like."
    )
    while True:
        differences = {}
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                differences[(first, second)] = _ask_number(
                    ask, say, f"  {first} vs {second}: "
                )
        if any(value > 0 for value in differences.values()):
            return pairwise_similarity(names, differences)
        say("At least one pair must be different. Please enter them again.")


def elicit_similarities_for_schema(
    schema: Mapping[str, typing.Any],
    ask: Callable[[str], str] = input,
    say: Callable[[str], None] = print,
) -> dict[str, SimilarityTable]:
    """Elicit one similarity table for each ``Literal`` field of a schema.

    Fields that are not a ``Literal`` list of classes (free text, numbers)
    are skipped with a message, since they have no fixed classes to compare.
    The class names are ``str`` of each ``Literal`` value, so numbers such as
    ``Literal[1, 2, 3]`` become "1", "2", "3".

    Parameters
    ----------
    schema : Mapping[str, Any]
        Field name to its type, as given to the prompt builder.
    ask : Callable[[str], str], optional
        Shows a prompt and returns the user's reply, by default ``input``.
    say : Callable[[str], None], optional
        Shows a message, by default ``print``.

    Returns
    -------
    dict[str, SimilarityTable]
        One table per ``Literal`` field.
    """
    tables = {}
    for field, field_type in schema.items():
        if typing.get_origin(field_type) is not typing.Literal:
            say(f"Skipping {field!r}: it is not a fixed list of classes.")
            continue
        classes = [str(value) for value in typing.get_args(field_type)]
        tables[field] = elicit_similarity(
            classes, ask=ask, say=say, field_name=field
        )
    return tables
