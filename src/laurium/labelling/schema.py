"""Label fields read from a Laurium schema, and checks on their values."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal, get_args, get_origin

from pydantic import FiniteFloat, TypeAdapter, ValidationError

logger = logging.getLogger(__name__)

FieldKind = Literal["literal", "multi_literal", "bool", "str", "int", "float"]
Option = str | int | bool

RESERVED_NAMES = frozenset({"row_id", "text", "labeller", "status"})

_SCALAR_KINDS: dict[type, FieldKind] = {
    bool: "bool",
    str: "str",
    int: "int",
    float: "float",
}
_SCALAR_ADAPTERS: dict[str, TypeAdapter] = {
    "bool": TypeAdapter(bool),
    "str": TypeAdapter(str),
    "int": TypeAdapter(int),
    "float": TypeAdapter(FiniteFloat),
}
_OPTION_TYPES = (str, int, bool)


@dataclass(frozen=True)
class LabelField:
    """One schema field that a labeller gives a value for.

    Attributes
    ----------
    name : str
        The schema field name, used as the output column name.
    description : str
        Guidance shown to the labeller; empty if the schema has none.
    kind : FieldKind
        Which input the field needs: a single choice (``literal``), a
        multiple choice (``multi_literal``), or a ``bool``, ``str``, ``int``
        or ``float`` value.
    options : tuple
        The allowed values for ``literal``, ``multi_literal`` and ``bool``
        fields, in schema order; empty for other kinds.
    """

    name: str
    description: str
    kind: FieldKind
    options: tuple[Option, ...] = ()

    def coerce(self, value: Any) -> Any:
        """Convert a submitted value to the field's type.

        Parameters
        ----------
        value : Any
            The value from the app or from a saved record. A string matching
            an option's text, such as ``"1"`` for ``Literal[0, 1]``, is
            converted to that option.

        Returns
        -------
        Any
            The value with the field's type. A multiple choice comes back as
            a list in option order.

        Raises
        ------
        ValueError
            If the value isn't allowed for this field.
        """
        if self.kind == "literal":
            return self.options[self.option_index(value)]
        if self.kind == "multi_literal":
            if not isinstance(value, list | tuple | set | frozenset):
                raise ValueError(f"field={self.name} needs a list of options")
            chosen = {self.option_index(item) for item in value}
            return [self.options[index] for index in sorted(chosen)]
        try:
            return _SCALAR_ADAPTERS[self.kind].validate_python(value)
        except ValidationError as exc:
            raise ValueError(
                f"field={self.name} needs a {self.kind} value"
            ) from exc

    def to_dict(self) -> dict[str, Any]:
        """Return the field as a JSON-ready dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "options": list(self.options),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LabelField:
        """Rebuild a field from the output of `to_dict`.

        Raises
        ------
        ValueError
            If the dictionary doesn't describe a valid field.
        """
        name = data.get("name")
        kind = data.get("kind")
        options = data.get("options", [])
        if not isinstance(name, str) or not name:
            raise ValueError("field definition has no name")
        if kind not in (*_SCALAR_ADAPTERS, "literal", "multi_literal"):
            raise ValueError(f"field={name} has unknown kind")
        if not isinstance(options, list) or not all(
            isinstance(option, _OPTION_TYPES) for option in options
        ):
            raise ValueError(f"field={name} options must be str, int or bool")
        return cls(
            name=name,
            description=str(data.get("description", "")),
            kind=kind,
            options=tuple(options),
        )

    def option_index(self, value: Any) -> int:
        """Return the position of a value in the field's options.

        Raises
        ------
        ValueError
            If the value isn't one of the options.
        """
        # Compare types as well as values, because 1 == True in Python.
        for index, option in enumerate(self.options):
            if type(value) is type(option) and value == option:
                return index
        if isinstance(value, str):
            for index, option in enumerate(self.options):
                if _matches_option_text(value, option):
                    return index
        raise ValueError(
            f"field={self.name} value must be one of {list(self.options)}"
        )


def load_fields(
    schema: dict[str, Any],
    descriptions: dict[str, str],
) -> list[LabelField]:
    """Read label fields from a Laurium schema.

    Parameters
    ----------
    schema : dict[str, Any]
        Field names mapped to types, as passed to
        ``make_dynamic_example_model``. Supported types are ``Literal[...]``,
        ``list[Literal[...]]``, ``bool``, ``str``, ``int`` and ``float``.
    descriptions : dict[str, str]
        Field names mapped to descriptions. Missing fields get an empty
        description.

    Returns
    -------
    list[LabelField]
        One field per schema entry, in schema order.

    Raises
    ------
    ValueError
        If the schema is empty, a field name is reserved for the output
        table, or a field's type isn't supported.
    """
    if not schema:
        raise ValueError("schema has no fields")
    fields = []
    for name, annotation in schema.items():
        if name in RESERVED_NAMES:
            raise ValueError(
                f"field={name} is reserved; rename it in the schema"
            )
        kind, options = _kind_and_options(name, annotation)
        fields.append(
            LabelField(
                name=name,
                description=descriptions.get(name, ""),
                kind=kind,
                options=options,
            )
        )
    logger.debug(f"label fields loaded fields={len(fields)}")
    return fields


def _kind_and_options(
    name: str, annotation: Any
) -> tuple[FieldKind, tuple[Option, ...]]:
    if get_origin(annotation) is Literal:
        return "literal", _literal_options(name, annotation)
    args = get_args(annotation)
    if (
        get_origin(annotation) is list
        and len(args) == 1
        and get_origin(args[0]) is Literal
    ):
        return "multi_literal", _literal_options(name, args[0])
    if annotation in _SCALAR_KINDS:
        kind = _SCALAR_KINDS[annotation]
        return kind, (True, False) if kind == "bool" else ()
    raise ValueError(f"field={name} has unsupported type {annotation!r}")


def _literal_options(name: str, annotation: Any) -> tuple[Option, ...]:
    options = get_args(annotation)
    if not all(isinstance(option, _OPTION_TYPES) for option in options):
        raise ValueError(
            f"field={name} has unsupported type {annotation!r}; "
            "options must be str, int or bool"
        )
    return options


def _matches_option_text(value: str, option: Option) -> bool:
    text = value.strip()
    if isinstance(option, bool):
        return text.lower() == str(option).lower()
    return text == str(option)
