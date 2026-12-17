"""Turn Laurium Schema types into Fields a Labeller can fill in."""

import math
import types
import typing
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, Union

import annotated_types
from pydantic.fields import FieldInfo
from pydantic.types import Strict

Kind = Literal["choice", "multi_choice", "bool", "text", "int", "float"]

_BOUNDS = {
    annotated_types.Ge: "ge",
    annotated_types.Gt: "gt",
    annotated_types.Le: "le",
    annotated_types.Lt: "lt",
}
_OPTION_TYPES = (str, int, float, bool)


class LabelValidationError(ValueError):
    """Raised when a Labeller's values do not fit the Schema."""


@dataclass(frozen=True)
class FieldSpec:
    """How one **Field** of a Schema is presented to and checked for a human.

    Attributes
    ----------
    name : str
        The Field name, as used in the Schema.
    kind : str
        One of ``"choice"``, ``"multi_choice"``, ``"bool"``, ``"text"``,
        ``"int"`` or ``"float"``.
    description : str
        The Field description shown to Labellers.
    options : tuple
        The allowed values for ``"choice"`` and ``"multi_choice"`` Fields.
    optional : bool
        Whether "no value" (``None``) is an acceptable value.
    bounds : dict
        Numeric bounds keyed by ``"ge"``, ``"gt"``, ``"le"`` and ``"lt"``.
    """

    name: str
    kind: Kind
    description: str = ""
    options: tuple = ()
    optional: bool = False
    bounds: dict[str, float] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "options": list(self.options),
            "optional": self.optional,
            "bounds": self.bounds,
        }

    def validate(self, value: Any) -> Any:
        """Check a Labeller's value for this Field and return it.

        An empty list for an Optional multi-select Field is returned as
        ``None``, meaning no value.

        Raises
        ------
        LabelValidationError
            If the value does not fit the Field's type, options or bounds.
        """
        if value == [] and self.kind == "multi_choice" and self.optional:
            value = None
        if value is None:
            if self.optional:
                return None
            raise self._invalid(value, "a value is required")
        problem = _CHECKS[self.kind](self, value)
        if problem:
            raise self._invalid(value, problem)
        return value

    def _invalid(self, value: Any, problem: str) -> LabelValidationError:
        return LabelValidationError(
            f"Invalid value {value!r} for Field {self.name!r}: {problem}."
        )

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "FieldSpec":
        """Rebuild a FieldSpec serialised by :meth:`to_json`."""
        return cls(
            name=data["name"],
            kind=data["kind"],
            description=data["description"],
            options=tuple(data["options"]),
            optional=data["optional"],
            bounds=data["bounds"],
        )


def validate_values(
    fields: list[FieldSpec], values: dict[str, Any]
) -> dict[str, Any]:
    """Check a full set of Field values; return them with every Field set.

    Optional Fields that are left out are filled with ``None``.

    Raises
    ------
    LabelValidationError
        If a Field is unknown, missing, or has an invalid value.
    """
    names = {f.name for f in fields}
    unknown = sorted(set(values) - names)
    if unknown:
        raise LabelValidationError(f"Unknown Fields: {', '.join(unknown)}.")
    return {f.name: f.validate(values.get(f.name)) for f in fields}


def _matches_option(value: Any, options: tuple) -> bool:
    # Compare types too, since ``True == 1`` and ``1 == 1.0`` in Python.
    return any(
        value == option and type(value) is type(option) for option in options
    )


def _check_choice(spec: FieldSpec, value: Any) -> str | None:
    if not _matches_option(value, spec.options):
        return f"must be one of {list(spec.options)}"
    return None


def _check_multi_choice(spec: FieldSpec, value: Any) -> str | None:
    if not isinstance(value, list) or not value:
        return "must be a non-empty list"
    if len(set(map(repr, value))) != len(value):
        return "must not repeat options"
    if not all(_matches_option(v, spec.options) for v in value):
        return f"each item must be one of {list(spec.options)}"
    return None


def _check_bool(spec: FieldSpec, value: Any) -> str | None:
    return None if isinstance(value, bool) else "must be True or False"


def _check_text(spec: FieldSpec, value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return "must be non-empty text"
    return None


def _check_number(spec: FieldSpec, value: Any) -> str | None:
    allowed = (int,) if spec.kind == "int" else (int, float)
    if isinstance(value, bool) or not isinstance(value, allowed):
        return f"must be {'an integer' if spec.kind == 'int' else 'a number'}"
    if not math.isfinite(value):
        return "must be finite"
    bounds = spec.bounds
    if "ge" in bounds and not value >= bounds["ge"]:
        return f"must be at least {bounds['ge']}"
    if "gt" in bounds and not value > bounds["gt"]:
        return f"must be greater than {bounds['gt']}"
    if "le" in bounds and not value <= bounds["le"]:
        return f"must be at most {bounds['le']}"
    if "lt" in bounds and not value < bounds["lt"]:
        return f"must be less than {bounds['lt']}"
    return None


_CHECKS = {
    "choice": _check_choice,
    "multi_choice": _check_multi_choice,
    "bool": _check_bool,
    "text": _check_text,
    "int": _check_number,
    "float": _check_number,
}


def parse_schema(
    schema: dict[str, Any], descriptions: dict[str, str]
) -> list[FieldSpec]:
    """Convert a Laurium Schema into FieldSpecs, rejecting unsupported types.

    Raises
    ------
    TypeError
        If any Field has a type that cannot be labelled by a human.
    """
    return [
        _parse_field(name, tp, descriptions.get(name, ""))
        for name, tp in schema.items()
    ]


def _parse_field(name: str, tp: Any, description: str) -> FieldSpec:
    original = tp
    tp, bounds = _strip_annotated(name, tp)
    optional = False
    if typing.get_origin(tp) in (Union, types.UnionType):
        args = typing.get_args(tp)
        non_none = [a for a in args if a is not type(None)]
        if len(non_none) != 1 or len(args) != 2:
            raise _unsupported(name, tp)
        optional = True
        tp, inner_bounds = _strip_annotated(name, non_none[0])
        bounds |= inner_bounds

    kind, options = _kind_of(name, tp)
    if bounds and kind not in ("int", "float"):
        raise _unsupported(name, original)
    return FieldSpec(
        name=name,
        kind=kind,
        description=description,
        options=options,
        optional=optional,
        bounds=bounds,
    )


def _kind_of(name: str, tp: Any) -> tuple[Kind, tuple]:
    if typing.get_origin(tp) is Literal:
        return "choice", _literal_options(name, tp)
    if typing.get_origin(tp) is list:
        (inner,) = typing.get_args(tp) or (Any,)
        inner, bounds = _strip_annotated(name, inner)
        if typing.get_origin(inner) is Literal and not bounds:
            return "multi_choice", _literal_options(name, inner)
        raise _unsupported(name, tp)
    simple: dict[Any, Kind] = {
        bool: "bool",
        str: "text",
        int: "int",
        float: "float",
    }
    if tp in simple:
        return simple[tp], ()
    raise _unsupported(name, tp)


def _literal_options(name: str, tp: Any) -> tuple:
    options = typing.get_args(tp)
    if not all(isinstance(o, _OPTION_TYPES) for o in options):
        raise _unsupported(name, tp)
    return options


def _strip_annotated(name: str, tp: Any) -> tuple[Any, dict[str, float]]:
    """Remove ``Annotated`` wrappers, collecting any numeric bounds.

    Raises
    ------
    TypeError
        If there is a constraint other than a numeric bound or strictness,
        since the app could not enforce it.
    """
    original = tp
    bounds: dict[str, float] = {}
    while typing.get_origin(tp) is Annotated:
        tp, *metadata = typing.get_args(tp)
        for constraint in _constraints(metadata):
            bound = _BOUNDS.get(type(constraint))
            if bound is not None:
                bounds[bound] = getattr(constraint, bound)
            elif not isinstance(constraint, Strict):
                raise _unsupported(name, original)
    return tp, bounds


def _constraints(metadata: list[Any]) -> typing.Iterator[Any]:
    """Flatten ``Annotated`` metadata into individual constraints."""
    for meta in metadata:
        if meta is None:
            continue
        if isinstance(meta, FieldInfo):
            yield from _constraints(meta.metadata)
        elif isinstance(meta, annotated_types.GroupedMetadata):
            yield from _constraints(list(meta))
        else:
            yield meta


def _unsupported(name: str, tp: Any) -> TypeError:
    return TypeError(
        f"Field {name!r} has unsupported type {tp!r} for human labelling. "
        "Supported types are Literal[...], bool, str, int, float, "
        "list[Literal[...]] and Optional versions of these."
    )
