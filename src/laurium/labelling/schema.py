"""Convert Laurium extraction schemas into human labelling form fields."""

import json
import math
import types
import typing
from dataclasses import dataclass, field
from typing import Any, Literal

FieldKind = Literal[
    "choice", "multi_choice", "boolean", "text", "integer", "number"
]

_NONE_TYPE = type(None)
_TRUE_STRINGS = {"true", "1", "yes", "y"}
_FALSE_STRINGS = {"false", "0", "no", "n"}


@dataclass(frozen=True)
class FieldSpec:
    """Description of a single field to be labelled by a human.

    Parameters
    ----------
    name : str
        Name of the field; used as the column name in label outputs.
    kind : {"choice", "multi_choice", "boolean", "text", "integer", "number"}
        Type of input to present to the labeller.
    description : str, optional
        Guidance shown to the labeller, by default "".
    options : tuple, optional
        Allowed values for "choice" and "multi_choice" fields.
    required : bool, optional
        Whether a value must be supplied, by default True.
    """

    name: str
    kind: FieldKind
    description: str = ""
    options: tuple = field(default_factory=tuple)
    required: bool = True

    def __post_init__(self):
        """Check that the field specification is consistent."""
        if self.kind not in typing.get_args(FieldKind):
            raise ValueError(f"Unknown field kind {self.kind!r}")
        if self.kind in ("choice", "multi_choice"):
            if not self.options:
                raise ValueError(
                    f"Field {self.name!r} of kind {self.kind!r} needs options"
                )
            for option in self.options:
                if not isinstance(option, (str, int, float, bool)):
                    raise ValueError(
                        f"Option {option!r} for field {self.name!r} must be "
                        "a str, int, float or bool"
                    )
            if len({str(o) for o in self.options}) != len(self.options):
                raise ValueError(
                    f"Options for field {self.name!r} must be distinct when "
                    "converted to text"
                )
        elif self.options:
            raise ValueError(
                f"Field {self.name!r} of kind {self.kind!r} can't have options"
            )

    @property
    def annotation(self) -> Any:
        """Python type equivalent to this field, as used in Laurium schemas."""
        base: Any
        if self.kind == "choice":
            base = Literal[self.options]  # type: ignore[valid-type]
        elif self.kind == "multi_choice":
            base = list[Literal[self.options]]  # type: ignore[valid-type]
        else:
            base = {
                "boolean": bool,
                "text": str,
                "integer": int,
                "number": float,
            }[self.kind]
        return base if self.required else base | None

    def to_dict(self) -> dict[str, Any]:
        """Convert to a JSON-serialisable dictionary."""
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "options": list(self.options),
            "required": self.required,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FieldSpec":
        """Create a FieldSpec from the output of `to_dict`."""
        return cls(
            name=data["name"],
            kind=data["kind"],
            description=data.get("description", ""),
            options=tuple(data.get("options", ())),
            required=data.get("required", True),
        )

    def _option_index(self, value: Any) -> int:
        """Return the index of the declared option equal to value.

        Matching is type-aware, so ``True`` does not match an option of 1.
        """
        for i, option in enumerate(self.options):
            if option == value and isinstance(option, bool) == isinstance(
                value, bool
            ):
                return i
        raise ValueError(
            f"{value!r} is not one of {list(self.options)} for {self.name!r}"
        )

    def validate(self, value: Any) -> Any:
        """Validate (and lightly normalise) a value for this field.

        Parameters
        ----------
        value : Any
            Value supplied by a labeller.

        Returns
        -------
        Any
            The validated value. Empty values are returned as None.

        Raises
        ------
        ValueError
            If the value is missing for a required field or is not allowed.
        """
        if _is_empty(value):
            if self.required:
                raise ValueError(f"A value is required for {self.name!r}")
            return None

        if self.kind == "choice":
            return self.options[self._option_index(value)]
        if self.kind == "multi_choice":
            if isinstance(value, str) or not isinstance(
                value, (list, tuple, set)
            ):
                raise ValueError(f"{self.name!r} expects a list of options")
            chosen = {self._option_index(v) for v in value}
            # Keep a stable order matching the declared options
            return [self.options[i] for i in sorted(chosen)]
        if self.kind == "boolean":
            if not isinstance(value, bool):
                raise ValueError(f"{self.name!r} expects True or False")
            return value
        if self.kind == "text":
            if not isinstance(value, str):
                raise ValueError(f"{self.name!r} expects text")
            return value
        if self.kind == "integer":
            if isinstance(value, bool) or not (
                isinstance(value, int)
                or (isinstance(value, float) and value.is_integer())
            ):
                raise ValueError(f"{self.name!r} expects a whole number")
            return int(value)
        # number
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{self.name!r} expects a number")
        return float(value)

    def encode(self, value: Any) -> str:
        """Encode a validated value as text for storage in a CSV cell."""
        if _is_empty(value):
            return ""
        if self.kind == "multi_choice":
            return json.dumps([str(v) for v in value])
        return str(value)

    def decode(self, raw: Any) -> Any:
        """Decode a CSV cell produced by `encode` back into a Python value.

        Parameters
        ----------
        raw : Any
            Text read from storage.

        Returns
        -------
        Any
            The decoded value, or None for empty cells.

        Raises
        ------
        ValueError
            If the text cannot be decoded for this field.
        """
        if _is_empty(raw):
            return None
        raw = str(raw)
        if self.kind in ("choice", "multi_choice"):
            lookup = {str(option): option for option in self.options}
            values = json.loads(raw) if self.kind == "multi_choice" else [raw]
            missing = [v for v in values if str(v) not in lookup]
            if missing:
                raise ValueError(f"{missing!r} not valid for {self.name!r}")
            decoded = [lookup[str(v)] for v in values]
            return decoded if self.kind == "multi_choice" else decoded[0]
        if self.kind == "boolean":
            lowered = raw.strip().lower()
            if lowered in _TRUE_STRINGS:
                return True
            if lowered in _FALSE_STRINGS:
                return False
            raise ValueError(f"{raw!r} is not a valid boolean")
        if self.kind == "integer":
            try:
                return int(raw)
            except ValueError:
                number = float(raw)
                if not number.is_integer():
                    raise
                return int(number)
        if self.kind == "number":
            return float(raw)
        return raw


def _is_empty(value: Any) -> bool:
    # An empty list is a real multi_choice answer ("none apply"), not missing
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, str) and value == "":
        return True
    return False


def _unwrap_annotated(field_type: Any) -> Any:
    if typing.get_origin(field_type) is typing.Annotated:
        return typing.get_args(field_type)[0]
    return field_type


def _strip_optional(field_type: Any) -> tuple[Any, bool]:
    origin = typing.get_origin(field_type)
    if origin in (typing.Union, types.UnionType):
        all_args = typing.get_args(field_type)
        args = [a for a in all_args if a is not _NONE_TYPE]
        if len(args) == 1 and len(all_args) == 2:
            return args[0], False
        raise ValueError(
            f"Union types other than Optional are not supported: {field_type}"
        )
    return field_type, True


def field_from_type(
    name: str, field_type: Any, description: str = ""
) -> FieldSpec:
    """Create a FieldSpec from a type annotation used in a Laurium schema.

    Parameters
    ----------
    name : str
        Field name.
    field_type : Any
        One of ``Literal[...]``, ``bool``, ``list[Literal[...]]``, ``str``,
        ``int`` or ``float``, optionally wrapped in ``Optional`` / ``| None``
        (making the field optional) or ``Annotated``.
    description : str, optional
        Field description, by default "".

    Returns
    -------
    FieldSpec
        The corresponding field specification.

    Raises
    ------
    ValueError
        If the type is not supported.
    """
    field_type, required = _strip_optional(_unwrap_annotated(field_type))
    field_type = _unwrap_annotated(field_type)

    origin = typing.get_origin(field_type)
    kind: FieldKind
    options: tuple = ()
    if origin is Literal:
        kind, options = "choice", typing.get_args(field_type)
    elif origin is list:
        item_type = (typing.get_args(field_type) or (None,))[0]
        if typing.get_origin(item_type) is not Literal:
            raise ValueError(
                f"Field {name!r}: lists must be of Literal values, e.g. "
                "list[Literal['a', 'b']]"
            )
        kind, options = "multi_choice", typing.get_args(item_type)
    elif field_type is bool:
        kind = "boolean"
    elif field_type is str:
        kind = "text"
    elif field_type is int:
        kind = "integer"
    elif field_type is float:
        kind = "number"
    else:
        raise ValueError(
            f"Field {name!r} has unsupported type {field_type!r}; use "
            "Literal, bool, list[Literal], str, int or float"
        )
    return FieldSpec(
        name=name,
        kind=kind,
        description=description,
        options=options,
        required=required,
    )


def parse_schema(
    schema: dict[str, Any], descriptions: dict[str, str] | None = None
) -> list[FieldSpec]:
    """Convert a Laurium schema into a list of labelling fields.

    Parameters
    ----------
    schema : dict[str, Any]
        Mapping of field names to types, as used with
        `laurium.decoder_models.prompts.create_prompt`.
    descriptions : dict[str, str], optional
        Mapping of field names to descriptions shown to labellers.

    Returns
    -------
    list[FieldSpec]
        One field per schema entry, in the same order.

    Raises
    ------
    ValueError
        If the schema is empty, contains an unsupported type, or descriptions
        refer to fields that are not in the schema.

    Examples
    --------
    >>> from typing import Literal
    >>> fields = parse_schema({"sentiment": Literal["positive", "negative"]})
    >>> fields[0].kind, fields[0].options
    ('choice', ('positive', 'negative'))
    """
    if not schema:
        raise ValueError("Schema must contain at least one field")
    descriptions = descriptions or {}
    unknown = set(descriptions) - set(schema)
    if unknown:
        raise ValueError(
            f"Descriptions given for fields not in schema: {sorted(unknown)}"
        )
    return [
        field_from_type(name, field_type, descriptions.get(name, ""))
        for name, field_type in schema.items()
    ]


def to_schema(fields: list[FieldSpec]) -> dict[str, Any]:
    """Convert labelling fields back into a Laurium schema dictionary.

    Parameters
    ----------
    fields : list[FieldSpec]
        Labelling fields, e.g. from `parse_schema`.

    Returns
    -------
    dict[str, Any]
        Mapping of field names to type annotations.
    """
    return {f.name: f.annotation for f in fields}


def validate_record(
    fields: list[FieldSpec], record: dict[str, Any]
) -> dict[str, Any]:
    """Validate a labeller's values for every field.

    Parameters
    ----------
    fields : list[FieldSpec]
        The fields being labelled.
    record : dict[str, Any]
        Mapping of field names to values.

    Returns
    -------
    dict[str, Any]
        Validated values for every field.

    Raises
    ------
    ValueError
        If any value is invalid; the message lists every problem.
    """
    unknown = set(record) - {f.name for f in fields}
    if unknown:
        raise ValueError(f"Unknown fields: {sorted(unknown)}")
    cleaned, errors = {}, []
    for f in fields:
        try:
            cleaned[f.name] = f.validate(record.get(f.name))
        except ValueError as e:
            errors.append(str(e))
    if errors:
        raise ValueError("; ".join(errors))
    return cleaned
