"""Field specifications for human labelling.

A field specification ("spec") is a JSON-safe description of one field in a
Laurium schema. Specs let a labelling project save its schema to a file and
build the labelling form again later.
"""

import typing
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model

FieldKind = Literal["literal", "bool", "str", "int", "float"]
LiteralValue = bool | int | float | str

RESERVED_COLUMNS = (
    "id",
    "labeller",
    "skipped",
    "note",
    "labelled_at",
    "n_labels",
)
CATEGORICAL_KINDS = ("literal", "bool")

_SIMPLE_TYPES: dict[type, FieldKind] = {
    bool: "bool",
    str: "str",
    int: "int",
    float: "float",
}
_KIND_TO_TYPE: dict[str, type] = {
    kind: python_type for python_type, kind in _SIMPLE_TYPES.items()
}


class FieldSpec(BaseModel):
    """JSON-safe description of one schema field.

    Attributes
    ----------
    name : str
        The field name.
    kind : FieldKind
        The field type: "literal", "bool", "str", "int" or "float".
    values : list of bool, int, float or str, optional
        The allowed values. Only used when `kind` is "literal".
    description : str
        Text that explains the field to the labeller.
    """

    name: str
    kind: FieldKind
    values: list[LiteralValue] | None = None
    description: str = ""


def _field_to_spec(name: str, field_type: Any, description: str) -> FieldSpec:
    """Convert one schema entry to a FieldSpec.

    Raises
    ------
    TypeError
        If the type is not supported.
    """
    if typing.get_origin(field_type) is Literal:
        values = list(typing.get_args(field_type))
        if not values or not all(
            isinstance(value, LiteralValue) for value in values
        ):
            raise TypeError(
                f"Unsupported type for field '{name}': {field_type!r}. "
                "Literal values must be str, int, float or bool, "
                "and there must be at least one value."
            )
        if len({type(value) for value in values}) > 1:
            raise TypeError(
                f"Unsupported type for field '{name}': {field_type!r}. "
                "All Literal values must have the same type."
            )
        return FieldSpec(
            name=name, kind="literal", values=values, description=description
        )
    if field_type in _SIMPLE_TYPES:
        return FieldSpec(
            name=name, kind=_SIMPLE_TYPES[field_type], description=description
        )
    raise TypeError(
        f"Unsupported type for field '{name}': {field_type!r}. "
        "Use Literal[...], bool, str, int or float."
    )


def schema_to_specs(
    schema: dict[str, Any], descriptions: dict[str, str]
) -> list[FieldSpec]:
    """Convert a Laurium schema to a list of field specs.

    Parameters
    ----------
    schema : dict[str, Any]
        Maps field names to types. Supported types are ``Literal[...]``,
        ``bool``, ``str``, ``int`` and ``float``.
    descriptions : dict[str, str]
        Maps field names to descriptions. Fields without a description get
        an empty description.

    Returns
    -------
    list[FieldSpec]
        One spec per field, in schema order.

    Raises
    ------
    ValueError
        If the schema is empty, uses a reserved field name, or if a
        description is given for a field that is not in the schema.
    TypeError
        If a field type is not supported.
    """
    if not schema:
        raise ValueError("The schema must have at least one field.")
    reserved = [name for name in schema if name in RESERVED_COLUMNS]
    if reserved:
        raise ValueError(
            f"Field names {reserved} are reserved. "
            f"Do not use these names: {list(RESERVED_COLUMNS)}."
        )
    unknown = [name for name in descriptions if name not in schema]
    if unknown:
        raise ValueError(
            f"Descriptions were given for fields not in the schema: {unknown}."
        )
    return [
        _field_to_spec(name, field_type, descriptions.get(name, ""))
        for name, field_type in schema.items()
    ]


def spec_to_type(spec: FieldSpec) -> Any:
    """Return the Python type for a field spec.

    Parameters
    ----------
    spec : FieldSpec
        The field spec.

    Returns
    -------
    Any
        ``Literal[...]`` for literal fields, otherwise the simple type.
    """
    if spec.kind == "literal":
        return Literal[tuple(spec.values or ())]  # type: ignore[valid-type]
    return _KIND_TO_TYPE[spec.kind]


def specs_to_schema(specs: list[FieldSpec]) -> dict[str, Any]:
    """Convert field specs back to a Laurium schema.

    Parameters
    ----------
    specs : list[FieldSpec]
        The field specs.

    Returns
    -------
    dict[str, Any]
        Maps field names to types.
    """
    return {spec.name: spec_to_type(spec) for spec in specs}


def label_model(specs: list[FieldSpec]) -> type[BaseModel]:
    """Build a Pydantic model that checks one label row.

    Parameters
    ----------
    specs : list[FieldSpec]
        The field specs.

    Returns
    -------
    type[BaseModel]
        A model with one required field per spec. Extra fields are not
        allowed.
    """
    field_definitions: dict[str, Any] = {
        spec.name: (
            spec_to_type(spec),
            Field(..., description=spec.description),
        )
        for spec in specs
    }
    return create_model(
        "HumanLabel",
        __config__=ConfigDict(extra="forbid", strict=True),
        **field_definitions,
    )


def validate_label(
    specs: list[FieldSpec], values: dict[str, Any]
) -> dict[str, Any]:
    """Check one label row against the field specs.

    Parameters
    ----------
    specs : list[FieldSpec]
        The field specs.
    values : dict[str, Any]
        Maps field names to the values the labeller chose.

    Returns
    -------
    dict[str, Any]
        The checked values.

    Raises
    ------
    ValueError
        If a value is missing, has the wrong type, is not an allowed value,
        or if there is a value for a field that is not in the specs.
    """
    return label_model(specs).model_validate(values).model_dump()
