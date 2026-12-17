"""Map Laurium output schemas to labelling fields."""

import typing
from dataclasses import dataclass
from typing import Any, Literal

import pydantic

from laurium.decoder_models.pydantic_models import make_dynamic_example_model
from laurium.labelling.errors import (
    LabelValidationError,
    ProjectValidationError,
    UnsupportedFieldTypeError,
)

FieldKind = Literal["choice", "boolean", "integer", "text"]

_OPTION_TYPES: dict[str, type] = {"str": str, "int": int, "bool": bool}


@dataclass(frozen=True)
class FieldSpec:
    """A single field a labeller must answer.

    Parameters
    ----------
    name : str
        The schema field name.
    kind : {"choice", "boolean", "integer", "text"}
        The kind of answer expected.
    description : str
        Guidance shown to the labeller.
    options : tuple
        Allowed values for ``choice`` fields, in schema order.
    """

    name: str
    kind: FieldKind
    description: str = ""
    options: tuple = ()

    @property
    def python_type(self) -> Any:
        """Return the schema type this field was created from."""
        if self.kind == "choice":
            return Literal[self.options]  # type: ignore[valid-type]
        return {"boolean": bool, "integer": int, "text": str}[self.kind]

    def option_labels(self) -> dict[str, Any]:
        """Return display labels mapped to option values.

        Options are labelled with ``str(value)`` unless that would make two
        labels identical, in which case ``repr(value)`` is used.

        Returns
        -------
        dict[str, Any]
            Display label to option value.
        """
        if self.kind == "boolean":
            return {"Yes": True, "No": False}
        labels = [str(v) for v in self.options]
        if len(set(labels)) != len(labels):
            labels = [repr(v) for v in self.options]
        return dict(zip(labels, self.options, strict=True))

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-compatible dictionary.

        Returns
        -------
        dict[str, Any]
            The field definition, with each option tagged by its type.
        """
        return {
            "name": self.name,
            "kind": self.kind,
            "description": self.description,
            "options": [
                {"type": _option_type_name(v), "value": v}
                for v in self.options
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FieldSpec":
        """Restore a field from :meth:`to_dict` output.

        Parameters
        ----------
        data : dict[str, Any]
            A serialised field.

        Returns
        -------
        FieldSpec
            The field, with option values restored to their original types.
        """
        options = tuple(
            _OPTION_TYPES[o["type"]](o["value"]) for o in data["options"]
        )
        return cls(
            name=data["name"],
            kind=data["kind"],
            description=data.get("description", ""),
            options=options,
        )


def _option_type_name(value: Any) -> str:
    # bool must be checked first as it is a subclass of int
    for name in ("bool", "int", "str"):
        if type(value) is _OPTION_TYPES[name]:
            return name
    raise TypeError(f"Unsupported option type {type(value).__name__}")


def _field_from_type(name: str, field_type: Any, description: str):
    if typing.get_origin(field_type) is Literal:
        options = typing.get_args(field_type)
        if options and all(type(v) in (str, int, bool) for v in options):
            return FieldSpec(name, "choice", description, tuple(options))
    elif field_type is bool:
        return FieldSpec(name, "boolean", description)
    elif field_type is int:
        return FieldSpec(name, "integer", description)
    elif field_type is str:
        return FieldSpec(name, "text", description)
    raise UnsupportedFieldTypeError(
        f"Field '{name}' has unsupported type {field_type!r}. Supported "
        "types are Literal[...] of str/int/bool values, bool, int and str."
    )


def fields_from_schema(
    schema: dict[str, Any],
    descriptions: dict[str, str] | None = None,
) -> list[FieldSpec]:
    """Convert a Laurium schema and descriptions into labelling fields.

    Parameters
    ----------
    schema : dict[str, Any]
        Mapping of field name to type, as used by ``create_prompt`` and
        ``make_dynamic_example_model``.
    descriptions : dict[str, str], optional
        Mapping of field name to description. Fields without a description
        get an empty one.

    Returns
    -------
    list[FieldSpec]
        One field per schema entry, in schema order.

    Raises
    ------
    UnsupportedFieldTypeError
        If a field type cannot be labelled.
    ProjectValidationError
        If the schema is empty or descriptions name unknown fields.
    """
    descriptions = descriptions or {}
    if not schema:
        raise ProjectValidationError("The schema must have at least 1 field.")
    unknown = [k for k in descriptions if k not in schema]
    if unknown:
        raise ProjectValidationError(
            f"Descriptions given for fields not in the schema: {unknown}"
        )
    for name in schema:
        if not isinstance(name, str) or not name.isidentifier():
            raise ProjectValidationError(
                f"Field name {name!r} must be a valid Python identifier."
            )
    return [
        _field_from_type(name, field_type, descriptions.get(name, ""))
        for name, field_type in schema.items()
    ]


def schema_from_fields(fields: list[FieldSpec]) -> dict[str, Any]:
    """Rebuild a Laurium schema from labelling fields.

    Parameters
    ----------
    fields : list[FieldSpec]
        Labelling fields.

    Returns
    -------
    dict[str, Any]
        Mapping of field name to type.
    """
    return {f.name: f.python_type for f in fields}


def _label_model(fields: list[FieldSpec]) -> type[pydantic.BaseModel]:
    return make_dynamic_example_model(
        schema=schema_from_fields(fields),
        descriptions={f.name: f.description for f in fields},
        model_name="HumanLabel",
    )


def validate_label(
    fields: list[FieldSpec], values: dict[str, Any]
) -> dict[str, Any]:
    """Validate label values against the fields.

    Every field must be answered, except free-text fields, which default to
    an empty string. Values are checked strictly, so for example ``True`` is
    not accepted for an ``int`` field.

    Parameters
    ----------
    fields : list[FieldSpec]
        Labelling fields.
    values : dict[str, Any]
        Mapping of field name to the labeller's answer (``None`` if
        unanswered).

    Returns
    -------
    dict[str, Any]
        The validated values, in field order.

    Raises
    ------
    LabelValidationError
        Listing each field that needs attention.
    """
    errors: dict[str, str] = {}
    names = {f.name for f in fields}
    for key in values:
        if key not in names:
            errors[key] = "is not a field in this project"

    cleaned: dict[str, Any] = {}
    for field in fields:
        value = values.get(field.name)
        if value is None and field.kind == "text":
            value = ""
        if value is None:
            errors[field.name] = "must be answered"
        cleaned[field.name] = value
    if errors:
        raise LabelValidationError(errors)

    try:
        model = _label_model(fields).model_validate(cleaned, strict=True)
    except pydantic.ValidationError as exc:
        for err in exc.errors(include_input=False, include_url=False):
            name = str(err["loc"][0]) if err["loc"] else "label"
            errors.setdefault(name, _describe_error(fields, name))
        raise LabelValidationError(errors) from None
    return model.model_dump()


def _describe_error(fields: list[FieldSpec], name: str) -> str:
    field = next((f for f in fields if f.name == name), None)
    if field is None:
        return "is invalid"
    if field.kind == "choice":
        return f"must be one of {list(field.options)}"
    return {
        "boolean": "must be yes or no",
        "integer": "must be a whole number",
        "text": "must be text",
    }[field.kind]
