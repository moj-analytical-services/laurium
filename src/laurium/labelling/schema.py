"""Convert Laurium schemas into labellable fields and validate labels.

A Laurium schema is the ``dict[str, type]`` used by
:func:`laurium.decoder_models.prompts.create_prompt` and
:func:`laurium.decoder_models.pydantic_models.make_dynamic_example_model`.
Here it becomes an ordered list of :class:`FieldSpec` objects that can be
stored as JSON, shown to labellers and used to validate their answers.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal, get_args, get_origin

from pydantic import BaseModel, ValidationError

from laurium.decoder_models.pydantic_models import make_dynamic_example_model
from laurium.labelling import LabellingError

FieldKind = Literal["choice", "text", "integer", "number", "boolean"]

RESERVED_NAMES = frozenset(
    {
        "record_id",
        "text",
        "labeller_id",
        "status",
        "comment",
        "saved_at",
        "schema_hash",
    }
)

_SCALAR_KINDS: dict[type, FieldKind] = {
    str: "text",
    int: "integer",
    float: "number",
    bool: "boolean",
}
_KIND_TYPES: dict[str, type] = {v: k for k, v in _SCALAR_KINDS.items()}
_CHOICE_VALUE_TYPES = (str, int, float, bool)


@dataclass(frozen=True)
class FieldSpec:
    """One labellable field.

    Parameters
    ----------
    name : str
        Field name, as in the Laurium schema.
    kind : {"choice", "text", "integer", "number", "boolean"}
        How the field is answered.
    allowed_values : tuple or None
        Allowed values for ``choice`` fields, keeping their original types;
        ``None`` for other kinds.
    description : str
        Guidance shown to labellers.
    """

    name: str
    kind: FieldKind
    allowed_values: tuple[str | int | float | bool, ...] | None = None
    description: str = ""

    def python_type(self) -> Any:
        """Return the Python type used to validate values of this field.

        Returns
        -------
        type
            ``Literal[...]`` for choice fields, otherwise the scalar type.
        """
        if self.kind == "choice":
            return Literal[self.allowed_values]  # type: ignore[valid-type]
        return _KIND_TYPES[self.kind]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable representation.

        Returns
        -------
        dict
            Keys ``name``, ``kind``, ``allowed_values`` and ``description``.
        """
        return {
            "name": self.name,
            "kind": self.kind,
            "allowed_values": (
                None
                if self.allowed_values is None
                else list(self.allowed_values)
            ),
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FieldSpec":
        """Build a FieldSpec from :meth:`to_dict` output.

        Parameters
        ----------
        data : dict
            Serialised field.

        Returns
        -------
        FieldSpec
            The restored field.
        """
        allowed = data.get("allowed_values")
        return cls(
            name=data["name"],
            kind=data["kind"],
            allowed_values=None if allowed is None else tuple(allowed),
            description=data.get("description", ""),
        )


def _field_kind(name: str, dtype: Any) -> tuple[FieldKind, tuple | None]:
    if get_origin(dtype) is Literal:
        values = get_args(dtype)
        if values and all(
            type(v) in _CHOICE_VALUE_TYPES for v in values
        ):  # exact types: rejects None and enum members
            return "choice", tuple(values)
    elif isinstance(dtype, type) and dtype in _SCALAR_KINDS:
        return _SCALAR_KINDS[dtype], None
    raise LabellingError(
        f"Field '{name}' has unsupported type {dtype!r}. Supported types "
        "are Literal[...] of str/int/float/bool values, str, int, float "
        "and bool; lists, optional fields and nested models are not "
        "supported."
    )


def schema_to_fields(
    schema: dict[str, Any], descriptions: dict[str, str] | None = None
) -> list[FieldSpec]:
    """Convert a Laurium schema into an ordered list of fields.

    Parameters
    ----------
    schema : dict[str, type]
        Field names mapped to types, e.g. ``{"label": Literal[0, 1]}``.
    descriptions : dict[str, str], optional
        Field names mapped to guidance for labellers.

    Returns
    -------
    list[FieldSpec]
        Fields in schema order.

    Raises
    ------
    LabellingError
        If the schema is empty, uses a reserved field name or contains an
        unsupported type.
    """
    if not isinstance(schema, dict) or not schema:
        raise LabellingError("The schema must contain at least one field.")
    descriptions = descriptions or {}
    fields = []
    for name, dtype in schema.items():
        if not isinstance(name, str) or not name.strip():
            raise LabellingError("Schema field names must be non-empty text.")
        if name in RESERVED_NAMES:
            raise LabellingError(
                f"Field name '{name}' is reserved; rename it. Reserved "
                f"names: {', '.join(sorted(RESERVED_NAMES))}."
            )
        kind, allowed = _field_kind(name, dtype)
        fields.append(
            FieldSpec(name, kind, allowed, descriptions.get(name, ""))
        )
    return fields


def fields_to_json(fields: list[FieldSpec]) -> list[dict[str, Any]]:
    """Serialise fields to JSON-compatible dictionaries.

    Parameters
    ----------
    fields : list[FieldSpec]
        Fields to serialise.

    Returns
    -------
    list[dict]
        One dictionary per field, in order.
    """
    return [f.to_dict() for f in fields]


def fields_from_json(data: list[dict[str, Any]]) -> list[FieldSpec]:
    """Restore fields serialised with :func:`fields_to_json`.

    Parameters
    ----------
    data : list[dict]
        Serialised fields.

    Returns
    -------
    list[FieldSpec]
        Restored fields, in order.
    """
    return [FieldSpec.from_dict(d) for d in data]


def canonical_json(obj: Any) -> str:
    """Serialise an object to deterministic JSON.

    Parameters
    ----------
    obj : Any
        JSON-compatible object.

    Returns
    -------
    str
        JSON with sorted keys and no insignificant whitespace.
    """
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def schema_hash(fields: list[FieldSpec]) -> str:
    """Return a SHA-256 hash identifying a labelling schema.

    Parameters
    ----------
    fields : list[FieldSpec]
        Fields to hash.

    Returns
    -------
    str
        Hex digest of the canonical JSON form of the fields.
    """
    payload = canonical_json(fields_to_json(fields)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_label_model(fields: list[FieldSpec]) -> type[BaseModel]:
    """Build the Pydantic model used to validate one label.

    Reuses :func:`make_dynamic_example_model`, so human labels follow the
    same model as LLM output for the same schema.

    Parameters
    ----------
    fields : list[FieldSpec]
        Fields to validate.

    Returns
    -------
    type[BaseModel]
        Model with one required field per FieldSpec.
    """
    return make_dynamic_example_model(
        schema={f.name: f.python_type() for f in fields},
        descriptions={f.name: f.description for f in fields},
        model_name="HumanLabel",
        docstring="Schema for validating a human label",
    )


def validate_values(
    fields: list[FieldSpec], values: dict[str, Any]
) -> dict[str, Any]:
    """Validate a labeller's answers against the fields.

    Parameters
    ----------
    fields : list[FieldSpec]
        Fields that must all be answered.
    values : dict
        Field name mapped to the chosen value.

    Returns
    -------
    dict
        The validated values, in field order.

    Raises
    ------
    LabellingError
        Naming every missing, invalid or unknown field.
    """
    names = [f.name for f in fields]
    unknown = [k for k in values if k not in names]
    if unknown:
        raise LabellingError(f"Unknown field(s): {', '.join(unknown)}.")
    missing = [n for n in names if values.get(n) is None]
    model = build_label_model(fields)
    invalid: list[str] = []
    try:
        model.model_validate(values, strict=True)
    except ValidationError as exc:
        invalid = sorted(
            {str(e["loc"][0]) for e in exc.errors() if e["loc"]}
            - set(missing),
            key=names.index,
        )
    for field in fields:
        value = values.get(field.name)
        if (
            field.kind == "choice"
            and value is not None
            and field.name not in invalid
            and not any(
                type(value) is type(a) and value == a
                for a in field.allowed_values or ()
            )
        ):
            # Literal validation treats True == 1 == 1.0; keep exact types.
            invalid.append(field.name)
    invalid.sort(key=names.index)
    problems = []
    if missing:
        problems.append(f"please answer {', '.join(missing)}")
    if invalid:
        problems.append(f"invalid value for {', '.join(invalid)}")
    if problems:
        message = "; ".join(problems)
        raise LabellingError(message[0].upper() + message[1:] + ".")
    return {
        f.name: float(values[f.name]) if f.kind == "number" else values[f.name]
        for f in fields
    }
