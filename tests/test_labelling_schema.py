"""Test conversion of Laurium schemas into human labelling fields."""

import json
from typing import Annotated, Literal, Optional

import pytest

from laurium.labelling.schema import (
    FieldSpec,
    field_from_type,
    parse_schema,
    to_schema,
    validate_record,
)


@pytest.mark.parametrize(
    "field_type, kind, options",
    [
        (Literal["pos", "neg"], "choice", ("pos", "neg")),
        (Literal[0, 1], "choice", (0, 1)),
        (list[Literal["a", "b", "c"]], "multi_choice", ("a", "b", "c")),
        (bool, "boolean", ()),
        (str, "text", ()),
        (int, "integer", ()),
        (float, "number", ()),
    ],
)
def test_field_from_type_supported(field_type, kind, options):
    """Each supported type maps to the expected kind and options."""
    spec = field_from_type("f", field_type, "desc")
    assert spec.kind == kind
    assert spec.options == options
    assert spec.required is True
    assert spec.description == "desc"


@pytest.mark.parametrize(
    "field_type, kind",
    [
        (Optional[Literal["a", "b"]], "choice"),
        (Literal["a", "b"] | None, "choice"),
        (list[Literal["a", "b"]] | None, "multi_choice"),
        (Optional[int], "integer"),
        (str | None, "text"),
        (None | bool, "boolean"),
    ],
)
def test_optional_types_are_not_required(field_type, kind):
    """Optional[...] and ``| None`` make a field optional."""
    spec = field_from_type("f", field_type)
    assert spec.kind == kind
    assert spec.required is False


@pytest.mark.parametrize(
    "field_type, required",
    [
        (Annotated[Literal["a", "b"], "meta"], True),
        (Annotated[Optional[int], "meta"], False),
        (Optional[Annotated[float, "meta"]], False),
    ],
)
def test_annotated_types_are_unwrapped(field_type, required):
    """Annotated wrappers are ignored, inside or outside Optional."""
    spec = field_from_type("f", field_type)
    assert spec.required is required
    assert spec.kind in ("choice", "integer", "number")


@pytest.mark.parametrize(
    "field_type",
    [
        dict,
        bytes,
        list,
        list[str],
        list[int],
        int | str,
        Optional[int | str],
        Literal["a"] | int,
    ],
)
def test_unsupported_types_raise(field_type):
    """Types outside the supported set, incl. non-Literal lists, error."""
    with pytest.raises(ValueError):
        field_from_type("f", field_type)


def test_parse_schema_preserves_order_and_descriptions():
    """Fields come back in schema order with their descriptions."""
    fields = parse_schema(
        {"b": bool, "a": Literal["x", "y"]}, descriptions={"a": "pick one"}
    )
    assert [f.name for f in fields] == ["b", "a"]
    assert [f.description for f in fields] == ["", "pick one"]


def test_parse_schema_rejects_empty_and_unknown_descriptions():
    """Empty schemas and descriptions for missing fields error."""
    with pytest.raises(ValueError, match="at least one"):
        parse_schema({})
    with pytest.raises(ValueError, match="not in schema"):
        parse_schema({"a": bool}, descriptions={"b": "oops"})


def test_to_schema_round_trips_through_parse_schema():
    """to_schema gives annotations that parse back to the same fields."""
    schema = {
        "choice": Literal["a", "b"],
        "multi": list[Literal[1, 2]],
        "flag": Optional[bool],
        "note": str | None,
        "count": int,
        "score": float,
    }
    fields = parse_schema(schema)
    assert parse_schema(to_schema(fields)) == fields
    assert to_schema(fields)["choice"] == Literal["a", "b"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "nonsense"},
        {"kind": "choice"},
        {"kind": "multi_choice", "options": ()},
        {"kind": "text", "options": ("a",)},
        {"kind": "choice", "options": (None, "a")},
        {"kind": "choice", "options": (1, "1")},
        {"kind": "choice", "options": ("a", "a")},
    ],
)
def test_fieldspec_rejects_inconsistent_definitions(kwargs):
    """Unknown kinds, missing/extra/ambiguous options are rejected."""
    with pytest.raises(ValueError):
        FieldSpec(name="f", **kwargs)


def test_int_literal_rejects_bool_and_bool_literal_rejects_int():
    """True == 1 in Python, but they are different options."""
    ints = FieldSpec("f", "choice", options=(1, 2))
    assert ints.validate(1) == 1
    with pytest.raises(ValueError):
        ints.validate(True)

    bools = FieldSpec("f", "choice", options=(True, False))
    assert bools.validate(False) is False
    with pytest.raises(ValueError):
        bools.validate(0)


def test_mixed_bool_and_int_options_resolve_to_matching_type():
    """With options True and 1, each value maps to its own option."""
    spec = FieldSpec("f", "choice", options=(True, 1))
    assert spec.validate(1) == 1 and spec.validate(1) is not True
    assert spec.validate(True) is True
    assert spec.decode(spec.encode(1)) == 1
    assert spec.decode(spec.encode(1)) is not True
    assert spec.decode(spec.encode(True)) is True


def test_choice_rejects_text_version_of_int_option():
    """Validation is type-aware: "1" is not the option 1."""
    spec = FieldSpec("f", "choice", options=(0, 1))
    with pytest.raises(ValueError):
        spec.validate("1")


def test_multi_choice_validate_dedupes_and_orders_by_options():
    """Chosen options are returned once each, in declared order."""
    spec = FieldSpec("f", "multi_choice", options=("a", "b", "c"))
    assert spec.validate(("c", "a", "c")) == ["a", "c"]
    with pytest.raises(ValueError):
        spec.validate("a")
    with pytest.raises(ValueError):
        spec.validate(["a", "z"])


def test_multi_choice_rejects_bool_for_int_options():
    """Type-aware matching also applies inside multi_choice lists."""
    spec = FieldSpec("f", "multi_choice", options=(0, 1))
    with pytest.raises(ValueError):
        spec.validate([True])

    mixed = FieldSpec("f", "multi_choice", options=(1, True))
    assert mixed.validate([True]) == [True]
    assert mixed.validate([True])[0] is True
    assert mixed.validate([True, 1]) == [1, True]


@pytest.mark.parametrize("empty", [None, "", float("nan")])
def test_empty_values_required_vs_optional(empty):
    """Empty values error when required, and become None otherwise."""
    required = FieldSpec("f", "text")
    optional = FieldSpec("f", "text", required=False)
    with pytest.raises(ValueError, match="required"):
        required.validate(empty)
    assert optional.validate(empty) is None


@pytest.mark.parametrize(
    "kind, value, expected",
    [
        ("boolean", True, True),
        ("text", "hello", "hello"),
        ("integer", 3, 3),
        ("integer", 3.0, 3),
        ("number", 2, 2.0),
        ("number", 0.5, 0.5),
    ],
)
def test_scalar_validate_accepts(kind, value, expected):
    """Valid scalar values are returned, lightly normalised."""
    result = FieldSpec("f", kind).validate(value)
    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    "kind, value",
    [
        ("boolean", 1),
        ("boolean", "true"),
        ("text", 5),
        ("integer", True),
        ("integer", 2.5),
        ("integer", "3"),
        ("number", False),
        ("number", "1.5"),
    ],
)
def test_scalar_validate_rejects(kind, value):
    """Wrongly typed scalar values are rejected (bools aren't numbers)."""
    with pytest.raises(ValueError):
        FieldSpec("f", kind).validate(value)


@pytest.mark.parametrize(
    "spec, value",
    [
        (FieldSpec("f", "choice", options=("a", "b")), "b"),
        (FieldSpec("f", "choice", options=(0, 1)), 0),
        (FieldSpec("f", "choice", options=(0.5, 1.5)), 1.5),
        (FieldSpec("f", "choice", options=(True, False)), False),
        (FieldSpec("f", "multi_choice", options=("x", "y", "z")), ["x", "z"]),
        (FieldSpec("f", "multi_choice", options=(1, 2, 3)), [2, 3]),
        (FieldSpec("f", "boolean"), True),
        (FieldSpec("f", "boolean"), False),
        (FieldSpec("f", "text"), 'quote " comma, newline\n'),
        (FieldSpec("f", "integer"), -42),
        (FieldSpec("f", "number"), 0.1),
        (FieldSpec("f", "text", required=False), None),
        (FieldSpec("f", "multi_choice", options=("a",), required=False), None),
    ],
)
def test_encode_decode_round_trip(spec, value):
    """Encoding to text and decoding gives back the same typed value."""
    encoded = spec.encode(value)
    assert isinstance(encoded, str)
    decoded = spec.decode(encoded)
    assert decoded == value
    if isinstance(value, list):
        assert [type(v) for v in decoded] == [type(v) for v in value]
    else:
        assert type(decoded) is type(value)


def test_multi_choice_encodes_as_json_list_of_text():
    """multi_choice values are stored as a JSON list of strings."""
    spec = FieldSpec("f", "multi_choice", options=(1, 2))
    assert json.loads(spec.encode([1, 2])) == ["1", "2"]


@pytest.mark.parametrize("raw", ["TRUE", "yes", "1", " y "])
def test_boolean_decode_accepts_common_true_strings(raw):
    """Booleans decode case-insensitively from common spellings."""
    assert FieldSpec("f", "boolean").decode(raw) is True


@pytest.mark.parametrize(
    "spec, raw",
    [
        (FieldSpec("f", "choice", options=("a", "b")), "c"),
        (FieldSpec("f", "multi_choice", options=("a", "b")), '["a", "c"]'),
        (FieldSpec("f", "boolean"), "maybe"),
        (FieldSpec("f", "integer"), "abc"),
    ],
)
def test_decode_rejects_invalid_text(spec, raw):
    """Text that isn't a valid stored value can't be decoded."""
    with pytest.raises(ValueError):
        spec.decode(raw)


def test_decode_empty_cell_is_none():
    """Empty cells (and NaN from pandas) decode to None."""
    spec = FieldSpec("f", "integer", required=False)
    assert spec.decode("") is None
    assert spec.decode(float("nan")) is None


def test_empty_list_is_a_valid_multi_choice_answer():
    """Choosing no options is an answer, distinct from a missing value."""
    spec = FieldSpec("f", "multi_choice", options=("a", "b"))
    assert spec.validate([]) == []
    assert spec.encode([]) == "[]"
    assert spec.decode(spec.encode([])) == []
    assert spec.decode("") is None


@pytest.mark.parametrize("value", [2**53 + 1, -(10**30) - 1])
def test_large_integer_round_trip(value):
    """Large integers survive encode/decode without losing precision."""
    spec = FieldSpec("f", "integer")
    assert spec.decode(spec.encode(spec.validate(value))) == value


def test_integer_decode_accepts_whole_floats_only():
    """Integer cells like "3.0" decode, but "2.5" doesn't."""
    spec = FieldSpec("f", "integer")
    assert spec.decode("3.0") == 3
    with pytest.raises(ValueError):
        spec.decode("2.5")


@pytest.mark.parametrize(
    "spec",
    [
        FieldSpec("a", "choice", "Pick", options=(0, 1)),
        FieldSpec("b", "multi_choice", options=("x", "y"), required=False),
        FieldSpec("c", "choice", options=(True, False)),
        FieldSpec("d", "number", "How much"),
    ],
)
def test_to_dict_from_dict_round_trip_through_json(spec):
    """Specs survive conversion to JSON and back, keeping option types."""
    restored = FieldSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert restored == spec
    assert [type(o) for o in restored.options] == [
        type(o) for o in spec.options
    ]


def test_from_dict_defaults():
    """Optional keys default sensibly."""
    spec = FieldSpec.from_dict({"name": "n", "kind": "text"})
    assert spec == FieldSpec("n", "text")


def test_validate_record_cleans_values_and_fills_missing_optional():
    """Valid records are normalised; missing optional fields become None."""
    fields = parse_schema(
        {"label": Literal[0, 1], "score": float, "note": Optional[str]}
    )
    assert validate_record(fields, {"label": 1, "score": 3}) == {
        "label": 1,
        "score": 3.0,
        "note": None,
    }


def test_validate_record_collects_every_error():
    """All invalid fields are reported together, not just the first."""
    fields = parse_schema(
        {"label": Literal[0, 1], "flag": bool, "count": int, "note": str}
    )
    with pytest.raises(ValueError) as excinfo:
        validate_record(fields, {"label": True, "flag": "yes", "note": "ok"})
    message = str(excinfo.value)
    assert "'label'" in message
    assert "'flag'" in message
    assert "'count'" in message
    assert "'note'" not in message


def test_validate_record_rejects_unknown_fields():
    """Values for fields not in the schema are an error."""
    fields = parse_schema({"a": bool})
    with pytest.raises(ValueError, match="Unknown fields"):
        validate_record(fields, {"a": True, "b": 1})


def test_annotation_optional_includes_none():
    """Optional fields have ``| None`` annotations."""
    spec = FieldSpec("f", "number", required=False)
    assert spec.annotation == float | None
