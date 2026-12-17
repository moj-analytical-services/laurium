"""Tests for mapping Laurium schemas to labelling fields."""

import json
from typing import Literal

import pytest

from laurium.labelling.errors import (
    LabelValidationError,
    ProjectValidationError,
    UnsupportedFieldTypeError,
)
from laurium.labelling.fields import (
    FieldSpec,
    fields_from_schema,
    schema_from_fields,
    validate_label,
)

MULTI_SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}


@pytest.fixture()
def mixed_fields():
    """Fields covering every supported kind."""
    return fields_from_schema(
        {
            "sentiment": Literal["positive", "negative"],
            "urgency": Literal[1, 2, 3, 4, 5],
            "is_complaint": bool,
            "count": int,
            "notes": str,
        },
        {"sentiment": "Overall tone"},
    )


def test_supported_types_map_to_kinds(mixed_fields):
    """Each supported type maps to the expected kind and options."""
    kinds = {f.name: f.kind for f in mixed_fields}
    assert kinds == {
        "sentiment": "choice",
        "urgency": "choice",
        "is_complaint": "boolean",
        "count": "integer",
        "notes": "text",
    }
    assert mixed_fields[1].options == (1, 2, 3, 4, 5)


def test_missing_description_is_empty(mixed_fields):
    """Fields without descriptions get an empty description."""
    assert mixed_fields[0].description == "Overall tone"
    assert mixed_fields[2].description == ""


@pytest.mark.parametrize("bad_type", [float, list[str], Literal[1.5, 2.5]])
def test_unsupported_type_names_field(bad_type):
    """Unsupported types raise an error naming the field."""
    with pytest.raises(UnsupportedFieldTypeError, match="'score'"):
        fields_from_schema({"score": bad_type})


def test_unknown_description_key_rejected():
    """Descriptions for fields not in the schema are rejected."""
    with pytest.raises(ProjectValidationError, match="typo"):
        fields_from_schema({"a": bool}, {"typo": "x"})


def test_round_trip_keeps_option_types():
    """Serialising and restoring fields keeps option value types."""
    fields = fields_from_schema(MULTI_SCHEMA)
    restored = [
        FieldSpec.from_dict(d)
        for d in json.loads(json.dumps([f.to_dict() for f in fields]))
    ]
    assert restored == fields
    urgency = restored[1].options
    assert urgency == (1, 2, 3, 4, 5)
    assert all(type(v) is int for v in urgency)
    assert restored[3].options == ("yes", "no")
    assert schema_from_fields(restored) == MULTI_SCHEMA


def test_bool_literal_round_trip():
    """Boolean literal options stay booleans, not ints."""
    (field,) = fields_from_schema({"flag": Literal[True, False]})
    restored = FieldSpec.from_dict(json.loads(json.dumps(field.to_dict())))
    assert all(type(v) is bool for v in restored.options)


def test_option_labels_disambiguate_collisions():
    """Options whose string forms collide are labelled with repr."""
    (field,) = fields_from_schema({"x": Literal[1, "1"]})
    assert field.option_labels() == {"1": 1, "'1'": "1"}


def test_validate_complete_label(mixed_fields):
    """A complete label validates and keeps types."""
    values = {
        "sentiment": "negative",
        "urgency": 5,
        "is_complaint": False,
        "count": 0,
        "notes": "",
    }
    assert validate_label(mixed_fields, values) == values


def test_validate_text_may_be_empty(mixed_fields):
    """Unanswered free-text fields are stored as empty strings."""
    values = {
        "sentiment": "positive",
        "urgency": 1,
        "is_complaint": True,
        "count": 3,
        "notes": None,
    }
    assert validate_label(mixed_fields, values)["notes"] == ""


def test_validate_reports_unanswered_fields(mixed_fields):
    """Unanswered non-text fields are reported by name."""
    with pytest.raises(LabelValidationError) as exc_info:
        validate_label(
            mixed_fields, {"sentiment": "positive", "is_complaint": False}
        )
    assert set(exc_info.value.errors) == {"urgency", "count"}


@pytest.mark.parametrize(
    "field,value",
    [
        ("sentiment", "angry"),
        ("urgency", 6),
        ("urgency", "5"),
        ("is_complaint", 1),
        ("count", True),
        ("count", 2.0),
    ],
)
def test_validate_rejects_wrong_values(mixed_fields, field, value):
    """Values outside the schema are rejected without echoing them."""
    values = {
        "sentiment": "positive",
        "urgency": 1,
        "is_complaint": True,
        "count": 3,
        "notes": "",
    }
    values[field] = value
    with pytest.raises(LabelValidationError) as exc_info:
        validate_label(mixed_fields, values)
    assert set(exc_info.value.errors) == {field}
    assert "angry" not in str(exc_info.value)


def test_validate_rejects_unknown_fields(mixed_fields):
    """Values for fields not in the project are rejected."""
    with pytest.raises(LabelValidationError) as exc_info:
        validate_label(mixed_fields, {"other": 1})
    assert "other" in exc_info.value.errors
