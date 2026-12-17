"""Tests for converting Laurium schemas into labellable fields."""

from typing import Literal, Optional

import pytest
from pydantic import BaseModel

from laurium.labelling import LabellingError
from laurium.labelling.schema import (
    FieldSpec,
    build_label_model,
    fields_from_json,
    fields_to_json,
    schema_hash,
    schema_to_fields,
    validate_values,
)


def test_schema_to_fields_kinds_and_typed_values():
    """Each supported Python type maps to the right field kind."""
    schema = {
        "label": Literal[0, 1],
        "tone": Literal["pos", "neg"],
        "note": str,
        "count": int,
        "score": float,
        "ok": bool,
    }
    fields = schema_to_fields(schema, {"label": "Binary label"})

    assert [f.name for f in fields] == list(schema)
    assert [f.kind for f in fields] == [
        "choice",
        "choice",
        "text",
        "integer",
        "number",
        "boolean",
    ]
    assert fields[0].allowed_values == (0, 1)
    assert all(isinstance(v, int) for v in fields[0].allowed_values)
    assert fields[1].allowed_values == ("pos", "neg")
    assert fields[2].allowed_values is None
    assert fields[0].description == "Binary label"
    assert fields[1].description == ""


def test_schema_to_fields_without_descriptions(sentiment_schema):
    """Descriptions are optional."""
    (field,) = schema_to_fields(sentiment_schema)
    assert field == FieldSpec("ai_label", "choice", (0, 1), "")


@pytest.mark.parametrize(
    "bad_type",
    [list[str], Optional[str], str | None, dict, type("M", (BaseModel,), {})],
)
def test_schema_to_fields_rejects_unsupported_types(bad_type):
    """Lists, optionals and nested models are rejected with the field name."""
    with pytest.raises(LabellingError, match="'field'.*unsupported"):
        schema_to_fields({"field": bad_type})


def test_schema_to_fields_rejects_empty_schema():
    """An empty schema has nothing to label."""
    with pytest.raises(LabellingError, match="at least one field"):
        schema_to_fields({})


@pytest.mark.parametrize("name", ["record_id", "text", "status", "comment"])
def test_schema_to_fields_rejects_reserved_names(name):
    """Field names may not collide with output columns."""
    with pytest.raises(LabellingError, match="reserved"):
        schema_to_fields({name: str})


def test_schema_to_fields_rejects_non_scalar_literal():
    """Literal values must be str, int, float or bool."""
    with pytest.raises(LabellingError, match="unsupported"):
        schema_to_fields({"field": Literal[None, 1]})


def test_schema_hash_is_stable_and_sensitive(feedback_schema):
    """Same schema gives the same hash; changed values change it."""
    a = schema_to_fields(feedback_schema)
    b = schema_to_fields(dict(feedback_schema))
    assert schema_hash(a) == schema_hash(b)
    assert len(schema_hash(a)) == 64

    changed = dict(feedback_schema, urgency=Literal[1, 2, 3])
    assert schema_hash(schema_to_fields(changed)) != schema_hash(a)


def test_fields_json_round_trip(feedback_schema, feedback_descriptions):
    """Fields survive JSON serialisation with typed values intact."""
    fields = schema_to_fields(feedback_schema, feedback_descriptions)
    restored = fields_from_json(fields_to_json(fields))
    assert restored == fields
    assert restored[1].allowed_values == (1, 2, 3, 4, 5)


def test_build_label_model(sentiment_schema):
    """The validation model has one required field per FieldSpec."""
    model = build_label_model(schema_to_fields(sentiment_schema))
    assert set(model.model_fields) == {"ai_label"}
    assert model.model_fields["ai_label"].is_required()


def test_validate_values_accepts_valid(feedback_schema):
    """Valid values pass and keep their types."""
    fields = schema_to_fields(feedback_schema)
    values = {
        "sentiment": "negative",
        "urgency": 5,
        "department": "IT",
        "action_required": "yes",
    }
    assert validate_values(fields, values) == values


@pytest.mark.parametrize(
    "values, bad",
    [
        ({"ai_label": 2}, "ai_label"),
        ({"ai_label": "1"}, "ai_label"),
        ({"ai_label": True}, "ai_label"),
        ({"ai_label": 1.0}, "ai_label"),
        ({}, "ai_label"),
        ({"ai_label": 1, "extra": 1}, "extra"),
    ],
)
def test_validate_values_rejects_invalid(sentiment_schema, values, bad):
    """Out-of-set, wrongly typed, missing and unknown fields are named."""
    fields = schema_to_fields(sentiment_schema)
    with pytest.raises(LabellingError, match=bad):
        validate_values(fields, values)


def test_validate_values_numeric_and_bool_kinds():
    """Integer, number and boolean fields are strictly typed."""
    fields = schema_to_fields({"n": int, "x": float, "b": bool})
    assert validate_values(fields, {"n": 2, "x": 1.5, "b": False}) == {
        "n": 2,
        "x": 1.5,
        "b": False,
    }
    coerced = validate_values(fields, {"n": 2, "x": 1, "b": True})
    assert isinstance(coerced["x"], float)
    with pytest.raises(LabellingError, match="b"):
        validate_values(fields, {"n": 2, "x": 1.5, "b": 1})
