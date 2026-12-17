"""Tests for labelling field specifications."""

from typing import Literal

import pytest

from laurium.labelling import fields
from laurium.labelling.fields import FieldSpec


@pytest.fixture()
def feedback_schema():
    """Return a schema with several field types."""
    return {
        "sentiment": Literal["positive", "negative", "neutral"],
        "urgency": Literal[1, 2, 3, 4, 5],
        "action_required": bool,
        "summary": str,
        "count": int,
        "score": float,
    }


def test_schema_to_specs_kinds_and_values(feedback_schema):
    """Each supported type maps to the expected kind and values."""
    specs = fields.schema_to_specs(
        feedback_schema, {"sentiment": "Customer's emotional tone"}
    )
    by_name = {spec.name: spec for spec in specs}

    assert [spec.name for spec in specs] == list(feedback_schema)
    assert by_name["sentiment"].kind == "literal"
    assert by_name["sentiment"].values == ["positive", "negative", "neutral"]
    assert by_name["sentiment"].description == "Customer's emotional tone"
    assert by_name["urgency"].values == [1, 2, 3, 4, 5]
    assert by_name["action_required"].kind == "bool"
    assert by_name["summary"].kind == "str"
    assert by_name["count"].kind == "int"
    assert by_name["score"].kind == "float"
    assert by_name["summary"].description == ""


def test_specs_round_trip_through_json(feedback_schema):
    """Specs survive JSON and rebuild the original schema."""
    specs = fields.schema_to_specs(feedback_schema, {})
    as_json = [spec.model_dump_json() for spec in specs]
    loaded = [FieldSpec.model_validate_json(text) for text in as_json]

    assert loaded == specs
    assert loaded[1].values == [1, 2, 3, 4, 5]
    assert all(isinstance(v, int) for v in loaded[1].values)
    assert fields.specs_to_schema(loaded) == feedback_schema


@pytest.mark.parametrize(
    "bad_type",
    [
        list[str],
        dict,
        int | None,
        Literal["a", None],
        Literal[()],
        Literal[1, "a"],
        Literal[0, True],
    ],
)
def test_schema_to_specs_rejects_unsupported_types(bad_type):
    """Unsupported types give a clear error."""
    with pytest.raises(TypeError, match="field 'bad'"):
        fields.schema_to_specs({"bad": bad_type}, {})


def test_schema_to_specs_rejects_empty_schema():
    """An empty schema is an error."""
    with pytest.raises(ValueError, match="at least one field"):
        fields.schema_to_specs({}, {})


@pytest.mark.parametrize(
    "name", ["id", "labeller", "skipped", "note", "labelled_at", "n_labels"]
)
def test_schema_to_specs_rejects_reserved_names(name):
    """Field names used by the label files are not allowed."""
    with pytest.raises(ValueError, match="reserved"):
        fields.schema_to_specs({name: str}, {})


def test_schema_to_specs_rejects_unknown_descriptions():
    """Descriptions for fields that are not in the schema are an error."""
    with pytest.raises(ValueError, match="not in the schema"):
        fields.schema_to_specs({"a": str}, {"b": "unknown field"})


def test_validate_label_accepts_good_values(feedback_schema):
    """A valid label row is returned with the schema types."""
    specs = fields.schema_to_specs(feedback_schema, {})
    row = {
        "sentiment": "negative",
        "urgency": 5,
        "action_required": True,
        "summary": "Login crashed",
        "count": 2,
        "score": 0.5,
    }

    assert fields.validate_label(specs, row) == row


@pytest.mark.parametrize(
    "update",
    [
        {"sentiment": "angry"},
        {"urgency": 6},
        {"urgency": "5"},
        {"count": "many"},
    ],
)
def test_validate_label_rejects_bad_values(feedback_schema, update):
    """Values that do not match the schema raise ValueError."""
    specs = fields.schema_to_specs(feedback_schema, {})
    row = {
        "sentiment": "negative",
        "urgency": 5,
        "action_required": True,
        "summary": "Login crashed",
        "count": 2,
        "score": 0.5,
    } | update

    with pytest.raises(ValueError):
        fields.validate_label(specs, row)


def test_validate_label_rejects_missing_and_extra_fields(feedback_schema):
    """Missing and undeclared fields raise ValueError."""
    specs = fields.schema_to_specs({"sentiment": str}, {})

    with pytest.raises(ValueError):
        fields.validate_label(specs, {})
    with pytest.raises(ValueError):
        fields.validate_label(specs, {"sentiment": "x", "other": 1})
