"""Tests for src/laurium/labelling/schema.py."""

from __future__ import annotations

import json
from typing import Literal

import pytest

from laurium.labelling.schema import LabelField, load_fields

SENTIMENT_SCHEMA = {"ai_label": Literal[0, 1]}
SENTIMENT_DESCRIPTIONS = {
    "ai_label": "Sentiment classification (1=positive, 0=negative)"
}
FEEDBACK_SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}


def _field(annotation, name: str = "field") -> LabelField:
    """Load a single field with the given type."""
    return load_fields({name: annotation}, {})[0]


def test_readme_sentiment_schema_loads_literal_field():
    """The README sentiment schema gives one Literal field with its options."""
    fields = load_fields(SENTIMENT_SCHEMA, SENTIMENT_DESCRIPTIONS)

    assert fields == [
        LabelField(
            name="ai_label",
            description=SENTIMENT_DESCRIPTIONS["ai_label"],
            kind="literal",
            options=(0, 1),
        )
    ]


def test_readme_feedback_schema_keeps_field_order_and_options():
    """The README feedback schema keeps field order and int option values."""
    fields = load_fields(FEEDBACK_SCHEMA, {})

    assert [field.name for field in fields] == list(FEEDBACK_SCHEMA)
    assert fields[1].options == (1, 2, 3, 4, 5)


@pytest.mark.parametrize(
    ("annotation", "kind", "options"),
    [
        (list[Literal["a", "b"]], "multi_literal", ("a", "b")),
        (bool, "bool", (True, False)),
        (str, "str", ()),
        (int, "int", ()),
        (float, "float", ()),
    ],
)
def test_supported_type_loads_kind_and_options(annotation, kind, options):
    """Each supported type loads with the right kind and options."""
    field = _field(annotation)

    assert (field.kind, field.options) == (kind, options)


def test_missing_description_is_empty_string():
    """A field with no description gets an empty one."""
    field = load_fields({"a": str, "b": str}, {"a": "described"})[1]

    assert field.description == ""


@pytest.mark.parametrize(
    "annotation",
    [dict, list[str], set[Literal["a"]], Literal[1.5], int | None, "str"],
)
def test_unsupported_type_raises_naming_field(annotation):
    """An unsupported type raises an error naming the field."""
    with pytest.raises(ValueError, match="field=bad has unsupported type"):
        load_fields({"bad": annotation}, {})


def test_empty_schema_raises():
    """A schema with no fields is rejected."""
    with pytest.raises(ValueError, match="no fields"):
        load_fields({}, {})


@pytest.mark.parametrize("name", ["row_id", "text", "labeller", "status"])
def test_reserved_field_name_raises(name):
    """A field named like an output column is rejected."""
    with pytest.raises(ValueError, match=f"field={name} is reserved"):
        load_fields({name: str}, {})


@pytest.mark.parametrize(
    ("annotation", "value", "expected"),
    [
        (Literal[0, 1], "1", 1),
        (Literal[0, 1], 0, 0),
        (Literal["a", "b"], " b ", "b"),
        (Literal[True, False], "true", True),
        (list[Literal["a", "b"]], ("b", "a", "b"), ["a", "b"]),
        (list[Literal["a", "b"]], [], []),
        (bool, "yes", True),
        (int, "3", 3),
        (float, "1.5", 1.5),
        (str, "", ""),
    ],
)
def test_coerce_converts_to_field_type(annotation, value, expected):
    """Allowed values are converted to the field's type."""
    result = _field(annotation).coerce(value)

    assert result == expected
    assert type(result) is type(expected)


@pytest.mark.parametrize(
    ("annotation", "value"),
    [
        (Literal[0, 1], "2"),
        (Literal[0, 1], True),
        (Literal[0, 1], None),
        (list[Literal["a", "b"]], "a"),
        (list[Literal["a", "b"]], ["c"]),
        (int, 1.5),
        (float, "nan"),
        (str, 1),
        (bool, None),
    ],
)
def test_coerce_rejects_value_not_allowed(annotation, value):
    """Values the field doesn't allow are rejected."""
    with pytest.raises(ValueError, match="field=field"):
        _field(annotation).coerce(value)


def test_field_definition_survives_json_round_trip():
    """Fields rebuilt from JSON match, including option types."""
    fields = load_fields(
        {**FEEDBACK_SCHEMA, "flag": Literal[True, "maybe", 0]},
        {"urgency": "1=low"},
    )

    restored = [
        LabelField.from_dict(json.loads(json.dumps(field.to_dict())))
        for field in fields
    ]

    assert restored == fields
    assert [type(option) for option in restored[-1].options] == [
        bool,
        str,
        int,
    ]


@pytest.mark.parametrize(
    "data",
    [
        {"name": "f", "kind": "date", "options": []},
        {"name": "f", "kind": "literal", "options": [1.5]},
        {"name": "f", "kind": "literal", "options": "ab"},
        {"name": "", "kind": "str", "options": []},
    ],
)
def test_invalid_field_definition_raises(data):
    """A malformed field definition is rejected."""
    with pytest.raises(ValueError):
        LabelField.from_dict(data)
