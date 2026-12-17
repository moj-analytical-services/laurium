"""Tests for a Labeller working through their Assignment."""

from typing import Annotated, Literal, Optional

import annotated_types
import pandas as pd
import pydantic
import pytest

from laurium.labelling import (
    LabelValidationError,
    create_assignments,
    open_assignment,
)


@pytest.fixture()
def location(tmp_path):
    """Create a one-Labeller project with three Records, in a fixed order."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "text": ["love it", "hate it", "meh"],
            "channel": ["email", "phone", "email"],
        }
    )
    create_assignments(
        df,
        {"sentiment": Literal["positive", "negative", "neutral"]},
        {"sentiment": "Overall tone of the text"},
        labellers=["alice"],
        location=tmp_path,
        text_column="text",
        id_column="id",
        context_columns=["channel"],
        guidelines="Sarcasm counts as negative.",
        seed=0,
    )
    return tmp_path


def test_labels_are_saved_and_work_resumes_where_it_left_off(location):
    """A submitted label survives reopening; resume skips past it."""
    assignment = open_assignment(location, "alice")
    first = assignment.next_unlabelled()
    assignment.submit(first.id, {"sentiment": "positive"})

    reopened = open_assignment(location, "alice")

    assert reopened.response(first.id).values == {"sentiment": "positive"}
    assert reopened.next_unlabelled() == reopened.records[1]


def test_skip_is_saved_with_its_reason(location):
    """A Skip is recorded as distinct from a label, with optional reason."""
    assignment = open_assignment(location, "alice")
    record = assignment.records[0]
    assignment.skip(record.id, reason="Text is garbled")

    response = open_assignment(location, "alice").response(record.id)

    assert response.skipped
    assert response.values is None
    assert response.skip_reason == "Text is garbled"


def test_latest_answer_replaces_earlier_one(location):
    """Labellers can go back and change a label or Skip."""
    assignment = open_assignment(location, "alice")
    record = assignment.records[0]
    assignment.skip(record.id)
    assignment.submit(record.id, {"sentiment": "neutral"})
    assignment.submit(record.id, {"sentiment": "negative"})

    response = open_assignment(location, "alice").response(record.id)

    assert not response.skipped
    assert response.values == {"sentiment": "negative"}


RICH_SCHEMA = {
    "sentiment": Literal["positive", "negative"],
    "urgency": Annotated[int, pydantic.Field(ge=1, le=5)],
    "confidence": float,
    "action_required": bool,
    "topics": list[Literal["billing", "login", "other"]],
    "summary": str,
    "department": Optional[Literal["IT", "Sales"]],
}

VALID = {
    "sentiment": "negative",
    "urgency": 5,
    "confidence": 0.5,
    "action_required": True,
    "topics": ["login"],
    "summary": "Crash lost work",
    "department": "IT",
}


@pytest.fixture()
def rich(tmp_path):
    """Open a one-Record Assignment whose Schema uses every Field kind."""
    create_assignments(
        pd.DataFrame({"text": ["The login system crashed!"]}),
        RICH_SCHEMA,
        {},
        labellers=["alice"],
        location=tmp_path,
        text_column="text",
    )
    return open_assignment(tmp_path, "alice")


@pytest.mark.parametrize(
    "changes",
    [
        {},
        {"department": None},
        {"confidence": 1},
        {"urgency": 1},
    ],
)
def test_valid_labels_are_accepted(rich, changes):
    """Values matching every Field's type and bounds are saved."""
    record = rich.records[0]
    rich.submit(record.id, VALID | changes)

    assert rich.response(record.id).values == VALID | changes


def test_optional_field_may_be_left_out(rich):
    """Leaving out an Optional Field records it as no value."""
    record = rich.records[0]
    values = {k: v for k, v in VALID.items() if k != "department"}
    rich.submit(record.id, values)

    assert rich.response(record.id).values == VALID | {"department": None}


def test_empty_optional_multi_select_is_recorded_as_no_value(tmp_path):
    """An empty list for an Optional multi-select Field means no value."""
    create_assignments(
        pd.DataFrame({"text": ["The login system crashed!"]}),
        {"topics": Optional[list[Literal["billing", "login"]]]},
        {},
        labellers=["alice"],
        location=tmp_path,
        text_column="text",
    )
    assignment = open_assignment(tmp_path, "alice")
    record = assignment.records[0]

    assignment.submit(record.id, {"topics": []})

    assert assignment.response(record.id).values == {"topics": None}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"sentiment": None}, "sentiment"),
        ({"sentiment": "neutral"}, "sentiment"),
        ({"urgency": 6}, "urgency"),
        ({"urgency": 0}, "urgency"),
        ({"urgency": 2.5}, "urgency"),
        ({"urgency": True}, "urgency"),
        ({"urgency": "3"}, "urgency"),
        ({"confidence": "high"}, "confidence"),
        ({"confidence": float("nan")}, "confidence"),
        ({"action_required": 1}, "action_required"),
        ({"topics": "login"}, "topics"),
        ({"topics": ["login", "login"]}, "topics"),
        ({"topics": ["payroll"]}, "topics"),
        ({"topics": []}, "topics"),
        ({"summary": "   "}, "summary"),
        ({"summary": 7}, "summary"),
        ({"department": "HR"}, "department"),
        ({"colour": "blue"}, "colour"),
    ],
)
def test_invalid_labels_are_rejected_and_not_saved(rich, changes, message):
    """Values that do not fit the Schema raise and leave nothing saved."""
    record = rich.records[0]

    with pytest.raises(LabelValidationError, match=message):
        rich.submit(record.id, VALID | changes)

    assert rich.response(record.id) is None


def test_every_required_field_must_be_filled(rich):
    """A Record cannot be part-labelled: use Skip instead."""
    record = rich.records[0]
    values = {k: v for k, v in VALID.items() if k != "summary"}

    with pytest.raises(LabelValidationError, match="summary"):
        rich.submit(record.id, values)


def test_literal_ints_do_not_accept_bools(tmp_path):
    """``True`` is not a valid answer for ``Literal[0, 1]``."""
    create_assignments(
        pd.DataFrame({"text": ["great"]}),
        {"ai_label": Literal[0, 1]},
        {},
        labellers=["alice"],
        location=tmp_path,
        text_column="text",
    )
    assignment = open_assignment(tmp_path, "alice")
    record = assignment.records[0]

    with pytest.raises(LabelValidationError, match="ai_label"):
        assignment.submit(record.id, {"ai_label": True})
    assignment.submit(record.id, {"ai_label": 1})


def test_labeller_sees_context_guidelines_and_descriptions(location):
    """Everything the app displays comes from the Assignment."""
    assignment = open_assignment(location, "alice")
    by_text = {r.text: r for r in assignment.records}

    assert by_text["hate it"].context == {"channel": "phone"}
    assert assignment.guidelines == "Sarcasm counts as negative."
    assert [(f.name, f.description) for f in assignment.fields] == [
        ("sentiment", "Overall tone of the text")
    ]


def test_assignments_are_fixed_once_created(location):
    """Creating a project where one exists fails instead of overwriting."""
    with pytest.raises(FileExistsError):
        create_assignments(
            pd.DataFrame({"text": ["new"]}),
            {"sentiment": Literal["positive", "negative"]},
            {},
            labellers=["bob"],
            location=location,
            text_column="text",
        )

    assert open_assignment(location, "alice").guidelines is not None


def test_saved_labels_that_do_not_fit_the_schema_are_refused(location):
    """Opening fails if saved Responses no longer match the Schema."""
    assignment = open_assignment(location, "alice")
    record = assignment.records[0]
    assignment.submit(record.id, {"sentiment": "positive"})
    responses = location / "responses" / "alice.json"
    responses.write_text(
        responses.read_text().replace('"positive"', '"ecstatic"')
    )

    with pytest.raises(LabelValidationError, match="sentiment"):
        open_assignment(location, "alice")


def test_opening_an_unknown_labellers_assignment_names_the_labellers(location):
    """A typo in the Labeller name gives a helpful error."""
    with pytest.raises(ValueError, match="alice"):
        open_assignment(location, "alcie")


@pytest.mark.parametrize(
    "field_type",
    [
        pydantic.conint(ge=1, le=5),
        Annotated[int, annotated_types.Interval(ge=1, le=5)],
    ],
)
def test_grouped_bounds_are_enforced(tmp_path, field_type):
    """Bounds written as ``conint`` or ``Interval`` still apply."""
    create_assignments(
        pd.DataFrame({"text": ["great"]}),
        {"urgency": field_type},
        {},
        labellers=["alice"],
        location=tmp_path,
        text_column="text",
    )
    assignment = open_assignment(tmp_path, "alice")
    record = assignment.records[0]

    with pytest.raises(LabelValidationError, match="urgency"):
        assignment.submit(record.id, {"urgency": 6})
    assignment.submit(record.id, {"urgency": 5})
