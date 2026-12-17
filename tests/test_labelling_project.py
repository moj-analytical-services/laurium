"""Tests for creating and opening labelling projects."""

import json
from typing import Literal

import pandas as pd
import pytest

from laurium.labelling.errors import (
    InvalidLabellerIdError,
    ProjectExistsError,
    ProjectValidationError,
    UnsupportedFieldTypeError,
)
from laurium.labelling.project import create_project, open_project
from laurium.labelling.storage import LocalStorage

BINARY_SCHEMA = {"ai_label": Literal[0, 1]}
BINARY_DESCRIPTIONS = {
    "ai_label": "Sentiment classification (1=positive, 0=negative)"
}
MULTI_SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}


@pytest.fixture()
def reviews():
    """Small sentiment dataset."""
    return pd.DataFrame(
        {
            "id": [101, 102, 103],
            "text": [
                "I absolutely love this product!",
                "This is terrible, worst purchase ever.",
                "Great value for money, highly recommend!",
            ],
            "channel": ["web", "email", None],
        }
    )


@pytest.fixture()
def feedback():
    """Create a customer feedback dataset with 20 rows."""
    return pd.DataFrame(
        {
            "ticket": [f"T{i:02d}" for i in range(20)],
            "text": [f"Feedback message number {i}" for i in range(20)],
        }
    )


def _create(df, uri, **kwargs):
    params = dict(
        id_column="id",
        text_column="text",
        schema=BINARY_SCHEMA,
        descriptions=BINARY_DESCRIPTIONS,
        labellers=["alice", "bob"],
        storage_uri=uri,
        overlap_fraction=0.5,
        seed=1,
    )
    params.update(kwargs)
    return create_project(df, **params)


def _read_json(path):
    return json.loads(path.read_text())


def test_binary_project(reviews, tmp_path):
    """A binary project persists its configuration and assignments."""
    project = _create(reviews, tmp_path, context_columns=["channel"])

    config = _read_json(tmp_path / "admin" / "project.json")
    assert config["labellers"] == ["alice", "bob"]
    assert config["overlap_fraction"] == 0.5
    assert config["seed"] == 1
    assert (
        config["fields"][0]["description"] == BINARY_DESCRIPTIONS["ai_label"]
    )
    assert project.summary()["n_shared"].tolist() == [2, 2]
    for labeller in ("alice", "bob"):
        items = (tmp_path / "labellers" / labeller / "items.jsonl").read_text()
        assert len(items.splitlines()) == len(
            project.assignment.orders[labeller]
        )


def test_multi_field_project(feedback, tmp_path):
    """Every field, with its allowed values, is recorded."""
    project = _create(
        feedback,
        tmp_path,
        id_column="ticket",
        schema=MULTI_SCHEMA,
        descriptions={"urgency": "1-5 scale"},
        labellers=["alice", "bob", "carol", "dan"],
        overlap_fraction=0.1,
    )
    assert [f.name for f in project.fields] == list(MULTI_SCHEMA)
    assert project.schema == MULTI_SCHEMA
    assert project.descriptions["urgency"] == "1-5 scale"
    assert project.descriptions["sentiment"] == ""


def _assert_untouched(path):
    assert not path.exists() or not any(path.iterdir())


@pytest.mark.parametrize(
    "kwargs,error,match",
    [
        ({"id_column": "missing"}, ProjectValidationError, "missing"),
        ({"text_column": "body"}, ProjectValidationError, "body"),
        ({"context_columns": ["nope"]}, ProjectValidationError, "nope"),
        ({"labellers": []}, ProjectValidationError, "labeller"),
        ({"labellers": ["a", "A"]}, ProjectValidationError, "unique"),
        ({"labellers": ["../admin"]}, InvalidLabellerIdError, "admin"),
        ({"labellers": ["a/b"]}, InvalidLabellerIdError, "a/b"),
        ({"overlap_fraction": -0.1}, ProjectValidationError, "between"),
        ({"overlap_fraction": 1.5}, ProjectValidationError, "between"),
        (
            {"schema": {"score": float}, "descriptions": {}},
            UnsupportedFieldTypeError,
            "score",
        ),
        (
            {"descriptions": {"other": "x"}},
            ProjectValidationError,
            "other",
        ),
        (
            {"schema": {"text": bool}, "descriptions": {}},
            ProjectValidationError,
            "clash",
        ),
    ],
)
def test_invalid_inputs_write_nothing(reviews, tmp_path, kwargs, error, match):
    """Invalid inputs raise errors and leave storage untouched."""
    target = tmp_path / "project"
    with pytest.raises(error, match=match):
        _create(reviews, target, **kwargs)
    _assert_untouched(target)


@pytest.mark.parametrize("bad_id", [None, 101])
def test_missing_or_duplicate_ids(reviews, tmp_path, bad_id):
    """Null or duplicate IDs are rejected."""
    reviews.loc[2, "id"] = bad_id
    with pytest.raises(ProjectValidationError, match="ID column"):
        _create(reviews, tmp_path / "project")
    _assert_untouched(tmp_path / "project")


def test_refuses_to_overwrite(reviews, tmp_path):
    """An existing project and its labels are left unchanged."""
    _create(reviews, tmp_path)
    label = tmp_path / "labellers" / "alice" / "labels" / "x.json"
    label.parent.mkdir(parents=True)
    label.write_text("{}")
    before = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    with pytest.raises(ProjectExistsError):
        _create(reviews, tmp_path, labellers=["carol"])

    after = {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert before == after


def test_overwrite_replaces_project(reviews, tmp_path):
    """overwrite=True replaces the project and deletes old labels."""
    _create(reviews, tmp_path)
    label = tmp_path / "labellers" / "alice" / "labels" / "x.json"
    label.parent.mkdir(parents=True)
    label.write_text("{}")

    _create(reviews, tmp_path, labellers=["carol"], overwrite=True)

    assert not (tmp_path / "labellers" / "alice").exists()
    assert open_project(tmp_path).labellers == ["carol"]


def test_reopen_restores_types(feedback, tmp_path):
    """Reopened projects keep option value types and ID types."""
    _create(
        feedback,
        tmp_path,
        id_column="ticket",
        schema=MULTI_SCHEMA,
        descriptions={},
    )
    project = open_project(tmp_path)
    urgency = next(f for f in project.fields if f.name == "urgency")
    assert urgency.options == (1, 2, 3, 4, 5)
    assert all(type(v) is int for v in urgency.options)
    assert project.schema == MULTI_SCHEMA


def test_items_restore_original_ids(reviews, tmp_path):
    """Admin items keep dataset order and integer IDs."""
    _create(reviews, tmp_path, context_columns=["channel"])
    items = open_project(tmp_path).items()
    assert items["id"].tolist() == [101, 102, 103]
    assert items["id"].dtype == reviews["id"].dtype
    channel = items["channel"].tolist()
    assert channel[:2] == ["web", "email"] and pd.isna(channel[2])


def test_labeller_areas_are_isolated(feedback, tmp_path):
    """Each labeller area holds only that labeller's data."""
    project = _create(
        feedback,
        tmp_path,
        id_column="ticket",
        labellers=["Alice@Example.gov.uk", "bob"],
        overlap_fraction=0.2,
    )
    store = LocalStorage(tmp_path)
    alice_area = "labellers/alice@example.gov.uk/"
    assert store.list(alice_area) == [
        f"{alice_area}items.jsonl",
        f"{alice_area}manifest.json",
    ]

    for labeller, area in [
        ("Alice@Example.gov.uk", alice_area),
        ("bob", "labellers/bob/"),
    ]:
        manifest = store.read_bytes(f"{area}manifest.json").decode()
        items = store.read_bytes(f"{area}items.jsonl").decode()
        other = "bob" if labeller != "bob" else "Alice@Example.gov.uk"
        assert other not in manifest and other not in items
        assigned = set(project.assignment.orders[labeller])
        ids = {json.loads(line)["id"] for line in items.splitlines()}
        assert ids == assigned
        assert len(ids) < len(feedback)

    assert project.labeller_prefixes() == {
        "Alice@Example.gov.uk": f"{tmp_path.resolve()}/{alice_area}",
        "bob": f"{tmp_path.resolve()}/labellers/bob/",
    }
