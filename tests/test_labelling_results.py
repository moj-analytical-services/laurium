"""Tests for collecting labelling results."""

from typing import Literal

import pandas as pd
import pytest

from laurium.labelling.project import create_project
from laurium.labelling.results import majority
from laurium.labelling.session import LabellerSession

MULTI_SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}
TEXTS = [
    "The login system crashed and I lost all my work!",
    "Really appreciate the new dark mode feature",
    "Can we get a mobile app version soon?",
    "Billing charged me twice this month, need help",
]


def _project(tmp_path, df, schema, labellers, overlap, **kwargs):
    return create_project(
        df,
        id_column="id",
        text_column="text",
        schema=schema,
        labellers=labellers,
        storage_uri=tmp_path,
        overlap_fraction=overlap,
        seed=0,
        **kwargs,
    )


def _label(tmp_path, labeller, answers):
    session = LabellerSession.open(tmp_path, labeller)
    for item_id, values in answers.items():
        session.save_label(str(item_id), values)


def _ticket(sentiment="negative", urgency=3, dept="IT", action="yes"):
    return {
        "sentiment": sentiment,
        "urgency": urgency,
        "department": dept,
        "action_required": action,
    }


@pytest.fixture()
def tickets():
    """Four support tickets with integer IDs."""
    return pd.DataFrame({"id": [10, 11, 12, 13], "text": TEXTS})


def test_binary_consolidated(tmp_path):
    """A binary project gives integer 0/1 labels with schema names."""
    df = pd.DataFrame(
        {
            "id": [1, 2, 3],
            "text": [
                "I absolutely love this product!",
                "This is terrible, worst purchase ever.",
                "Great value for money, highly recommend!",
            ],
        }
    )
    project = _project(
        tmp_path, df, {"ai_label": Literal[0, 1]}, ["alice"], 0.0
    )
    _label(tmp_path, "alice", {1: {"ai_label": 1}, 2: {"ai_label": 0}})
    _label(tmp_path, "alice", {3: {"ai_label": 1}})

    result = project.consolidated()
    assert list(result.columns) == ["id", "text", "ai_label", "n_labellers"]
    assert result["id"].tolist() == [1, 2, 3]
    assert result["id"].dtype == df["id"].dtype
    assert result["ai_label"].tolist() == [1, 0, 1]
    assert result["ai_label"].dtype == "int64"
    renamed = result.rename(columns={"ai_label": "human_label"})
    assert renamed["human_label"].tolist() == [1, 0, 1]


def test_multi_field_consolidated_and_unlabelled(tickets, tmp_path):
    """Each labelled item has one value per field; unlabelled are opt-in."""
    project = _project(tmp_path, tickets, MULTI_SCHEMA, ["alice", "bob"], 0.0)
    alice_items = project.assignment.orders["alice"]
    _label(tmp_path, "alice", {i: _ticket() for i in alice_items})

    result = project.consolidated()
    assert len(result) == len(alice_items)
    assert result[list(MULTI_SCHEMA)].notna().all().all()
    assert result["urgency"].tolist() == [3] * len(alice_items)

    full = project.consolidated(include_unlabelled=True)
    assert full["id"].tolist() == [10, 11, 12, 13]
    unlabelled = full[full["n_labellers"] == 0]
    assert len(unlabelled) == 4 - len(alice_items)
    assert unlabelled[list(MULTI_SCHEMA)].isna().all().all()
    assert full["urgency"].dtype == "Int64"


def test_majority_and_tie(tickets, tmp_path):
    """Majority values win; ties are left missing."""
    project = _project(tmp_path, tickets, MULTI_SCHEMA, ["a", "b", "c"], 1.0)
    _label(tmp_path, "a", {10: _ticket("negative", action="yes")})
    _label(tmp_path, "b", {10: _ticket("negative", action="no")})
    _label(tmp_path, "c", {10: _ticket("neutral", action="yes")})
    _label(tmp_path, "a", {11: _ticket(action="yes")})
    _label(tmp_path, "b", {11: _ticket(action="no")})

    result = project.consolidated().set_index("id")
    assert result.loc[10, "sentiment"] == "negative"
    assert result.loc[10, "action_required"] == "yes"
    assert result.loc[10, "n_labellers"] == 3
    assert pd.isna(result.loc[11, "action_required"])
    assert result.loc[11, "sentiment"] == "negative"
    assert result.loc[11, "n_labellers"] == 2


def test_majority_helper():
    """Majority distinguishes types and detects ties."""
    assert majority([]) is None
    assert majority([1, 1, 2]) == 1
    assert majority([True, 1]) is None
    assert majority(["yes", "no"]) is None


def test_labels_table(tickets, tmp_path):
    """The long table has one row per saved label with typed values."""
    project = _project(tmp_path, tickets, MULTI_SCHEMA, ["alice", "bob"], 1.0)
    _label(tmp_path, "alice", {10: _ticket(urgency=5)})
    _label(tmp_path, "bob", {10: _ticket(urgency=4), 12: _ticket()})

    table = project.labels()
    assert list(table.columns) == [
        "id",
        "labeller",
        *MULTI_SCHEMA,
        "saved_at",
    ]
    assert len(table) == 3
    shared = table[table["id"] == 10].set_index("labeller")
    assert shared.loc["alice", "urgency"] == 5
    assert shared.loc["bob", "urgency"] == 4
    assert table["urgency"].dtype == "int64"
    assert str(table["saved_at"].dt.tz) == "UTC"
    assert not ((table["labeller"] == "alice") & (table["id"] == 12)).any()


def test_progress(tmp_path):
    """Progress counts assigned and labelled items per labeller."""
    df = pd.DataFrame({"id": range(65), "text": [f"t{i}" for i in range(65)]})
    project = _project(tmp_path, df, {"ok": bool}, ["alice", "bob"], 0.0)
    first_12 = project.assignment.orders["alice"][:12]
    _label(tmp_path, "alice", {i: {"ok": True} for i in first_12})

    progress = project.progress()
    assert progress.to_dict("records") == [
        {"labeller": "alice", "n_assigned": 33, "n_labelled": 12},
        {"labeller": "bob", "n_assigned": 32, "n_labelled": 0},
    ]


def test_joins_with_extraction_output(tickets, tmp_path):
    """Human labels join to BatchExtractor-shaped output on the ID."""
    project = _project(tmp_path, tickets, MULTI_SCHEMA, ["alice"], 0.0)
    _label(tmp_path, "alice", {i: _ticket() for i in [10, 11, 12, 13]})
    llm = tickets.assign(
        sentiment="negative",
        urgency=[3, 3, 2, 3],
        department="IT",
        action_required="yes",
    )

    joined = llm.merge(
        project.consolidated().drop(columns="text"),
        on="id",
        suffixes=("_llm", "_human"),
        validate="one_to_one",
    )
    assert len(joined) == 4
    matches = joined["urgency_llm"] == joined["urgency_human"]
    assert matches.tolist() == [True, True, False, True]
