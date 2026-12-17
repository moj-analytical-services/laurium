"""Tests for the labeller-side LabellingSession."""

import json
import threading
from pathlib import Path

import pandas as pd
import pytest

from laurium.labelling import LabellingError, LabellingProject
from laurium.labelling.session import LabellingSession
from laurium.labelling.storage import LocalStore, encode_record_id

VALUES = {
    "sentiment": "neutral",
    "urgency": 2,
    "department": "Sales",
    "action_required": "no",
}


@pytest.fixture
def project(
    feedback_data, feedback_schema, feedback_descriptions, project_location
):
    """Two-labeller feedback project with 20% overlap."""
    return LabellingProject.create(
        feedback_data,
        feedback_schema,
        project_location,
        ["alice", "bob"],
        descriptions=feedback_descriptions,
        id_column="feedback_id",
        overlap=0.2,
        seed=5,
    )


def _label_path(location, labeller, record_id):
    return (
        Path(location)
        / "labellers"
        / labeller
        / "labels"
        / f"{encode_record_id(record_id)}.json"
    )


def test_open_starts_at_first_record(project, project_location):
    """A new session starts at index 0 with nothing completed."""
    session = LabellingSession.open(project_location, "alice")
    assert session.labeller_id == "alice"
    assert session.total == 60
    assert session.completed == 0
    assert session.index == 0
    assert session.current.label is None
    assert session.current.position == 0
    assert [f.name for f in session.fields][0] == "sentiment"
    assert session.fields[1].description.startswith("How quickly")


def test_save_persists_label_file(project, project_location):
    """Saving writes one label JSON with the contract fields."""
    session = LabellingSession.open(project_location, "alice")
    record_id = session.current.record_id
    session.save(VALUES)

    label = json.loads(
        _label_path(project_location, "alice", record_id).read_text()
    )
    assert label["record_id"] == record_id
    assert label["labeller_id"] == "alice"
    assert label["status"] == "labelled"
    assert label["values"] == VALUES
    assert label["comment"] is None
    assert label["saved_at"].endswith("Z")
    assert label["schema_hash"] == project.schema_hash
    assert session.completed == 1
    assert session.current.label["values"] == VALUES


@pytest.mark.parametrize(
    "values, named",
    [
        (dict(VALUES, sentiment="angry"), "sentiment"),
        (dict(VALUES, urgency="5"), "urgency"),
        ({"sentiment": "neutral"}, "urgency, department, action_required"),
    ],
)
def test_save_rejects_invalid_values(project, project_location, values, named):
    """Invalid or missing values are named and nothing is written."""
    session = LabellingSession.open(project_location, "alice")
    with pytest.raises(LabellingError, match=named):
        session.save(values)
    assert not list(
        (Path(project_location) / "labellers/alice").rglob("labels/*")
    )


def test_flag_and_overwrite(project, project_location):
    """Flagging stores a comment; re-saving overwrites (latest wins)."""
    session = LabellingSession.open(project_location, "alice")
    record_id = session.current.record_id
    session.flag("Text is cut off")
    label = json.loads(
        _label_path(project_location, "alice", record_id).read_text()
    )
    assert label["status"] == "flagged"
    assert label["values"] == {}
    assert label["comment"] == "Text is cut off"

    session.save(dict(VALUES, urgency=5))
    label = json.loads(
        _label_path(project_location, "alice", record_id).read_text()
    )
    assert label["status"] == "labelled"
    assert label["values"]["urgency"] == 5
    assert session.completed == 1


def test_reopen_resumes_at_first_unlabelled(project, project_location):
    """Progress survives closing and reopening the session."""
    session = LabellingSession.open(project_location, "alice")
    session.save(VALUES)
    session.go_next()
    session.flag(None)
    session.go_to(3)
    session.save(VALUES)

    reopened = LabellingSession.open(project_location, "alice")
    assert reopened.completed == 3
    assert reopened.index == 2
    reopened.go_to(0)
    assert reopened.current.label["values"] == VALUES


def test_navigation(project, project_location):
    """Next, previous, go-to and next-unlabelled move as expected."""
    session = LabellingSession.open(project_location, "alice")
    session.go_previous()
    assert session.index == 0
    session.go_next()
    assert session.index == 1
    session.go_previous()
    assert session.index == 0
    session.go_to(session.total - 1)
    session.go_next()
    assert session.index == session.total - 1
    with pytest.raises(LabellingError, match="between 1 and 60"):
        session.go_to(60)

    session.go_to(0)
    session.save(VALUES)
    session.go_to(1)
    session.save(VALUES)
    session.go_to(0)
    session.go_next_unlabelled()
    assert session.index == 2

    session.go_to(59)
    session.go_next_unlabelled()
    assert session.index == 2  # wraps around


def test_all_done(sentiment_data, sentiment_schema, project_location):
    """When everything is labelled the session reports completion."""
    LabellingProject.create(
        sentiment_data, sentiment_schema, project_location, ["a"]
    )
    session = LabellingSession.open(project_location, "a")
    assert not session.is_complete
    for _ in range(session.total):
        session.save({"ai_label": 1})
        session.go_next()
    assert session.is_complete
    session.go_next_unlabelled()
    assert LabellingSession.open(project_location, "a").index == 0


def test_empty_text_is_shown(sentiment_schema, project_location):
    """Missing text is returned as an empty string."""
    data = pd.DataFrame({"text": [None, ""]})
    LabellingProject.create(data, sentiment_schema, project_location, ["a"])
    session = LabellingSession.open(project_location, "a")
    assert session.current.text == ""
    session.flag("No text")


def test_unknown_labeller(project, project_location):
    """A labeller outside the project gets a plain-English error."""
    with pytest.raises(LabellingError, match="coordinator"):
        LabellingSession.open(project_location, "mallory")
    with pytest.raises(LabellingError, match="labeller id"):
        LabellingSession.open(project_location, "../alice")


class RecordingStore(LocalStore):
    """LocalStore that records every key it touches."""

    def __init__(self, location):
        super().__init__(location)
        self.keys = []

    def read_bytes(self, key):
        """Record and read."""
        self.keys.append(key)
        return super().read_bytes(key)

    def write_bytes(self, key, data):
        """Record and write."""
        self.keys.append(key)
        super().write_bytes(key, data)

    def exists(self, key):
        """Record and check."""
        self.keys.append(key)
        return super().exists(key)

    def list(self, prefix):
        """Record and list."""
        self.keys.append(prefix)
        return super().list(prefix)


def test_session_stays_inside_labeller_prefix(project, project_location):
    """The session never touches coordinator or other labellers' paths."""
    store = RecordingStore(project_location)
    session = LabellingSession.from_store(store, "bob")
    session.save(VALUES)
    session.go_next()
    session.flag("x")
    session.go_next_unlabelled()
    assert store.keys
    assert all(k.startswith("labellers/bob/") for k in store.keys), store.keys


def test_concurrent_saves_by_different_labellers(project, project_location):
    """Interleaved saves from two labellers are all kept."""
    sessions = {
        name: LabellingSession.open(project_location, name)
        for name in ["alice", "bob"]
    }

    def label_all(session):
        for _ in range(session.total):
            session.save(VALUES)
            session.go_next()

    threads = [
        threading.Thread(target=label_all, args=(s,))
        for s in sessions.values()
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    progress = project.progress().set_index("labeller_id")
    assert progress["labelled"].tolist() == [60, 60]
    assert (project.collect()["status"] == "labelled").all()


def test_same_labeller_two_sessions_latest_wins(project, project_location):
    """Two tabs for one labeller: the later save wins for that record."""
    first = LabellingSession.open(project_location, "alice")
    second = LabellingSession.open(project_location, "alice")
    first.save(dict(VALUES, urgency=1))
    second.save(dict(VALUES, urgency=3))
    second.go_next()
    second.save(VALUES)

    collected = project.collect()
    alice = collected[collected["labeller_id"] == "alice"].set_index(
        "record_id"
    )
    assert alice.loc[first.current.record_id, "urgency"] == 3
    assert (alice["status"] == "labelled").sum() == 2
