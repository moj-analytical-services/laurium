"""Tests for labeller sessions and identity resolution."""

import json
import logging
from types import SimpleNamespace
from typing import Literal

import pandas as pd
import pytest

from laurium.labelling.errors import (
    AccessDeniedError,
    LabelSaveError,
    LabelValidationError,
    NotALabellerError,
    StorageAccessDeniedError,
    StorageError,
)
from laurium.labelling.identity import (
    hosted_identity,
    open_labeller_session,
    personal_identity,
    session_for_request,
)
from laurium.labelling.project import create_project
from laurium.labelling.session import LabellerSession
from laurium.labelling.storage import LocalStorage

SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "notes": str,
}
SECRET = "Billing charged me twice this month, need help"


class RecordingStorage:
    """Wrap a storage backend, recording every key it touches."""

    def __init__(self, inner, deny_prefixes=(), fail_writes=False):
        self.inner = inner
        self.uri = inner.uri
        self.touched = []
        self.deny_prefixes = deny_prefixes
        self.fail_writes = fail_writes

    def _record(self, key):
        self.touched.append(key)
        if any(key.startswith(p) for p in self.deny_prefixes):
            raise StorageAccessDeniedError(f"Access denied: {key}")

    def read_bytes(self, key):
        """Read a key."""
        self._record(key)
        return self.inner.read_bytes(key)

    def write_bytes(self, key, data):
        """Write a key."""
        self._record(key)
        if self.fail_writes:
            raise StorageError(f"Network unreachable writing {key}")
        self.inner.write_bytes(key, data)

    def exists(self, key):
        """Check a key."""
        self._record(key)
        return self.inner.exists(key)

    def list(self, prefix):
        """List keys."""
        self._record(prefix)
        return self.inner.list(prefix)

    def delete_prefix(self, prefix):
        """Delete keys."""
        self._record(prefix)
        self.inner.delete_prefix(prefix)


@pytest.fixture()
def project_dir(tmp_path):
    """Create a project with labellers alice, bob and Carol@Example.gov.uk."""
    texts = [SECRET] + [f"Message {i}" for i in range(1, 10)]
    df = pd.DataFrame(
        {
            "id": list(range(10)),
            "text": texts,
            "channel": ["web"] * 10,
        }
    )
    create_project(
        df,
        id_column="id",
        text_column="text",
        schema=SCHEMA,
        labellers=["alice", "bob", "Carol@Example.gov.uk"],
        storage_uri=tmp_path,
        overlap_fraction=0.2,
        context_columns=["channel"],
        seed=3,
    )
    return tmp_path


def _answer(**overrides):
    values = {"sentiment": "negative", "urgency": 3, "notes": ""}
    values.update(overrides)
    return values


def test_session_items_and_order(project_dir):
    """A session exposes the labeller's items in presentation order."""
    session = LabellerSession.open(project_dir, "alice")
    lines = (project_dir / "labellers/alice/items.jsonl").read_text()
    expected = [json.loads(line)["id"] for line in lines.splitlines()]
    assert [item.id for item in session.items] == expected
    assert session.items[0].context == {"channel": "web"}
    assert session.progress() == (0, len(session.items))
    assert session.first_unlabelled() == 0


def test_session_reads_only_own_area(project_dir):
    """Opening, labelling and navigating touch only the labeller's area."""
    storage = RecordingStorage(LocalStorage(project_dir))
    session = LabellerSession.open(storage, "alice")
    first = session.items[0].id
    session.save_label(first, _answer())
    session.get_label(first)
    session.next_unlabelled(0)
    LabellerSession.open(storage, "alice")
    assert storage.touched
    assert all(k.startswith("labellers/alice/") for k in storage.touched)


def test_area_is_self_sufficient(project_dir):
    """Denying everything outside the labeller's area still works."""
    storage = RecordingStorage(
        LocalStorage(project_dir), deny_prefixes=("admin/", "labellers/bob/")
    )
    session = LabellerSession.open(storage, "alice")
    for item in session.items:
        session.save_label(item.id, _answer())
    assert session.is_complete


def test_save_persists_and_resumes(project_dir):
    """Saved labels survive reopening, and resume starts after them."""
    session = LabellerSession.open(project_dir, "bob")
    for item in session.items[:3]:
        session.save_label(item.id, _answer(notes="checked"))

    reopened = LabellerSession.open(project_dir, "bob")
    assert reopened.progress() == (3, len(reopened.items))
    assert reopened.first_unlabelled() == 3
    assert reopened.get_label(reopened.items[0].id) == _answer(notes="checked")
    assert reopened.get_label(reopened.items[-1].id) is None


def test_revise_label(project_dir):
    """Saving again replaces the stored label."""
    session = LabellerSession.open(project_dir, "alice")
    item_id = session.items[0].id
    session.save_label(item_id, _answer(sentiment="neutral"))
    session.save_label(item_id, _answer(sentiment="negative", urgency=5))
    reopened = LabellerSession.open(project_dir, "alice")
    assert reopened.get_label(item_id)["sentiment"] == "negative"
    assert reopened.get_label(item_id)["urgency"] == 5
    assert reopened.progress()[0] == 1


def test_invalid_label_not_saved(project_dir):
    """An unanswered field is reported and nothing is written."""
    session = LabellerSession.open(project_dir, "alice")
    item_id = session.items[0].id
    with pytest.raises(LabelValidationError) as info:
        session.save_label(item_id, {"sentiment": "negative"})
    assert "urgency" in info.value.errors
    assert not (project_dir / "labellers/alice/labels").exists()
    assert session.progress()[0] == 0


def test_label_record_contents(project_dir):
    """A stored label records the item, labeller, values and time."""
    session = LabellerSession.open(project_dir, "alice")
    item_id = session.items[0].id
    session.save_label(item_id, _answer(urgency=2))
    files = list((project_dir / "labellers/alice/labels").glob("*.json"))
    assert len(files) == 1
    record = json.loads(files[0].read_text())
    assert record["item_id"] == item_id
    assert record["labeller"] == "alice"
    assert record["values"]["urgency"] == 2
    assert record["saved_at"]


def test_next_unlabelled_wraps(project_dir):
    """Next unlabelled skips labelled items and wraps to the start."""
    session = LabellerSession.open(project_dir, "alice")
    n = len(session.items)
    for item in session.items[1:-1]:
        session.save_label(item.id, _answer())
    assert session.next_unlabelled(0) == n - 1
    assert session.next_unlabelled(n - 1) == 0
    session.save_label(session.items[0].id, _answer())
    session.save_label(session.items[-1].id, _answer())
    assert session.next_unlabelled(0) is None
    assert session.first_unlabelled() is None
    assert session.is_complete


def test_unassigned_item_rejected(project_dir):
    """Labels can only be saved for assigned items."""
    session = LabellerSession.open(project_dir, "alice")
    with pytest.raises(Exception, match="not assigned"):
        session.save_label("no-such-item", _answer())


def test_unknown_labeller(project_dir):
    """A labeller without an area is told they are not in the project."""
    with pytest.raises(NotALabellerError, match="not part of"):
        LabellerSession.open(project_dir, "mallory")


def test_storage_denies_access(project_dir):
    """Storage permission errors become an access-denied error."""
    storage = RecordingStorage(
        LocalStorage(project_dir), deny_prefixes=("labellers/bob/",)
    )
    with pytest.raises(AccessDeniedError, match="Access denied"):
        LabellerSession.open(storage, "bob")


def test_save_failure_does_not_leak(project_dir, caplog):
    """A failed save reports the item ID but no text or values."""
    storage = RecordingStorage(LocalStorage(project_dir), fail_writes=True)
    session = LabellerSession.open(storage, "alice")
    item = next(i for i in session.items if i.text == SECRET)
    notes = "confidential reviewer note"
    with caplog.at_level(logging.DEBUG), pytest.raises(LabelSaveError) as info:
        session.save_label(item.id, _answer(notes=notes))

    for message in (str(info.value), caplog.text):
        assert item.id in message
        assert SECRET not in message
        assert notes not in message
        assert "negative" not in message
    assert not session.is_labelled(item.id)


def test_personal_identity(monkeypatch):
    """Personal mode uses the explicit ID, then the environment."""
    monkeypatch.setenv("LAURIUM_LABELLER", "bob")
    assert personal_identity("alice") == "alice"
    assert personal_identity() == "bob"
    monkeypatch.delenv("LAURIUM_LABELLER")
    with pytest.raises(AccessDeniedError, match="--labeller"):
        personal_identity()


def test_hosted_identity_header_case_insensitive():
    """Header names match case-insensitively; identity is lowercased."""
    headers = {"x-auth-request-email": "Carol@Example.GOV.uk"}
    assert (
        hosted_identity(headers, "X-Auth-Request-Email")
        == "carol@example.gov.uk"
    )


@pytest.mark.parametrize("headers", [None, {}, {"x-user": "  "}])
def test_hosted_identity_missing(headers):
    """A missing or blank identity header is denied."""
    with pytest.raises(AccessDeniedError, match="not signed in"):
        hosted_identity(headers, "X-User")


def test_open_session_personal(project_dir, monkeypatch):
    """Personal mode opens the configured labeller's session."""
    monkeypatch.setenv("LAURIUM_LABELLER", "bob")
    assert open_labeller_session(project_dir).labeller_id == "bob"
    session = open_labeller_session(project_dir, labeller="alice")
    assert session.labeller_id == "alice"


def test_open_session_hosted(project_dir):
    """Hosted mode matches the header identity to the project's labeller."""
    session = open_labeller_session(
        project_dir,
        identity_header="X-User",
        headers={"x-user": "carol@example.gov.uk", "x-labeller": "alice"},
    )
    assert session.labeller_id == "Carol@Example.gov.uk"
    assert len(session.items) > 0


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"x-labeller": "alice"},
        {"x-user": "mallory@example.gov.uk"},
        {"x-user": "../admin"},
    ],
)
def test_open_session_hosted_denied(project_dir, headers):
    """Unknown, missing or malformed identities are all denied."""
    with pytest.raises(AccessDeniedError) as info:
        open_labeller_session(
            project_dir, identity_header="X-User", headers=headers
        )
    assert not isinstance(info.value, NotALabellerError)


def test_hosted_mode_refuses_labeller_argument(project_dir):
    """A labeller ID cannot override the trusted header in hosted mode."""
    with pytest.raises(ValueError, match="hosted mode"):
        open_labeller_session(
            project_dir,
            labeller="alice",
            identity_header="X-User",
            headers={"x-user": "bob"},
        )


def test_hosted_mode_ignores_environment(project_dir, monkeypatch):
    """The personal-mode environment variable is ignored when hosted."""
    monkeypatch.setenv("LAURIUM_LABELLER", "alice")
    session = open_labeller_session(
        project_dir, identity_header="X-User", headers={"X-USER": "BOB"}
    )
    assert session.labeller_id == "bob"


def test_request_query_parameters_ignored(project_dir):
    """A labeller ID in the query string cannot override the header."""
    request = SimpleNamespace(
        headers={"X-User": "bob"},
        query_params={"labeller": "alice", "identity": "alice"},
    )
    session = session_for_request(
        project_dir, request, identity_header="X-User"
    )
    assert session.labeller_id == "bob"


def test_request_without_headers_denied(project_dir):
    """Hosted mode outside a web request is denied."""
    with pytest.raises(AccessDeniedError):
        session_for_request(project_dir, None, identity_header="X-User")
