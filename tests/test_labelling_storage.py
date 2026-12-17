"""Tests for labelling project storage backends."""

import io
from unittest import mock

import pytest
from botocore.exceptions import ClientError, NoCredentialsError

from laurium.labelling import LabellingError
from laurium.labelling.storage import (
    LocalStore,
    S3Store,
    decode_record_id,
    encode_record_id,
    open_store,
)


def _client_error(code: str, op: str = "GetObject") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "x"}}, op)


def test_local_store_round_trip(tmp_path):
    """LocalStore writes, reads, lists and checks existence."""
    store = LocalStore(str(tmp_path / "root"))
    assert not store.exists("a/b.json")
    store.write_bytes("a/b.json", b"one")
    store.write_bytes("a/c/d.json", b"two")
    store.write_bytes("e.json", b"three")

    assert store.exists("a/b.json")
    assert store.read_bytes("a/b.json") == b"one"
    assert store.list("a") == ["a/b.json", "a/c/d.json"]
    assert store.list("missing") == []
    assert store.read_many(["a/b.json", "e.json"]) == {
        "a/b.json": b"one",
        "e.json": b"three",
    }


def test_local_store_overwrites_whole_object(tmp_path):
    """A second write replaces the first."""
    store = LocalStore(str(tmp_path))
    store.write_bytes("x.json", b"first, longer")
    store.write_bytes("x.json", b"second")
    assert store.read_bytes("x.json") == b"second"


def test_local_store_missing_key_raises(tmp_path):
    """Reading a missing key raises LabellingError."""
    with pytest.raises(LabellingError, match="not found"):
        LocalStore(str(tmp_path)).read_bytes("nope.json")


def test_local_store_rejects_escaping_keys(tmp_path):
    """Keys cannot escape the project root."""
    store = LocalStore(str(tmp_path))
    with pytest.raises(LabellingError):
        store.write_bytes("../outside.json", b"x")


def test_local_store_permission_error(tmp_path, mocker):
    """OS permission errors become an 'ask your coordinator' message."""
    store = LocalStore(str(tmp_path))
    mocker.patch("pathlib.Path.read_bytes", side_effect=PermissionError)
    with pytest.raises(LabellingError, match="ask your coordinator"):
        store.read_bytes("x.json")


@pytest.mark.parametrize(
    "record_id", ["000001", "a/b", "with space", "café ✓", ".", "..", ""]
)
def test_encode_record_id_round_trip(record_id):
    """Encoded ids are a single safe path segment and decode exactly."""
    encoded = encode_record_id(record_id)
    assert "/" not in encoded
    assert encoded not in {"", ".", ".."}
    assert decode_record_id(encoded) == record_id


def test_open_store_selects_backend(tmp_path):
    """s3:// locations use S3Store; anything else is local."""
    assert isinstance(open_store(str(tmp_path)), LocalStore)
    store = open_store("s3://bucket/some/prefix/", client=object())
    assert isinstance(store, S3Store)
    assert store.bucket == "bucket"
    assert store.prefix == "some/prefix"


@pytest.fixture
def s3_client(mocker):
    """Mock boto3 S3 client."""
    return mocker.MagicMock()


def test_s3_store_read_write(s3_client):
    """Reads and writes target bucket/prefix/key."""
    store = S3Store("s3://bkt/proj", client=s3_client)
    s3_client.get_object.return_value = {"Body": io.BytesIO(b"data")}

    store.write_bytes("labellers/a/x.json", b"payload")
    assert store.read_bytes("labellers/a/x.json") == b"data"

    s3_client.put_object.assert_called_once_with(
        Bucket="bkt", Key="proj/labellers/a/x.json", Body=b"payload"
    )
    s3_client.get_object.assert_called_once_with(
        Bucket="bkt", Key="proj/labellers/a/x.json"
    )


def test_s3_store_list_paginates(s3_client):
    """Listing follows every page and returns root-relative keys."""
    paginator = s3_client.get_paginator.return_value
    paginator.paginate.return_value = [
        {"Contents": [{"Key": "proj/labels/1.json"}]},
        {"Contents": [{"Key": "proj/labels/2.json"}]},
        {},
    ]
    store = S3Store("s3://bkt/proj", client=s3_client)
    assert store.list("labels") == ["labels/1.json", "labels/2.json"]
    paginator.paginate.assert_called_once_with(
        Bucket="bkt", Prefix="proj/labels/"
    )


def test_s3_store_exists(s3_client):
    """Existence uses head_object; 404 means absent."""
    store = S3Store("s3://bkt", client=s3_client)
    assert store.exists("project.json")
    s3_client.head_object.assert_called_once_with(
        Bucket="bkt", Key="project.json"
    )
    s3_client.head_object.side_effect = _client_error("404", "HeadObject")
    assert not store.exists("project.json")


def test_s3_store_read_many_parallel(s3_client):
    """read_many returns every requested key."""
    s3_client.get_object.side_effect = lambda Bucket, Key: {  # noqa: N803
        "Body": io.BytesIO(Key.encode())
    }
    store = S3Store("s3://bkt/p", client=s3_client)
    keys = [f"k{i}" for i in range(50)]
    result = store.read_many(keys, max_workers=8)
    assert result == {k: f"p/{k}".encode() for k in keys}


def test_read_many_bounds_concurrency(feedback_data, project_location):
    """collect() reads labels in parallel, never above the worker cap."""
    import threading
    import time

    from laurium.labelling import LabellingProject, LabellingSession
    from laurium.labelling.storage import DEFAULT_MAX_WORKERS, LocalStore

    lock = threading.Lock()
    state = {"active": 0, "peak": 0}
    original = LocalStore.read_bytes

    def counting_read(self, key):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.005)
        try:
            return original(self, key)
        finally:
            with lock:
                state["active"] -= 1

    project = LabellingProject.create(
        feedback_data,
        {"ok": bool},
        project_location,
        ["alice"],
    )
    session = LabellingSession.open(project_location, "alice")
    for _ in range(40):
        session.save({"ok": True})
        session.go_next()

    with mock.patch.object(LocalStore, "read_bytes", counting_read):
        collected = project.collect()

    assert (collected["status"] == "labelled").sum() == 40
    assert 1 < state["peak"] <= DEFAULT_MAX_WORKERS


@pytest.mark.parametrize("code", ["AccessDenied", "403"])
def test_s3_access_denied_message(s3_client, code):
    """Access errors tell the user to ask their coordinator."""
    s3_client.get_object.side_effect = _client_error(code)
    store = S3Store("s3://bkt/p", client=s3_client)
    with pytest.raises(LabellingError, match="ask your coordinator") as err:
        store.read_bytes("labellers/bob/task.json")
    assert "Message" not in str(err.value)


def test_s3_missing_key(s3_client):
    """NoSuchKey becomes a not-found LabellingError."""
    s3_client.get_object.side_effect = _client_error("NoSuchKey")
    store = S3Store("s3://bkt/p", client=s3_client)
    with pytest.raises(LabellingError, match="not found"):
        store.read_bytes("project.json")


def test_s3_no_credentials(s3_client):
    """Missing credentials give a plain-English error."""
    s3_client.put_object.side_effect = NoCredentialsError()
    store = S3Store("s3://bkt/p", client=s3_client)
    with pytest.raises(LabellingError, match="credentials"):
        store.write_bytes("x", b"x")
