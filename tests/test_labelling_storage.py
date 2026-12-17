"""Tests for labelling project storage."""

import io

import pytest
from botocore.exceptions import ClientError

from laurium.labelling.errors import (
    InvalidLabellerIdError,
    StorageAccessDeniedError,
    StorageError,
    StorageNotFoundError,
)
from laurium.labelling.storage import (
    LocalStorage,
    S3Storage,
    area_name,
    item_id_from_key,
    item_key,
    labeller_prefix,
    storage_from_uri,
    validate_labeller_id,
)


def _client_error(code: str, operation: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "x"}}, operation)


class TestLocalStorage:
    """Tests for LocalStorage."""

    def test_write_read_list_delete(self, tmp_path):
        """Objects can be written, read, listed and deleted."""
        store = LocalStorage(tmp_path)
        store.write_bytes("labellers/alice/items.jsonl", b"one")
        store.write_bytes("labellers/alice/labels/a.json", b"two")
        store.write_bytes("admin/project.json", b"three")

        assert store.read_bytes("labellers/alice/items.jsonl") == b"one"
        assert store.exists("admin/project.json")
        assert not store.exists("admin/missing.json")
        assert store.list("labellers/alice/") == [
            "labellers/alice/items.jsonl",
            "labellers/alice/labels/a.json",
        ]
        assert store.list("nothing/") == []
        assert len(store.list("")) == 3

        store.delete_prefix("labellers/")
        assert store.list("") == ["admin/project.json"]

    def test_overwrite_replaces(self, tmp_path):
        """Writing an existing key replaces it."""
        store = LocalStorage(tmp_path)
        store.write_bytes("a.json", b"old")
        store.write_bytes("a.json", b"new")
        assert store.read_bytes("a.json") == b"new"

    def test_missing_key(self, tmp_path):
        """Reading a missing key raises StorageNotFoundError."""
        with pytest.raises(StorageNotFoundError):
            LocalStorage(tmp_path).read_bytes("nope.json")

    def test_permission_error(self, tmp_path, mocker):
        """Permission errors become StorageAccessDeniedError."""
        store = LocalStorage(tmp_path)
        mocker.patch("pathlib.Path.read_bytes", side_effect=PermissionError)
        with pytest.raises(StorageAccessDeniedError):
            store.read_bytes("a.json")

    @pytest.mark.parametrize("key", ["../escape", "a/../../b", "/abs", "a//b"])
    def test_rejects_escaping_keys(self, tmp_path, key):
        """Keys cannot escape the project directory."""
        with pytest.raises(StorageError):
            LocalStorage(tmp_path / "project").write_bytes(key, b"x")


class TestS3Storage:
    """Tests for S3Storage with a mocked client."""

    @pytest.fixture()
    def client(self, mocker):
        """Mock boto3 S3 client."""
        return mocker.MagicMock()

    def test_read_write_use_prefix(self, client):
        """Keys are placed under the project prefix."""
        client.get_object.return_value = {"Body": io.BytesIO(b"data")}
        store = S3Storage("bucket", "projects/p1/", client=client)

        assert store.uri == "s3://bucket/projects/p1"
        assert store.read_bytes("admin/project.json") == b"data"
        client.get_object.assert_called_once_with(
            Bucket="bucket", Key="projects/p1/admin/project.json"
        )
        store.write_bytes("labellers/alice/items.jsonl", b"x")
        client.put_object.assert_called_once_with(
            Bucket="bucket",
            Key="projects/p1/labellers/alice/items.jsonl",
            Body=b"x",
        )

    @pytest.mark.parametrize(
        "code,error",
        [
            ("AccessDenied", StorageAccessDeniedError),
            ("NoSuchKey", StorageNotFoundError),
            ("InternalError", StorageError),
        ],
    )
    def test_read_errors_translated(self, client, code, error):
        """S3 errors map to Laurium storage errors."""
        client.get_object.side_effect = _client_error(code, "GetObject")
        with pytest.raises(error):
            S3Storage("bucket", "p", client=client).read_bytes("a.json")

    def test_exists(self, client):
        """Missing objects return False; access denied raises."""
        store = S3Storage("bucket", "p", client=client)
        assert store.exists("a.json")
        client.head_object.side_effect = _client_error("404", "HeadObject")
        assert not store.exists("a.json")
        client.head_object.side_effect = _client_error("403", "HeadObject")
        with pytest.raises(StorageAccessDeniedError):
            store.exists("a.json")

    def test_list_and_delete(self, client):
        """Listing strips the project prefix and delete batches keys."""
        paginator = client.get_paginator.return_value
        paginator.paginate.return_value = [
            {"Contents": [{"Key": "p/labellers/a/x.json"}]},
            {"Contents": [{"Key": "p/labellers/a/y.json"}]},
        ]
        store = S3Storage("bucket", "p", client=client)
        assert store.list("labellers/a/") == [
            "labellers/a/x.json",
            "labellers/a/y.json",
        ]
        paginator.paginate.assert_called_with(
            Bucket="bucket", Prefix="p/labellers/a/"
        )
        store.delete_prefix("labellers/a/")
        client.delete_objects.assert_called_once_with(
            Bucket="bucket",
            Delete={
                "Objects": [
                    {"Key": "p/labellers/a/x.json"},
                    {"Key": "p/labellers/a/y.json"},
                ]
            },
        )


def test_storage_from_uri(tmp_path):
    """URIs select the right backend."""
    s3 = storage_from_uri("s3://bucket/some/prefix")
    assert isinstance(s3, S3Storage)
    assert (s3.bucket, s3.prefix) == ("bucket", "some/prefix")
    local = storage_from_uri(tmp_path)
    assert isinstance(local, LocalStorage)
    assert storage_from_uri(local) is local


@pytest.mark.parametrize(
    "labeller_id", ["alice", "Alice@Example.gov.uk", "a.b+c_d-1"]
)
def test_valid_labeller_ids(labeller_id):
    """Plain names and email addresses are valid labeller IDs."""
    assert validate_labeller_id(labeller_id) == labeller_id


@pytest.mark.parametrize(
    "labeller_id", ["", ".", "..", "../admin", "a/b", "a\\b", "a b", None]
)
def test_invalid_labeller_ids(labeller_id):
    """IDs that could escape a storage area are rejected."""
    with pytest.raises(InvalidLabellerIdError):
        validate_labeller_id(labeller_id)


def test_area_names_are_lowercase():
    """Labeller areas use the lowercased ID."""
    assert area_name("Alice@Example.gov.uk") == "alice@example.gov.uk"
    assert labeller_prefix("Bob") == "labellers/bob/"


@pytest.mark.parametrize("item_id", ["1", "a/b", "../x", "ünï cødé", "?" * 3])
def test_item_keys_are_safe_and_reversible(item_id):
    """Item keys contain only safe characters and decode back."""
    key = item_key(item_id)
    assert "/" not in key and ".." not in key and "=" not in key
    assert item_id_from_key(key) == item_id
