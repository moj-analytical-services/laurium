"""Tests for src/laurium/labelling/storage.py."""

from __future__ import annotations

from unittest.mock import MagicMock

import boto3
import pytest
from botocore.exceptions import ClientError
from botocore.stub import Stubber

from laurium.labelling.storage import LocalStorage, S3Storage, open_storage


def test_written_key_reads_back(storage):
    """A written key reads back with the same contents."""
    storage.write_new("labels/ann/one.json", b"{}")

    assert storage.read("labels/ann/one.json") == b"{}"


def test_writing_existing_key_raises_and_keeps_contents(storage):
    """Writing an existing key fails and leaves it unchanged."""
    storage.write_new("job.json", b"first")

    with pytest.raises(FileExistsError):
        storage.write_new("job.json", b"second")

    assert storage.read("job.json") == b"first"


def test_local_writes_leave_no_temporary_files(tmp_path):
    """Local writes, including refused ones, leave only the written keys."""
    storage = LocalStorage(tmp_path)
    storage.write_new("labels/ann/one.json", b"{}")
    with pytest.raises(FileExistsError):
        storage.write_new("labels/ann/one.json", b"{}")

    assert storage.list("") == ["labels/ann/one.json"]


def test_s3_conditional_write_matches_the_s3_api():
    """The S3 write passes parameters the installed botocore accepts."""
    client = boto3.client(
        "s3",
        region_name="eu-west-2",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    expected = {
        "Bucket": "bucket",
        "Key": "jobs/one/job.json",
        "Body": b"{}",
        "IfNoneMatch": "*",
    }
    with Stubber(client) as stubber:
        stubber.add_response("put_object", {}, expected)
        S3Storage("bucket", "jobs/one", client).write_new("job.json", b"{}")
        stubber.assert_no_pending_responses()


def test_exists_reports_written_keys_only(storage):
    """Only written keys exist."""
    storage.write_new("job.json", b"{}")

    assert storage.exists("job.json")
    assert not storage.exists("other.json")


def test_list_returns_sorted_keys_under_prefix(storage):
    """Listing returns only keys under the prefix, sorted."""
    for key in ["labels/b/2", "labels/a/1", "labels/b/1", "job.json"]:
        storage.write_new(key, b"")

    assert storage.list("labels/") == [
        "labels/a/1",
        "labels/b/1",
        "labels/b/2",
    ]


def test_list_of_empty_location_is_empty(storage):
    """Listing an empty location returns nothing."""
    assert storage.list("labels/") == []


def test_s3_location_keeps_keys_under_its_prefix(fake_s3):
    """S3 keys are written under the location's prefix."""
    storage = open_storage("s3://bucket/jobs/reviews/", s3_client=fake_s3)

    storage.write_new("job.json", b"{}")

    assert list(fake_s3.objects) == [("bucket", "jobs/reviews/job.json")]
    assert isinstance(storage, S3Storage)


def test_s3_location_at_bucket_root_has_no_prefix(fake_s3):
    """An S3 location at a bucket root writes keys at the root."""
    storage = open_storage("s3://bucket", s3_client=fake_s3)

    storage.write_new("job.json", b"{}")

    assert list(fake_s3.objects) == [("bucket", "job.json")]


def test_s3_location_without_bucket_raises():
    """An S3 location with no bucket is rejected."""
    with pytest.raises(ValueError, match="no bucket"):
        open_storage("s3:///jobs", s3_client=MagicMock())


def test_local_location_opens_directory(tmp_path):
    """A local path opens local storage at that directory."""
    storage = open_storage(tmp_path)

    assert isinstance(storage, LocalStorage)
    assert storage.root == tmp_path


def test_s3_conflicting_write_raises_file_exists(client_error):
    """A conflicting S3 conditional write counts as the key existing."""
    client = MagicMock()
    client.put_object.side_effect = client_error("ConditionalRequestConflict")

    with pytest.raises(FileExistsError):
        S3Storage("bucket", "", client).write_new("job.json", b"{}")


def test_s3_write_error_is_raised(client_error):
    """Other S3 write errors are raised."""
    client = MagicMock()
    client.put_object.side_effect = client_error("AccessDenied")

    with pytest.raises(ClientError):
        S3Storage("bucket", "", client).write_new("job.json", b"{}")


def test_s3_exists_error_other_than_not_found_is_raised(client_error):
    """S3 errors other than not found are raised when checking a key."""
    client = MagicMock()
    client.head_object.side_effect = client_error("403")

    with pytest.raises(ClientError):
        S3Storage("bucket", "", client).exists("job.json")
