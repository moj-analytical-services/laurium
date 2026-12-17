"""Test reading and writing labelling files locally and on S3."""

import io
import json
import os

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from laurium.labelling import storage


class _NoSuchKeyError(Exception):
    pass


@pytest.fixture
def s3(mocker):
    """Patch the S3 client used by storage with a mock."""
    client = mocker.MagicMock()
    client.exceptions.NoSuchKey = _NoSuchKeyError
    mocker.patch("laurium.labelling.storage._s3_client", return_value=client)
    return client


def _client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code}}, "HeadObject")


@pytest.mark.parametrize(
    "root, parts, expected",
    [
        ("s3://bucket/prefix", ("a", "b.csv"), "s3://bucket/prefix/a/b.csv"),
        ("s3://bucket/prefix/", ("a.csv",), "s3://bucket/prefix/a.csv"),
        ("s3://bucket", ("a.csv",), "s3://bucket/a.csv"),
    ],
)
def test_join_path_s3(root, parts, expected):
    """S3 paths are joined with single slashes."""
    assert storage.join_path(root, *parts) == expected


def test_join_path_local(tmp_path):
    """Local paths are joined with the OS separator."""
    assert storage.join_path(tmp_path, "a", "b.csv") == str(
        tmp_path / "a" / "b.csv"
    )


def test_local_bytes_round_trip_creates_parents(tmp_path):
    """Writing creates parent folders and leaves no temporary file."""
    path = tmp_path / "x" / "y" / "data.bin"
    assert not storage.exists(path)
    storage.write_bytes(path, b"one")
    storage.write_bytes(path, b"two")
    assert storage.read_bytes(path) == b"two"
    assert storage.exists(str(path))
    assert [p.name for p in path.parent.iterdir()] == ["data.bin"]


def test_local_read_missing_raises(tmp_path):
    """Reading a missing local file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        storage.read_bytes(tmp_path / "missing.csv")


def test_local_csv_round_trip_keeps_text(tmp_path):
    """CSV values come back as strings, with empty cells as ""."""
    df = pd.DataFrame(
        {
            "id": ["007", "2", "3"],
            "value": ["NA", None, "null"],
            "number": [1, 2, 3],
            "text": ['a, "quoted"\nline', "", "None"],
        }
    )
    path = tmp_path / "data.csv"
    storage.write_csv(path, df)
    result = storage.read_csv(path)
    assert result.to_dict("list") == {
        "id": ["007", "2", "3"],
        "value": ["NA", "", "null"],
        "number": ["1", "2", "3"],
        "text": ['a, "quoted"\nline', "", "None"],
    }


def test_local_json_round_trip(tmp_path):
    """JSON data survives a write and read."""
    data = {"a": [1, 2.5, None, True], "b": "é"}
    storage.write_json(tmp_path / "x.json", data)
    assert storage.read_json(tmp_path / "x.json") == data


def test_is_s3():
    """Only s3:// URIs are treated as S3."""
    assert storage.is_s3("s3://bucket/key")
    assert not storage.is_s3("bucket/key")
    assert not storage.is_s3("/tmp/s3://x")


def test_s3_write_bytes(s3):
    """Writes go to put_object with the bucket and key split out."""
    storage.write_bytes("s3://bucket/some/key.csv", b"data")
    s3.put_object.assert_called_once_with(
        Bucket="bucket", Key="some/key.csv", Body=b"data"
    )


def test_s3_read_bytes(s3):
    """Reads use get_object and return the body."""
    s3.get_object.return_value = {"Body": io.BytesIO(b"hello")}
    assert storage.read_bytes("s3://bucket/a/b.txt") == b"hello"
    s3.get_object.assert_called_once_with(Bucket="bucket", Key="a/b.txt")


def test_s3_read_missing_raises_file_not_found(s3):
    """A missing S3 key raises FileNotFoundError."""
    s3.get_object.side_effect = _NoSuchKeyError()
    with pytest.raises(FileNotFoundError):
        storage.read_bytes("s3://bucket/missing.csv")


def test_s3_csv_and_json_round_trip(s3):
    """CSV and JSON helpers work through the S3 client."""
    written = {}

    def put_object(Bucket, Key, Body):  # noqa: N803
        written[(Bucket, Key)] = Body

    def get_object(Bucket, Key):  # noqa: N803
        return {"Body": io.BytesIO(written[(Bucket, Key)])}

    s3.put_object.side_effect = put_object
    s3.get_object.side_effect = get_object

    df = pd.DataFrame({"a": ["01", ""], "b": ["x", "NA"]})
    storage.write_csv("s3://bkt/p/data.csv", df)
    pd.testing.assert_frame_equal(storage.read_csv("s3://bkt/p/data.csv"), df)

    storage.write_json("s3://bkt/p/m.json", {"k": [1, 2]})
    assert json.loads(written[("bkt", "p/m.json")]) == {"k": [1, 2]}
    assert storage.read_json("s3://bkt/p/m.json") == {"k": [1, 2]}


def test_s3_exists_true(s3):
    """exists() is True when head_object succeeds."""
    assert storage.exists("s3://bucket/key.csv")
    s3.head_object.assert_called_once_with(Bucket="bucket", Key="key.csv")


@pytest.mark.parametrize("code", ["404", "NoSuchKey"])
def test_s3_exists_false_on_not_found(s3, code):
    """exists() is False when S3 reports the key is missing."""
    s3.head_object.side_effect = _client_error(code)
    assert not storage.exists("s3://bucket/key.csv")


def test_s3_exists_reraises_other_errors(s3):
    """Other errors, e.g. access denied, are not hidden."""
    s3.head_object.side_effect = _client_error("403")
    with pytest.raises(ClientError):
        storage.exists("s3://bucket/key.csv")


@pytest.mark.parametrize("path", ["s3://", "s3://bucket", "s3://bucket/"])
def test_invalid_s3_paths(s3, path):
    """S3 paths need both a bucket and a key."""
    with pytest.raises(ValueError, match="Invalid S3 path"):
        storage.read_bytes(path)
    with pytest.raises(ValueError, match="Invalid S3 path"):
        storage.write_bytes(path, b"")


def test_local_update_bytes(tmp_path):
    """Updates see None for new files, then the current contents."""
    path = tmp_path / "sub" / "log.txt"
    seen = []

    def append(current):
        seen.append(current)
        return (current or b"") + b"x"

    storage.update_bytes(path, append)
    storage.update_bytes(path, append)
    assert seen == [None, b"x"]
    assert storage.read_bytes(path) == b"xx"


def test_s3_update_bytes_conditional_writes(s3):
    """New objects use IfNoneMatch and existing ones IfMatch their ETag."""
    s3.get_object.side_effect = _NoSuchKeyError()
    storage.update_bytes("s3://b/k", lambda current: b"new")
    s3.put_object.assert_called_with(
        Bucket="b", Key="k", Body=b"new", IfNoneMatch="*"
    )

    s3.get_object.side_effect = None
    s3.get_object.return_value = {"Body": io.BytesIO(b"old"), "ETag": '"e1"'}
    storage.update_bytes("s3://b/k", lambda current: current + b"+")
    s3.put_object.assert_called_with(
        Bucket="b", Key="k", Body=b"old+", IfMatch='"e1"'
    )


@pytest.mark.parametrize(
    "code", ["PreconditionFailed", "ConditionalRequestConflict", "NoSuchKey"]
)
def test_s3_update_bytes_retries_on_conflict(s3, code):
    """A conflicting change is retried against the latest contents."""
    s3.get_object.side_effect = [
        {"Body": io.BytesIO(b"v1"), "ETag": '"1"'},
        {"Body": io.BytesIO(b"v2"), "ETag": '"2"'},
    ]
    s3.put_object.side_effect = [_client_error(code), None]
    storage.update_bytes("s3://b/k", lambda current: current + b"+")
    assert s3.put_object.call_count == 2
    s3.put_object.assert_called_with(
        Bucket="b", Key="k", Body=b"v2+", IfMatch='"2"'
    )


def test_s3_update_bytes_gives_up_after_repeated_conflicts(s3):
    """Persistent conflicts raise rather than looping forever."""
    s3.get_object.side_effect = lambda **kwargs: {
        "Body": io.BytesIO(b"v"),
        "ETag": '"1"',
    }
    s3.put_object.side_effect = _client_error("PreconditionFailed")
    with pytest.raises(RuntimeError, match="being changed"):
        storage.update_bytes("s3://b/k", lambda current: current)
    assert s3.put_object.call_count == storage.MAX_UPDATE_ATTEMPTS


def test_s3_update_bytes_reraises_other_errors(s3):
    """Errors other than conflicts are not retried."""
    s3.get_object.return_value = {"Body": io.BytesIO(b"v"), "ETag": '"1"'}
    s3.put_object.side_effect = _client_error("AccessDenied")
    with pytest.raises(ClientError):
        storage.update_bytes("s3://b/k", lambda current: current)
    assert s3.put_object.call_count == 1


def test_local_write_keeps_existing_permissions(tmp_path):
    """Replacing a file keeps permissions granted to others."""
    path = tmp_path / "labels.csv"
    storage.write_bytes(path, b"a")
    path.chmod(0o640)
    storage.update_bytes(path, lambda current: current + b"b")
    assert path.read_bytes() == b"ab"
    assert path.stat().st_mode & 0o777 == 0o640


def test_local_write_uses_default_permissions(tmp_path):
    """New files get the usual permissions, not owner-only ones."""
    umask = os.umask(0o022)
    try:
        storage.write_bytes(tmp_path / "new.csv", b"a")
    finally:
        os.umask(umask)
    assert (tmp_path / "new.csv").stat().st_mode & 0o777 == 0o644


def test_create_bytes_refuses_existing_file(tmp_path):
    """An existing file is never overwritten."""
    path = tmp_path / "claim"
    storage.create_bytes(path, b"mine")
    with pytest.raises(FileExistsError):
        storage.create_bytes(path, b"theirs")
    assert path.read_bytes() == b"mine"
