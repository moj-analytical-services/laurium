"""Read and write small JSON documents at local paths or S3 URIs."""

import json
import os
import tempfile
from pathlib import Path
from typing import Any

import boto3


def join(location: str | Path, *parts: str) -> str:
    """Join path parts onto a local directory or an ``s3://`` prefix."""
    base = str(location)
    if _is_s3(base):
        return "/".join([base.rstrip("/"), *parts])
    return str(Path(base, *parts))


def exists(location: str) -> bool:
    """Return whether a document exists at `location`."""
    if _is_s3(location):
        bucket, key = _split_s3(location)
        response = boto3.client("s3").list_objects_v2(
            Bucket=bucket, Prefix=key, MaxKeys=1
        )
        return any(obj["Key"] == key for obj in response.get("Contents", []))
    return Path(location).exists()


def read_json(location: str) -> Any:
    """Read a JSON document from `location`."""
    if _is_s3(location):
        bucket, key = _split_s3(location)
        body = boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"]
        return json.loads(body.read().decode("utf-8"))
    return json.loads(Path(location).read_text(encoding="utf-8"))


def write_json(location: str, data: Any) -> None:
    """Write `data` as JSON to `location`, replacing any existing document.

    Local writes go via a temporary file so that a crash mid-write never
    leaves a truncated document behind.
    """
    text = json.dumps(data, indent=1)
    if _is_s3(location):
        bucket, key = _split_s3(location)
        boto3.client("s3").put_object(
            Bucket=bucket, Key=key, Body=text.encode("utf-8")
        )
        return
    path = Path(location)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _is_s3(location: str) -> bool:
    return location.startswith("s3://")


def _split_s3(location: str) -> tuple[str, str]:
    bucket, _, key = location.removeprefix("s3://").partition("/")
    return bucket, key
