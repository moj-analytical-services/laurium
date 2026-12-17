"""Read and write a labelling job's files locally or in S3."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Any, Protocol

import boto3
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)

_S3_SCHEME = "s3://"
_NOT_FOUND_CODES = {"404", "NoSuchKey", "NotFound"}
# S3 answers a conditional create with 412 if the key exists, or 409 if
# another conditional write to the same key is in progress.
_ALREADY_EXISTS_CODES = {"PreconditionFailed", "ConditionalRequestConflict"}


class Storage(Protocol):
    """Files under a labelling location, addressed by ``/``-separated keys."""

    def read(self, key: str) -> bytes:
        """Return the contents of ``key``."""
        ...

    def write_new(self, key: str, data: bytes) -> None:
        """Create ``key``; raise `FileExistsError` if it already exists."""
        ...

    def exists(self, key: str) -> bool:
        """Return whether ``key`` exists."""
        ...

    def list(self, prefix: str) -> list[str]:
        """Return every key starting with ``prefix``, sorted."""
        ...


class LocalStorage:
    """A labelling location in a local directory."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def read(self, key: str) -> bytes:
        """Return the contents of ``key``."""
        return (self.root / key).read_bytes()

    def write_new(self, key: str, data: bytes) -> None:
        """Create ``key``; raise `FileExistsError` if it already exists.

        The data is written to a hidden temporary file first and then
        linked into place, so readers never see a partly written file.
        """
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=".tmp-", delete=False
        ) as file:
            file.write(data)
        try:
            os.link(file.name, path)
        finally:
            os.unlink(file.name)

    def exists(self, key: str) -> bool:
        """Return whether ``key`` exists."""
        return (self.root / key).is_file()

    def list(self, prefix: str) -> list[str]:
        """Return every key starting with ``prefix``, sorted."""
        keys = (
            path.relative_to(self.root).as_posix()
            for path in self.root.rglob("*")
            if path.is_file()
        )
        return sorted(key for key in keys if key.startswith(prefix))


class S3Storage:
    """A labelling location under an S3 prefix."""

    def __init__(self, bucket: str, prefix: str, client: Any) -> None:
        self.bucket = bucket
        self.prefix = f"{prefix}/" if prefix else ""
        self.client = client

    def read(self, key: str) -> bytes:
        """Return the contents of ``key``."""
        response = self.client.get_object(
            Bucket=self.bucket, Key=self.prefix + key
        )
        return response["Body"].read()

    def write_new(self, key: str, data: bytes) -> None:
        """Create ``key``; raise `FileExistsError` if it already exists."""
        try:
            self.client.put_object(
                Bucket=self.bucket,
                Key=self.prefix + key,
                Body=data,
                IfNoneMatch="*",
            )
        except ClientError as exc:
            if _error_code(exc) in _ALREADY_EXISTS_CODES:
                raise FileExistsError(key) from exc
            raise

    def exists(self, key: str) -> bool:
        """Return whether ``key`` exists."""
        try:
            self.client.head_object(Bucket=self.bucket, Key=self.prefix + key)
        except ClientError as exc:
            if _error_code(exc) in _NOT_FOUND_CODES:
                logger.debug(f"s3 key not found key={key}")
                return False
            raise
        return True

    def list(self, prefix: str) -> list[str]:
        """Return every key starting with ``prefix``, sorted."""
        paginator = self.client.get_paginator("list_objects_v2")
        keys = []
        for page in paginator.paginate(
            Bucket=self.bucket, Prefix=self.prefix + prefix
        ):
            for item in page.get("Contents", []):
                keys.append(item["Key"].removeprefix(self.prefix))
        return sorted(keys)


def open_storage(location: str | Path, s3_client: Any = None) -> Storage:
    """Open a labelling location.

    Parameters
    ----------
    location : str or Path
        An S3 prefix such as ``s3://bucket/jobs/reviews``, or a local
        directory.
    s3_client : optional
        A ``boto3`` S3 client to use; one is created from the standard AWS
        credential chain if not given.

    Returns
    -------
    Storage
        The storage for that location.

    Raises
    ------
    ValueError
        If an S3 location has no bucket name.
    """
    if isinstance(location, str) and location.startswith(_S3_SCHEME):
        bucket, _, prefix = location.removeprefix(_S3_SCHEME).partition("/")
        if not bucket:
            raise ValueError("S3 location has no bucket name")
        client = s3_client if s3_client is not None else boto3.client("s3")
        logger.info(f"labelling location opened kind=s3 bucket={bucket}")
        return S3Storage(bucket, prefix.strip("/"), client)
    logger.info("labelling location opened kind=local")
    return LocalStorage(Path(location))


def _error_code(exc: ClientError) -> str:
    return str(exc.response.get("Error", {}).get("Code", ""))
