"""Storage backends for labelling projects (local directory or S3).

A project is a tree of small objects under one root location. Keys are
``/``-separated paths relative to that root (see the storage layout contract).
Every write replaces a whole object, so concurrent writes to different keys
never interfere.
"""

import io
import json
import os
import tempfile
import urllib.parse
from abc import ABC, abstractmethod
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from laurium.labelling import LabellingError

DEFAULT_MAX_WORKERS = 16

_ACCESS_CODES = {"AccessDenied", "403", "AllAccessDisabled", "Forbidden"}
_MISSING_CODES = {"NoSuchKey", "404", "NotFound", "NoSuchBucket"}


class StorageAccessError(LabellingError):
    """The current user may not access part of the project location."""


class StorageNotFoundError(LabellingError):
    """A required object does not exist in the project location."""


def encode_record_id(record_id: str) -> str:
    """Encode a record id as a single safe path segment.

    Parameters
    ----------
    record_id : str
        Any record identifier.

    Returns
    -------
    str
        Percent-encoded id with no ``/`` that is never ``.`` or ``..``.
    """
    encoded = urllib.parse.quote(record_id, safe="")
    if encoded in {"", ".", ".."}:
        encoded = "%" + encoded.replace(".", "%2E")
    return encoded


def decode_record_id(encoded: str) -> str:
    """Reverse :func:`encode_record_id`.

    Parameters
    ----------
    encoded : str
        Encoded id.

    Returns
    -------
    str
        The original record id.
    """
    if encoded.startswith("%") and encoded[1:] in {"", "%2E", "%2E%2E"}:
        encoded = encoded[1:]
    return urllib.parse.unquote(encoded)


def _check_key(key: str) -> str:
    parts = PurePosixPath(key).parts
    if not parts or key.startswith("/") or ".." in parts:
        raise LabellingError(f"Invalid storage key {key!r}.")
    return key


def _access_error(location: str) -> StorageAccessError:
    return StorageAccessError(
        f"You don't have access to this project at {location}. Please ask "
        "your coordinator to grant you access."
    )


def _missing_error(location: str, key: str) -> StorageNotFoundError:
    return StorageNotFoundError(
        f"'{key}' was not found in the project at {location}. Check the "
        "project location, or ask your coordinator."
    )


class ProjectStore(ABC):
    """Minimal object store rooted at one project location.

    Parameters
    ----------
    location : str
        Root of the project.
    """

    def __init__(self, location: str) -> None:
        self.location = location.rstrip("/") or location

    @abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """Return the contents of ``key``."""

    @abstractmethod
    def write_bytes(self, key: str, data: bytes) -> None:
        """Replace the contents of ``key`` with ``data``."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return whether ``key`` exists."""

    @abstractmethod
    def list(self, prefix: str) -> list[str]:
        """Return sorted keys under the directory ``prefix``."""

    def read_many(
        self, keys: Iterable[str], max_workers: int = DEFAULT_MAX_WORKERS
    ) -> dict[str, bytes]:
        """Read many keys concurrently.

        Parameters
        ----------
        keys : iterable of str
            Keys to read.
        max_workers : int, default 16
            Maximum number of concurrent reads.

        Returns
        -------
        dict[str, bytes]
            Key mapped to contents.
        """
        keys = list(keys)
        if not keys:
            return {}
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return dict(
                zip(keys, pool.map(self.read_bytes, keys), strict=True)
            )

    def read_json(self, key: str) -> Any:
        """Read and parse a JSON object.

        Parameters
        ----------
        key : str
            Key to read.

        Returns
        -------
        Any
            Parsed JSON.
        """
        return json.loads(self.read_bytes(key))

    def write_json(self, key: str, obj: Any) -> None:
        """Serialise ``obj`` as JSON and write it to ``key``.

        Parameters
        ----------
        key : str
            Key to write.
        obj : Any
            JSON-compatible object.
        """
        data = json.dumps(obj, ensure_ascii=False, indent=2)
        self.write_bytes(key, data.encode("utf-8"))

    def read_parquet(self, key: str) -> pd.DataFrame:
        """Read a Parquet table.

        Parameters
        ----------
        key : str
            Key to read.

        Returns
        -------
        pandas.DataFrame
            The table.
        """
        return pd.read_parquet(io.BytesIO(self.read_bytes(key)))

    def write_parquet(self, key: str, df: pd.DataFrame) -> None:
        """Write a DataFrame as Parquet.

        Parameters
        ----------
        key : str
            Key to write.
        df : pandas.DataFrame
            Table to write; the index is not stored.
        """
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        self.write_bytes(key, buffer.getvalue())


class LocalStore(ProjectStore):
    """Project store backed by a local directory.

    Parameters
    ----------
    location : str
        Directory path; created on first write.
    """

    def __init__(self, location: str) -> None:
        super().__init__(location)
        self.root = Path(self.location)

    def _path(self, key: str) -> Path:
        return self.root.joinpath(*PurePosixPath(_check_key(key)).parts)

    def read_bytes(self, key: str) -> bytes:
        """Return the contents of ``key``."""
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            raise _missing_error(self.location, key) from None
        except PermissionError:
            raise _access_error(self.location) from None

    def write_bytes(self, key: str, data: bytes) -> None:
        """Atomically replace the contents of ``key`` with ``data``."""
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        except PermissionError:
            raise _access_error(self.location) from None

    def exists(self, key: str) -> bool:
        """Return whether ``key`` exists."""
        return self._path(key).is_file()

    def list(self, prefix: str) -> list[str]:
        """Return sorted keys under the directory ``prefix``."""
        base = self._path(prefix)
        if not base.is_dir():
            return []
        try:
            return sorted(
                p.relative_to(self.root).as_posix()
                for p in base.rglob("*")
                if p.is_file() and not p.name.startswith(".tmp-")
            )
        except PermissionError:
            raise _access_error(self.location) from None


class S3Store(ProjectStore):
    """Project store backed by an S3 prefix.

    Parameters
    ----------
    location : str
        ``s3://bucket/prefix`` URI.
    client : optional
        A boto3 S3 client; created with default credentials if omitted.
    """

    def __init__(self, location: str, client: Any = None) -> None:
        super().__init__(location)
        parsed = urllib.parse.urlparse(self.location)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise LabellingError(
                f"Invalid S3 location {location!r}; expected "
                "s3://bucket/prefix."
            )
        self.bucket = parsed.netloc
        self.prefix = parsed.path.strip("/")
        if client is None:
            import boto3

            client = boto3.client("s3")
        self.client = client

    def _key(self, key: str) -> str:
        key = _check_key(key)
        return f"{self.prefix}/{key}" if self.prefix else key

    def _translate(self, exc: Exception, key: str) -> Exception:
        from botocore.exceptions import ClientError, NoCredentialsError

        if isinstance(exc, NoCredentialsError):
            return LabellingError(
                "No AWS credentials were found. Run this on the Analytical "
                "Platform or configure AWS credentials."
            )
        if isinstance(exc, ClientError):
            code = str(exc.response.get("Error", {}).get("Code", ""))
            if code in _ACCESS_CODES:
                return _access_error(self.location)
            if code in _MISSING_CODES:
                return _missing_error(self.location, key)
        return exc

    def read_bytes(self, key: str) -> bytes:
        """Return the contents of ``key``."""
        try:
            response = self.client.get_object(
                Bucket=self.bucket, Key=self._key(key)
            )
            return response["Body"].read()
        except Exception as exc:
            raise self._translate(exc, key) from None

    def write_bytes(self, key: str, data: bytes) -> None:
        """Replace the contents of ``key`` with ``data`` in one PUT."""
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=self._key(key), Body=data
            )
        except Exception as exc:
            raise self._translate(exc, key) from None

    def exists(self, key: str) -> bool:
        """Return whether ``key`` exists."""
        try:
            self.client.head_object(Bucket=self.bucket, Key=self._key(key))
        except Exception as exc:
            translated = self._translate(exc, key)
            if isinstance(translated, StorageNotFoundError):
                return False
            raise translated from None
        return True

    def list(self, prefix: str) -> list[str]:
        """Return sorted keys under the directory ``prefix``."""
        full_prefix = self._key(prefix).rstrip("/") + "/"
        strip = len(self.prefix) + 1 if self.prefix else 0
        try:
            pages = self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=full_prefix
            )
            return sorted(
                obj["Key"][strip:]
                for page in pages
                for obj in page.get("Contents", [])
            )
        except Exception as exc:
            raise self._translate(exc, prefix) from None


def open_store(location: str, client: Any = None) -> ProjectStore:
    """Return the store for a project location.

    Parameters
    ----------
    location : str
        ``s3://bucket/prefix`` or a local directory path.
    client : optional
        boto3 S3 client to use for S3 locations.

    Returns
    -------
    ProjectStore
        :class:`S3Store` for ``s3://`` locations, else :class:`LocalStore`.
    """
    if not isinstance(location, str) or not location.strip():
        raise LabellingError("The project location must be a non-empty path.")
    if location.startswith("s3://"):
        return S3Store(location, client=client)
    return LocalStore(location)
