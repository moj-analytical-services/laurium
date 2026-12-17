"""Local and S3 storage for labelling projects.

Keys are ``/``-separated paths relative to the project root, for example
``labellers/alice/items.jsonl``.
"""

import base64
import os
import re
import tempfile
from pathlib import Path
from typing import Protocol, runtime_checkable

from laurium.labelling.errors import (
    InvalidLabellerIdError,
    StorageAccessDeniedError,
    StorageError,
    StorageNotFoundError,
)

_LABELLER_ID_PATTERN = re.compile(r"^[A-Za-z0-9._@+-]+$")
_MAX_LABELLER_ID_LENGTH = 254


@runtime_checkable
class Storage(Protocol):
    """Byte storage rooted at a project location."""

    uri: str

    def read_bytes(self, key: str) -> bytes:
        """Read the object at ``key``."""

    def write_bytes(self, key: str, data: bytes) -> None:
        """Write ``data`` to ``key``, replacing any existing object."""

    def exists(self, key: str) -> bool:
        """Return whether ``key`` exists."""

    def list(self, prefix: str) -> list[str]:
        """List all keys under ``prefix``, recursively."""

    def delete_prefix(self, prefix: str) -> None:
        """Delete every key under ``prefix``."""


def _check_key(key: str) -> str:
    parts = key.split("/")
    if key.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise StorageError(f"Invalid storage key: {key!r}")
    return key


class LocalStorage:
    """Storage in a local directory.

    Parameters
    ----------
    root : str or pathlib.Path
        The project directory.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root).expanduser().resolve()
        self.uri = str(self.root)

    def _path(self, key: str) -> Path:
        path = (self.root / _check_key(key)).resolve()
        if not path.is_relative_to(self.root):
            raise StorageError(f"Invalid storage key: {key!r}")
        return path

    def read_bytes(self, key: str) -> bytes:
        """Read the file at ``key``.

        Parameters
        ----------
        key : str
            The storage key.

        Returns
        -------
        bytes
            The file contents.
        """
        try:
            return self._path(key).read_bytes()
        except FileNotFoundError:
            raise StorageNotFoundError(f"Not found: {key}") from None
        except PermissionError:
            raise StorageAccessDeniedError(f"Access denied: {key}") from None

    def write_bytes(self, key: str, data: bytes) -> None:
        """Atomically write ``data`` to the file at ``key``.

        Parameters
        ----------
        key : str
            The storage key.
        data : bytes
            The contents to write.
        """
        path = self._path(key)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                os.replace(tmp, path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        except PermissionError:
            raise StorageAccessDeniedError(f"Access denied: {key}") from None
        except OSError as exc:
            raise StorageError(
                f"Could not write {key}: {exc.strerror}"
            ) from None

    def exists(self, key: str) -> bool:
        """Return whether a file exists at ``key``.

        Parameters
        ----------
        key : str
            The storage key.

        Returns
        -------
        bool
            True if the file exists.
        """
        return self._path(key).is_file()

    def list(self, prefix: str) -> list[str]:
        """List all files under ``prefix``.

        Parameters
        ----------
        prefix : str
            A key prefix ending in ``/``, or ``""`` for the whole project.

        Returns
        -------
        list[str]
            Sorted keys relative to the project root.
        """
        base = self._path(prefix.rstrip("/")) if prefix else self.root
        if not base.is_dir():
            return []
        return sorted(
            p.relative_to(self.root).as_posix()
            for p in base.rglob("*")
            if p.is_file() and not p.name.startswith(".tmp-")
        )

    def delete_prefix(self, prefix: str) -> None:
        """Delete every file under ``prefix``.

        Parameters
        ----------
        prefix : str
            A key prefix ending in ``/``, or ``""`` for the whole project.
        """
        for key in self.list(prefix):
            self._path(key).unlink()
        base = self._path(prefix.rstrip("/")) if prefix else self.root
        if base.is_dir():
            dirs = sorted(
                (p for p in base.rglob("*") if p.is_dir()),
                key=lambda p: len(p.parts),
                reverse=True,
            )
            for d in [*dirs, base]:
                if d != self.root and not any(d.iterdir()):
                    d.rmdir()


class S3Storage:
    """Storage under an S3 prefix, using the caller's own AWS credentials.

    Parameters
    ----------
    bucket : str
        The S3 bucket.
    prefix : str
        The project prefix within the bucket.
    client : optional
        A boto3 S3 client; one is created from the default credential chain
        if not given.
    """

    def __init__(self, bucket: str, prefix: str, client=None):
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.uri = f"s3://{bucket}/{self.prefix}".rstrip("/")
        self._client = client

    @property
    def client(self):
        """Return the boto3 S3 client, creating it on first use."""
        if self._client is None:
            import boto3

            self._client = boto3.client("s3")
        return self._client

    def _full_key(self, key: str) -> str:
        key = _check_key(key) if key else ""
        return f"{self.prefix}/{key}" if self.prefix else key

    def _translate(self, exc: Exception, key: str) -> StorageError:
        code = str(
            getattr(exc, "response", {}).get("Error", {}).get("Code", "")
        )
        if code in ("AccessDenied", "403", "Forbidden"):
            return StorageAccessDeniedError(f"Access denied: {key}")
        if code in ("NoSuchKey", "404", "NotFound", "NoSuchBucket"):
            return StorageNotFoundError(f"Not found: {key}")
        return StorageError(f"Storage error ({code or 'unknown'}): {key}")

    def read_bytes(self, key: str) -> bytes:
        """Read the object at ``key``.

        Parameters
        ----------
        key : str
            The storage key.

        Returns
        -------
        bytes
            The object contents.
        """
        try:
            response = self.client.get_object(
                Bucket=self.bucket, Key=self._full_key(key)
            )
            return response["Body"].read()
        except Exception as exc:
            raise self._translate(exc, key) from None

    def write_bytes(self, key: str, data: bytes) -> None:
        """Write ``data`` to the object at ``key``.

        Parameters
        ----------
        key : str
            The storage key.
        data : bytes
            The contents to write.
        """
        try:
            self.client.put_object(
                Bucket=self.bucket, Key=self._full_key(key), Body=data
            )
        except Exception as exc:
            raise self._translate(exc, key) from None

    def exists(self, key: str) -> bool:
        """Return whether an object exists at ``key``.

        Parameters
        ----------
        key : str
            The storage key.

        Returns
        -------
        bool
            True if the object exists.
        """
        try:
            self.client.head_object(
                Bucket=self.bucket, Key=self._full_key(key)
            )
            return True
        except Exception as exc:
            error = self._translate(exc, key)
            if isinstance(error, StorageNotFoundError):
                return False
            raise error from None

    def list(self, prefix: str) -> list[str]:
        """List all objects under ``prefix``.

        Parameters
        ----------
        prefix : str
            A key prefix ending in ``/``, or ``""`` for the whole project.

        Returns
        -------
        list[str]
            Sorted keys relative to the project prefix.
        """
        full = self._full_key(prefix.rstrip("/"))
        full = f"{full}/" if full else ""
        root = f"{self.prefix}/" if self.prefix else ""
        keys = []
        try:
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=self.bucket, Prefix=full):
                keys.extend(
                    obj["Key"][len(root) :] for obj in page.get("Contents", [])
                )
        except Exception as exc:
            raise self._translate(exc, prefix) from None
        return sorted(keys)

    def delete_prefix(self, prefix: str) -> None:
        """Delete every object under ``prefix``.

        Parameters
        ----------
        prefix : str
            A key prefix ending in ``/``, or ``""`` for the whole project.
        """
        keys = self.list(prefix)
        for i in range(0, len(keys), 1000):
            batch = [{"Key": self._full_key(k)} for k in keys[i : i + 1000]]
            try:
                self.client.delete_objects(
                    Bucket=self.bucket, Delete={"Objects": batch}
                )
            except Exception as exc:
                raise self._translate(exc, prefix) from None


def storage_from_uri(uri: "str | Path | Storage") -> Storage:
    """Create storage for a project location.

    Parameters
    ----------
    uri : str, pathlib.Path or Storage
        ``s3://bucket/prefix`` for S3, otherwise a local directory. Storage
        instances are returned unchanged.

    Returns
    -------
    Storage
        Storage rooted at the location.
    """
    if isinstance(uri, Storage):
        return uri
    uri_str = str(uri)
    if uri_str.startswith("s3://"):
        bucket, _, prefix = uri_str[len("s3://") :].partition("/")
        if not bucket:
            raise ValueError(f"Invalid S3 URI: {uri_str}")
        return S3Storage(bucket, prefix)
    return LocalStorage(uri_str)


def validate_labeller_id(labeller_id: str) -> str:
    """Check a labeller ID is safe to use as a storage area name.

    Allowed characters are letters, digits and ``. _ @ + -`` so email
    addresses are valid IDs.

    Parameters
    ----------
    labeller_id : str
        The labeller ID.

    Returns
    -------
    str
        The ID, unchanged.

    Raises
    ------
    InvalidLabellerIdError
        If the ID is empty, too long, ``.``/``..`` or contains other
        characters such as path separators.
    """
    if (
        not isinstance(labeller_id, str)
        or labeller_id in (".", "..")
        or len(labeller_id) > _MAX_LABELLER_ID_LENGTH
        or not _LABELLER_ID_PATTERN.match(labeller_id)
    ):
        raise InvalidLabellerIdError(
            f"Invalid labeller ID {labeller_id!r}: use 1-254 letters, "
            "digits or . _ @ + - characters (for example an email address)."
        )
    return labeller_id


def area_name(labeller_id: str) -> str:
    """Return the storage area name for a labeller.

    Parameters
    ----------
    labeller_id : str
        The labeller ID.

    Returns
    -------
    str
        The validated, lowercased ID.
    """
    return validate_labeller_id(labeller_id).lower()


def labeller_prefix(labeller_id: str) -> str:
    """Return the storage prefix holding a labeller's data.

    Parameters
    ----------
    labeller_id : str
        The labeller ID.

    Returns
    -------
    str
        For example ``labellers/alice/``.
    """
    return f"labellers/{area_name(labeller_id)}/"


def item_key(item_id: str) -> str:
    """Encode an item ID as a file- and S3-safe key segment.

    Parameters
    ----------
    item_id : str
        The item ID.

    Returns
    -------
    str
        URL-safe base64 of the ID, without padding.
    """
    encoded = base64.urlsafe_b64encode(item_id.encode("utf-8"))
    return encoded.decode("ascii").rstrip("=")


def item_id_from_key(key: str) -> str:
    """Decode an item ID encoded with :func:`item_key`.

    Parameters
    ----------
    key : str
        The encoded key segment.

    Returns
    -------
    str
        The item ID.
    """
    padded = key + "=" * (-len(key) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")


PROJECT_KEY = "admin/project.json"
ADMIN_ITEMS_KEY = "admin/items.jsonl"
ASSIGNMENT_KEY = "admin/assignment.json"


def manifest_key(labeller_id: str) -> str:
    """Return the key of a labeller's manifest.

    Parameters
    ----------
    labeller_id : str
        The labeller ID.

    Returns
    -------
    str
        The manifest key.
    """
    return f"{labeller_prefix(labeller_id)}manifest.json"


def labeller_items_key(labeller_id: str) -> str:
    """Return the key of a labeller's assigned items.

    Parameters
    ----------
    labeller_id : str
        The labeller ID.

    Returns
    -------
    str
        The items key.
    """
    return f"{labeller_prefix(labeller_id)}items.jsonl"


def labels_prefix(labeller_id: str) -> str:
    """Return the prefix holding a labeller's saved labels.

    Parameters
    ----------
    labeller_id : str
        The labeller ID.

    Returns
    -------
    str
        The labels prefix.
    """
    return f"{labeller_prefix(labeller_id)}labels/"


def label_key(labeller_id: str, item_id: str) -> str:
    """Return the key of one labeller's label for one item.

    Parameters
    ----------
    labeller_id : str
        The labeller ID.
    item_id : str
        The item ID.

    Returns
    -------
    str
        The label key.
    """
    return f"{labels_prefix(labeller_id)}{item_key(item_id)}.json"
