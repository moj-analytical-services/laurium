"""Read and write labelling files on the local filesystem or Amazon S3."""

import io
import json
import os
import stat
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
from filelock import FileLock

_S3_PREFIX = "s3://"
# NoSuchKey: the object was deleted between reading and writing it
_S3_CONFLICT_CODES = {
    "PreconditionFailed",
    "ConditionalRequestConflict",
    "NoSuchKey",
}
MAX_UPDATE_ATTEMPTS = 5


def is_s3(path: str | Path) -> bool:
    """Return True if ``path`` is an ``s3://`` URI."""
    return str(path).startswith(_S3_PREFIX)


def join_path(root: str | Path, *parts: str) -> str:
    """Join path components for a local directory or an S3 prefix.

    Parameters
    ----------
    root : str or pathlib.Path
        Local directory or ``s3://bucket/prefix``.
    *parts : str
        Path components to append.

    Returns
    -------
    str
        The joined path.
    """
    if is_s3(root):
        return "/".join([str(root).rstrip("/"), *parts])
    return str(Path(root, *parts))


def _split_s3(path: str) -> tuple[str, str]:
    bucket, _, key = path[len(_S3_PREFIX) :].partition("/")
    if not bucket or not key:
        raise ValueError(f"Invalid S3 path {path!r}")
    return bucket, key


def _s3_client():
    import boto3

    return boto3.client("s3")


def read_bytes(path: str | Path) -> bytes:
    """Read a file's contents.

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.

    Returns
    -------
    bytes
        The file contents.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    """
    if is_s3(path):
        bucket, key = _split_s3(str(path))
        client = _s3_client()
        try:
            response = client.get_object(Bucket=bucket, Key=key)
        except client.exceptions.NoSuchKey as e:
            raise FileNotFoundError(path) from e
        return response["Body"].read()
    return Path(path).read_bytes()


def write_bytes(path: str | Path, data: bytes) -> None:
    """Write data to a file, creating local parent directories as needed.

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.
    data : bytes
        Contents to write.
    """
    if is_s3(path):
        bucket, key = _split_s3(str(path))
        _s3_client().put_object(Bucket=bucket, Key=key, Body=data)
        return
    _write_local(Path(path), data)


def _write_local(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a unique temporary file then rename, so an interrupted or
    # concurrent save can't leave a partly written file. The file is created
    # with the usual permissions (umask and any default ACLs apply), and a
    # replaced file keeps its mode, so access granted to others is preserved.
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        try:
            os.chmod(tmp, stat.S_IMODE(path.stat().st_mode))
        except FileNotFoundError:
            pass
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def update_bytes(
    path: str | Path, update: Callable[[bytes | None], bytes]
) -> None:
    """Atomically read, modify and write a file.

    Guards against lost updates when the same file is saved concurrently
    (e.g. a labeller with the app open in two tabs): local files are locked
    while being updated, and S3 objects are written conditionally and retried
    if they changed in the meantime.

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.
    update : Callable[[bytes | None], bytes]
        Function given the current contents (None if the file doesn't exist)
        and returning the new contents. May be called more than once.

    Raises
    ------
    RuntimeError
        If an S3 object keeps changing during the update.
    """
    if not is_s3(path):
        local = Path(path)
        local.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(local.with_name(f".{local.name}.lock"))):
            current = local.read_bytes() if local.exists() else None
            _write_local(local, update(current))
        return

    from botocore.exceptions import ClientError

    bucket, key = _split_s3(str(path))
    client = _s3_client()
    for _ in range(MAX_UPDATE_ATTEMPTS):
        try:
            response = client.get_object(Bucket=bucket, Key=key)
        except client.exceptions.NoSuchKey:
            current, condition = None, {"IfNoneMatch": "*"}
        else:
            current = response["Body"].read()
            condition = {"IfMatch": response["ETag"]}
        try:
            client.put_object(
                Bucket=bucket, Key=key, Body=update(current), **condition
            )
            return
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in _S3_CONFLICT_CODES:
                continue
            raise
    raise RuntimeError(
        f"Could not update {path}: it is being changed by someone else"
    )


def create_bytes(path: str | Path, data: bytes) -> None:
    """Write a file, failing if it already exists (atomically).

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.
    data : bytes
        Contents to write.

    Raises
    ------
    FileExistsError
        If the file already exists.
    """

    def create(current: bytes | None) -> bytes:
        if current is not None:
            raise FileExistsError(f"{path} already exists")
        return data

    update_bytes(path, create)


def exists(path: str | Path) -> bool:
    """Return True if the file exists.

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.

    Returns
    -------
    bool
        Whether the file exists.
    """
    if is_s3(path):
        from botocore.exceptions import ClientError

        bucket, key = _split_s3(str(path))
        try:
            _s3_client().head_object(Bucket=bucket, Key=key)
        except ClientError as e:
            if e.response.get("Error", {}).get("Code") in ("404", "NoSuchKey"):
                return False
            raise
        return True
    return Path(path).exists()


def csv_from_bytes(data: bytes) -> pd.DataFrame:
    """Parse CSV bytes with every column as text (empty cells as "")."""
    return pd.read_csv(
        io.BytesIO(data), dtype=str, keep_default_na=False, encoding="utf-8"
    )


def csv_to_bytes(df: pd.DataFrame) -> bytes:
    """Serialise a DataFrame as UTF-8 CSV bytes (without the index)."""
    return df.to_csv(index=False).encode("utf-8")


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read a CSV file with every column as text (empty cells as "").

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.

    Returns
    -------
    pd.DataFrame
        The file contents, with all values as strings.
    """
    return csv_from_bytes(read_bytes(path))


def write_csv(path: str | Path, df: pd.DataFrame) -> None:
    """Write a DataFrame to CSV (without the index).

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.
    df : pd.DataFrame
        Data to write.
    """
    write_bytes(path, csv_to_bytes(df))


def read_json(path: str | Path) -> Any:
    """Read a JSON file.

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.

    Returns
    -------
    Any
        The decoded JSON.
    """
    return json.loads(read_bytes(path).decode("utf-8"))


def write_json(path: str | Path, data: Any) -> None:
    """Write data as indented JSON.

    Parameters
    ----------
    path : str or pathlib.Path
        Local path or ``s3://`` URI.
    data : Any
        JSON-serialisable data.
    """
    write_bytes(path, json.dumps(data, indent=2).encode("utf-8"))
