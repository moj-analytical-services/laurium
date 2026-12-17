"""JSON helpers for reading and writing project storage."""

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable

from laurium.labelling.storage import Storage


def write_json(storage: Storage, key: str, data: Any) -> None:
    """Write ``data`` as JSON."""
    storage.write_bytes(key, json.dumps(data, indent=2).encode("utf-8"))


def read_json(storage: Storage, key: str) -> Any:
    """Read a JSON object."""
    return json.loads(storage.read_bytes(key).decode("utf-8"))


def write_jsonl(storage: Storage, key: str, rows: Iterable[dict]) -> None:
    """Write rows as JSON lines."""
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    storage.write_bytes(key, body.encode("utf-8"))


def read_jsonl(storage: Storage, key: str) -> list[dict]:
    """Read JSON lines."""
    text = storage.read_bytes(key).decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line]


def read_many_json(storage: Storage, keys: list[str]) -> list[Any]:
    """Read many JSON objects concurrently, preserving order."""
    if len(keys) < 2:
        return [read_json(storage, k) for k in keys]
    with ThreadPoolExecutor(max_workers=16) as pool:
        return list(pool.map(lambda k: read_json(storage, k), keys))
