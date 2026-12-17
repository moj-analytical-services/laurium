"""Shared fakes and fixtures for the labelling tests."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from typing import Any, Literal

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from laurium.labelling.allocation import allocate_rows
from laurium.labelling.schema import load_fields
from laurium.labelling.storage import Storage, open_storage
from laurium.labelling.store import Job, LabelRecord, create_job

CREATED_AT = datetime(2025, 1, 2, 9, 0, tzinfo=UTC)


def _client_error(code: str, operation: str = "Operation") -> ClientError:
    """Build the error boto3 raises for an S3 error code."""
    return ClientError({"Error": {"Code": code}}, operation)


class FakeS3Client:
    """In-memory stand-in for the boto3 S3 client calls the store makes."""

    def __init__(self, page_size: int = 2) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.page_size = page_size

    def put_object(self, Bucket, Key, Body, IfNoneMatch=None):  # noqa: N803
        """Store an object, honouring a create-only condition."""
        if IfNoneMatch == "*" and (Bucket, Key) in self.objects:
            raise _client_error("PreconditionFailed", "PutObject")
        self.objects[(Bucket, Key)] = bytes(Body)

    def get_object(self, Bucket, Key):  # noqa: N803
        """Return an object's body."""
        if (Bucket, Key) not in self.objects:
            raise _client_error("NoSuchKey", "GetObject")
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def head_object(self, Bucket, Key):  # noqa: N803
        """Succeed if the object exists."""
        if (Bucket, Key) not in self.objects:
            raise _client_error("404", "HeadObject")
        return {}

    def get_paginator(self, name: str) -> FakeS3Client:
        """Return a paginator; only list_objects_v2 is supported."""
        assert name == "list_objects_v2"
        return self

    def paginate(self, Bucket, Prefix) -> Iterator[dict]:  # noqa: N803
        """Yield pages of keys under a prefix, as S3 does."""
        keys = sorted(
            key
            for bucket, key in self.objects
            if bucket == Bucket and key.startswith(Prefix)
        )
        if not keys:
            yield {"KeyCount": 0}
        for start in range(0, len(keys), self.page_size):
            page = keys[start : start + self.page_size]
            yield {"Contents": [{"Key": key} for key in page]}


@pytest.fixture
def client_error() -> Callable[..., ClientError]:
    """Return a builder for boto3 client errors."""
    return _client_error


@pytest.fixture
def fake_s3() -> FakeS3Client:
    """Return an empty in-memory S3 client."""
    return FakeS3Client()


@pytest.fixture(params=["local", "s3"])
def storage(request, tmp_path, fake_s3) -> Storage:
    """Return an empty labelling location, locally and in fake S3."""
    if request.param == "local":
        return open_storage(tmp_path / "job")
    return open_storage("s3://bucket/jobs/reviews", s3_client=fake_s3)


@pytest.fixture
def schema() -> dict[str, Any]:
    """Return a schema using every kind of field the app supports."""
    return {
        "sentiment": Literal["positive", "negative", "neutral"],
        "urgency": Literal[1, 2, 3, 4, 5],
        "topics": list[Literal["billing", "delivery"]],
        "action_required": bool,
        "note": str,
    }


@pytest.fixture
def descriptions() -> dict[str, str]:
    """Return descriptions for some of the schema's fields."""
    return {
        "sentiment": "Customer's emotional tone",
        "urgency": "How quickly this needs attention (1=low, 5=urgent)",
    }


@pytest.fixture
def labelled_values() -> dict[str, Any]:
    """Return a complete set of values for the schema."""
    return {
        "sentiment": "negative",
        "urgency": 4,
        "topics": ["billing"],
        "action_required": True,
        "note": "",
    }


@pytest.fixture
def make_job(schema, descriptions) -> Callable[..., Job]:
    """Return a builder that sets up a job at a labelling location."""

    def build(
        storage: Storage,
        labellers: Sequence[str] = ("ann", "ben"),
        overlap_fraction: float = 0.5,
        n_rows: int = 6,
    ) -> Job:
        data = pd.DataFrame(
            {
                "case_id": [f"c{index}" for index in range(n_rows)],
                "text": [f"text {index}" for index in range(n_rows)],
            }
        )
        return create_job(
            storage,
            data,
            "text",
            schema,
            descriptions,
            list(labellers),
            overlap_fraction,
            7,
            id_column="case_id",
            now=CREATED_AT,
        )

    return build


@pytest.fixture
def make_shared_job() -> Callable[..., Job]:
    """Return a builder for an in-memory job where every row is shared."""

    def build(
        schema: dict[str, Any], n_rows: int, labellers: Sequence[str]
    ) -> Job:
        row_ids = [f"r{index}" for index in range(n_rows)]
        return Job(
            fields=tuple(load_fields(schema, {})),
            allocation=allocate_rows(row_ids, labellers, 1.0, 0),
            texts={row_id: f"text {row_id}" for row_id in row_ids},
            created_at=CREATED_AT,
        )

    return build


@pytest.fixture
def make_record() -> Callable[..., LabelRecord]:
    """Return a builder for a label record."""

    def build(
        row_id: str,
        labeller: str,
        values: dict[str, Any],
        status: str = "labelled",
        minute: int = 0,
    ) -> LabelRecord:
        return LabelRecord(
            row_id=row_id,
            labeller=labeller,
            identity_source="platform",
            status=status,
            values=values,
            saved_at=datetime(2025, 1, 2, 10, minute, tzinfo=UTC),
        )

    return build
