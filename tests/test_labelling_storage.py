"""Tests for reading and writing labelling projects."""

import io
import json
from typing import Literal

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from laurium.labelling import labels, storage

TIME = pd.Timestamp("2026-01-01T12:00:00Z")


@pytest.fixture()
def data():
    """Return a small data set of feedback texts."""
    return pd.DataFrame(
        {
            "ref": ["a1", "a2", "a3", "a4", "a5"],
            "feedback": [
                "The login system crashed!",
                "Love dark mode",
                "Mobile app soon?",
                "Charged twice",
                "Fine",
            ],
            "channel": ["web", "app", "web", "phone", "web"],
        }
    )


@pytest.fixture()
def project_kwargs(data):
    """Return arguments for create_labelling_project."""
    return {
        "data": data,
        "schema": {
            "sentiment": Literal["positive", "negative"],
            "urgency": int,
        },
        "descriptions": {"sentiment": "Customer's emotional tone"},
        "labellers": ["ann", "bob"],
        "text_column": "feedback",
        "id_column": "ref",
        "context_columns": ["channel"],
        "overlap_fraction": 0.2,
        "seed": 3,
    }


def test_create_project_writes_config_and_assignments(
    tmp_path, project_kwargs
):
    """A new project has a config file and one assignment per labeller."""
    project = tmp_path / "project"
    config = storage.create_labelling_project(
        project_path=project, **project_kwargs
    )

    loaded = storage.load_config(project)
    assert loaded == config
    assert [spec.name for spec in loaded.fields] == ["sentiment", "urgency"]
    assert json.loads((project / "config.json").read_text())["seed"] == 3

    ann = storage.load_assignment(project, loaded, "ann")
    bob = storage.load_assignment(project, loaded, "bob")
    assert list(ann.columns) == ["id", "text", "channel", "is_overlap"]
    assert ann["is_overlap"].sum() == 1
    assert set(ann["id"]) | set(bob["id"]) == {"a1", "a2", "a3", "a4", "a5"}
    assert set(ann["id"]) & set(bob["id"]) == set(
        ann.loc[ann["is_overlap"], "id"]
    )
    source = project_kwargs["data"].set_index("ref")
    both = pd.concat([ann, bob]).set_index("id")
    assert (both["text"] == source.loc[both.index, "feedback"]).all()
    assert (both["channel"] == source.loc[both.index, "channel"]).all()


def test_create_project_writes_empty_label_files(tmp_path, project_kwargs):
    """Each labeller gets an empty label file when the project is made."""
    config = storage.create_labelling_project(
        project_path=tmp_path, **project_kwargs
    )

    for labeller in ["ann", "bob"]:
        assert (tmp_path / "labels" / f"{labeller}.parquet").exists()
        loaded = storage.load_labeller_labels(tmp_path, config, labeller)
        pd.testing.assert_frame_equal(
            loaded, labels.empty_labels(config.fields)
        )


def test_create_project_rejects_ids_too_large_for_int64(tmp_path, data):
    """Integer ids that do not fit in int64 are refused."""
    big = pd.Series([2**63 + n for n in range(5)], dtype="uint64")

    with pytest.raises(ValueError, match="64-bit"):
        storage.create_labelling_project(
            data=data.assign(ref=big),
            schema={"ok": bool},
            descriptions={},
            labellers=["ann"],
            project_path=tmp_path,
            text_column="feedback",
            id_column="ref",
        )
    assert not (tmp_path / "config.json").exists()


def test_create_project_uses_index_when_no_id_column(tmp_path, data):
    """The data frame index gives the ids when id_column is None."""
    project = tmp_path / "project"
    config = storage.create_labelling_project(
        data=data.set_index(pd.Index([10, 20, 30, 40, 50])),
        schema={"ok": bool},
        descriptions={},
        labellers=["ann"],
        project_path=project,
        text_column="feedback",
    )

    ann = storage.load_assignment(project, config, "ann")
    assert sorted(ann["id"]) == [10, 20, 30, 40, 50]


def test_create_project_refuses_to_overwrite(tmp_path, project_kwargs):
    """An existing project is never overwritten."""
    storage.create_labelling_project(project_path=tmp_path, **project_kwargs)

    with pytest.raises(FileExistsError):
        storage.create_labelling_project(
            project_path=tmp_path, **project_kwargs
        )


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"text_column": "missing"}, "not in the data"),
        ({"id_column": "missing"}, "not in the data"),
        ({"context_columns": ["text"]}, "reserved"),
        ({"labellers": ["ann", "ann"]}, "unique"),
    ],
)
def test_create_project_rejects_bad_inputs(
    tmp_path, project_kwargs, update, message
):
    """Bad inputs raise ValueError and write nothing."""
    kwargs = project_kwargs | update
    if update.get("context_columns") == ["text"]:
        kwargs["data"] = kwargs["data"].assign(text="x")

    with pytest.raises(ValueError, match=message):
        storage.create_labelling_project(project_path=tmp_path, **kwargs)
    assert not (tmp_path / "config.json").exists()


def test_create_project_rejects_missing_text_and_ids(tmp_path, data):
    """Missing text and duplicate ids are errors."""
    base = {
        "schema": {"ok": bool},
        "descriptions": {},
        "labellers": ["ann"],
        "project_path": tmp_path,
        "text_column": "feedback",
    }
    with pytest.raises(ValueError, match="missing text"):
        storage.create_labelling_project(
            data=data.assign(feedback=[None, "a", "b", "c", "d"]), **base
        )
    with pytest.raises(ValueError, match="unique"):
        storage.create_labelling_project(
            data=data.assign(ref=["x", "x", "y", "z", "w"]),
            id_column="ref",
            **base,
        )


def test_labels_round_trip(tmp_path, project_kwargs):
    """Saved labels load back with the same values and types."""
    config = storage.create_labelling_project(
        project_path=tmp_path, **project_kwargs
    )
    assert storage.load_labeller_labels(tmp_path, config, "ann").empty

    table = labels.upsert_label(
        labels.empty_labels(config.fields),
        config.fields,
        "a1",
        "ann",
        {"sentiment": "negative", "urgency": 5},
        skipped=False,
        note="",
        labelled_at=TIME,
    )
    storage.save_labeller_labels(tmp_path, config, "ann", table)

    loaded = storage.load_labeller_labels(tmp_path, config, "ann")
    pd.testing.assert_frame_equal(loaded, table)


def test_unknown_labeller_and_wrong_rows_are_rejected(
    tmp_path, project_kwargs
):
    """Only project labellers can read and write their own files."""
    config = storage.create_labelling_project(
        project_path=tmp_path, **project_kwargs
    )
    with pytest.raises(ValueError, match="not a labeller"):
        storage.load_assignment(tmp_path, config, "eve")
    with pytest.raises(ValueError, match="not a labeller"):
        storage.load_labeller_labels(tmp_path, config, "eve")

    table = labels.upsert_label(
        labels.empty_labels(config.fields),
        config.fields,
        "a1",
        "bob",
        {"sentiment": "negative", "urgency": 5},
        skipped=False,
        note="",
        labelled_at=TIME,
    )
    with pytest.raises(ValueError, match="belong"):
        storage.save_labeller_labels(tmp_path, config, "ann", table)


def _label_row(config, item_id, values, skipped=False, labeller="ann"):
    """Return a label table with one row."""
    return labels.upsert_label(
        labels.empty_labels(config.fields),
        config.fields,
        item_id,
        labeller,
        values,
        skipped=skipped,
        note="",
        labelled_at=TIME,
    )


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda t: pd.concat([t, t]), "more than one row"),
        (lambda t: t.assign(sentiment="maybe"), "a1"),
        (lambda t: t.assign(urgency=pd.NA), "a1"),
        (lambda t: t.assign(labeller=pd.NA), "labeller"),
        (lambda t: t.assign(id=None), "id"),
        (lambda t: t.assign(skipped=pd.NA), "skipped"),
    ],
)
def test_save_labels_rejects_bad_tables(
    tmp_path, project_kwargs, change, message
):
    """Bad label tables are refused and the old file is kept."""
    config = storage.create_labelling_project(
        project_path=tmp_path, **project_kwargs
    )
    table = _label_row(config, "a1", {"sentiment": "negative", "urgency": 5})

    with pytest.raises(ValueError, match=message):
        storage.save_labeller_labels(tmp_path, config, "ann", change(table))
    assert storage.load_labeller_labels(tmp_path, config, "ann").empty


def test_save_labels_rejects_values_on_skipped_rows(tmp_path, project_kwargs):
    """A skipped row must not have field values."""
    config = storage.create_labelling_project(
        project_path=tmp_path, **project_kwargs
    )
    table = _label_row(config, "a1", None, skipped=True).assign(urgency=3)

    with pytest.raises(ValueError, match="skipped"):
        storage.save_labeller_labels(tmp_path, config, "ann", table)


class FakeS3:
    """A small in-memory stand-in for a boto3 S3 client."""

    def __init__(self):
        """Create an empty store."""
        self.objects: dict[tuple[str, str], bytes] = {}

    def head_object(self, Bucket, Key):  # noqa: N803
        """Raise a 404 error if the object does not exist."""
        if (Bucket, Key) not in self.objects:
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    def get_object(self, Bucket, Key):  # noqa: N803
        """Return the object body."""
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def put_object(self, Bucket, Key, Body):  # noqa: N803
        """Store the object body."""
        self.objects[(Bucket, Key)] = Body


def test_s3_paths_use_boto3(monkeypatch, project_kwargs):
    """S3 projects are written and read through the S3 client."""
    fake = FakeS3()
    monkeypatch.setattr(storage, "_s3_client", lambda: fake)
    project = "s3://bucket/labelling/project/"

    config = storage.create_labelling_project(
        project_path=project, **project_kwargs
    )

    assert set(fake.objects) == {
        ("bucket", "labelling/project/config.json"),
        ("bucket", "labelling/project/assignments/ann.parquet"),
        ("bucket", "labelling/project/assignments/bob.parquet"),
        ("bucket", "labelling/project/labels/ann.parquet"),
        ("bucket", "labelling/project/labels/bob.parquet"),
    }
    assert storage.load_config(project) == config
    assert len(storage.load_assignment(project, config, "bob")) > 0
    assert storage.load_labeller_labels(project, config, "bob").empty
    with pytest.raises(FileExistsError):
        storage.create_labelling_project(
            project_path=project, **project_kwargs
        )


def test_s3_errors_other_than_not_found_are_raised(monkeypatch):
    """Access errors are not treated as a missing file."""

    class DeniedS3(FakeS3):
        def head_object(self, Bucket, Key):  # noqa: N803
            raise ClientError({"Error": {"Code": "403"}}, "HeadObject")

    monkeypatch.setattr(storage, "_s3_client", DeniedS3)
    with pytest.raises(ClientError):
        storage._exists("s3://bucket/key")


def test_s3_labeller_without_list_permission_can_open_new_project(
    monkeypatch, project_kwargs
):
    """A labeller who cannot list the bucket can still load new labels.

    Without ``s3:ListBucket``, S3 answers 403, not 404, for a missing file.
    """
    fake = FakeS3()
    monkeypatch.setattr(storage, "_s3_client", lambda: fake)
    project = "s3://bucket/project"
    config = storage.create_labelling_project(
        project_path=project, **project_kwargs
    )

    class NoListS3(FakeS3):
        def head_object(self, Bucket, Key):  # noqa: N803
            if (Bucket, Key) not in self.objects:
                raise ClientError({"Error": {"Code": "403"}}, "HeadObject")
            return {}

    no_list = NoListS3()
    no_list.objects = fake.objects
    monkeypatch.setattr(storage, "_s3_client", lambda: no_list)

    assert storage.load_labeller_labels(project, config, "ann").empty
