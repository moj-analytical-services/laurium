"""Test creating and managing human labelling projects."""

import hashlib
import io
import json
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
import pytest
from botocore.exceptions import ClientError

from laurium.labelling.project import LabellingProject

SCHEMA = {"ai_label": Literal[0, 1], "note": Optional[str]}


@pytest.fixture
def data() -> pd.DataFrame:
    """Return example items with an extra column that must not leak."""
    return pd.DataFrame(
        {
            "review_id": [f"r{i}" for i in range(10)],
            "review": [f"review number {i}" for i in range(10)],
            "source": ["web", "app"] * 5,
            "secret": [f"private-{i}" for i in range(10)],
        }
    )


@pytest.fixture
def project(tmp_path, data) -> LabellingProject:
    """Return a project with two labellers and some shared items."""
    return LabellingProject.create(
        tmp_path / "proj",
        data,
        text_column="review",
        schema=SCHEMA,
        labellers=["alice", "bob"],
        overlap_fraction=0.2,
        seed=0,
        id_column="review_id",
        display_columns=["source"],
        instructions="Be careful",
    )


def _assignment(project: LabellingProject) -> pd.DataFrame:
    return pd.read_csv(
        f"{project.root}/assignment.csv", dtype=str, keep_default_na=False
    )


def _assigned(project: LabellingProject, labeller: str) -> list[str]:
    assignment = _assignment(project)
    return list(assignment.loc[assignment["labeller"] == labeller, "item_id"])


def _shared(project: LabellingProject) -> list[str]:
    assignment = _assignment(project)
    return sorted(
        set(assignment.loc[assignment["is_overlap"] == "True", "item_id"])
    )


def test_create_writes_only_assigned_items_and_allowed_columns(
    project, data, tmp_path
):
    """Labeller files hold only their items and id/text/display columns."""
    root = tmp_path / "proj"
    for name in ["alice", "bob"]:
        items = project.items_for(name)
        assert list(items.columns) == ["item_id", "text", "source"]
        assert list(items["item_id"]) == _assigned(project, name)
        expected = data.set_index("review_id").loc[items["item_id"]]
        assert list(items["text"]) == list(expected["review"])
        assert list(items["source"]) == list(expected["source"])

        raw = (root / "labellers" / name / "items.csv").read_text()
        assert "private-" not in raw
        labels = pd.read_csv(root / "labellers" / name / "labels.csv")
        assert labels.empty
        assert list(labels.columns) == [
            "item_id",
            "ai_label",
            "note",
            "skipped",
            "comment",
            "labelled_at",
        ]
        assert project.labels_for(name).empty

    for path in root.rglob("*"):
        if path.is_file():
            assert "private-" not in path.read_text(), path

    alice = set(project.items_for("alice")["item_id"])
    bob = set(project.items_for("bob")["item_id"])
    assert alice | bob == set(data["review_id"])
    assert sorted(alice & bob) == _shared(project) and len(alice & bob) == 2


def test_create_refuses_existing_project(project, data):
    """A second project can't be created at the same root."""
    with pytest.raises(FileExistsError):
        LabellingProject.create(
            project.root, data, "review", SCHEMA, ["carol"]
        )
    assert LabellingProject.load(project.root).labellers == ["alice", "bob"]


def test_create_refuses_root_claimed_by_another_creator(tmp_path, data):
    """Nothing is written if someone else is creating a project there."""
    root = tmp_path / "project"
    root.mkdir()
    (root / ".laurium-claim").write_bytes(b"")
    with pytest.raises(FileExistsError, match="being created"):
        LabellingProject.create(root, data, "review", SCHEMA, ["alice"])
    assert not list(root.glob("*.csv")) and not list(root.glob("*.json"))
    assert not (root / "labellers").exists()


@pytest.mark.parametrize(
    "name", ["item_id", "text", "labeller", "skipped", "n_labels", "agreed"]
)
def test_create_rejects_reserved_field_names(tmp_path, data, name):
    """Field names that clash with label columns are rejected."""
    with pytest.raises(ValueError, match="reserved"):
        LabellingProject.create(
            tmp_path, data, "review", {name: bool}, ["alice"]
        )
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"text_column": "missing"}, "not found"),
        ({"id_column": "missing"}, "not found"),
        ({"display_columns": ["missing"]}, "not found"),
        ({"labellers": ["../evil"]}, "Invalid labeller"),
        ({"labellers": ["has space"]}, "Invalid labeller"),
        ({"labellers": [".hidden"]}, "Invalid labeller"),
        ({"labellers": ["alice", "alice"]}, "unique"),
        ({"labellers": ["alice", "Alice"]}, "unique"),
        ({"labellers": []}, "labeller"),
        ({"id_column": "source"}, "unique"),
        ({"overlap_fraction": 2.0}, "overlap"),
        ({"schema": {"x": dict}}, "unsupported"),
    ],
)
def test_create_rejects_invalid_arguments(tmp_path, data, kwargs, match):
    """Invalid arguments error before anything is written."""
    arguments = {
        "root": tmp_path / "proj",
        "data": data,
        "text_column": "review",
        "schema": SCHEMA,
        "labellers": ["alice"],
        **kwargs,
    }
    with pytest.raises(ValueError, match=match):
        LabellingProject.create(**arguments)
    assert not (tmp_path / "proj").exists()


def test_create_rejects_reserved_display_columns(tmp_path, data):
    """Display columns can't use reserved names."""
    data = data.assign(labeller="x")
    with pytest.raises(ValueError, match="reserved"):
        LabellingProject.create(
            tmp_path,
            data,
            "review",
            SCHEMA,
            ["alice"],
            display_columns=["labeller"],
        )


def test_create_rejects_empty_data(tmp_path, data):
    """At least one item is needed."""
    with pytest.raises(ValueError, match="at least one row"):
        LabellingProject.create(
            tmp_path, data.iloc[:0], "review", SCHEMA, ["alice"]
        )


def test_index_used_as_id_when_no_id_column(tmp_path, data):
    """Without id_column, the DataFrame index becomes the item ID."""
    data = data.set_index(pd.Index([100 + i for i in range(10)]))
    project = LabellingProject.create(
        tmp_path, data, "review", SCHEMA, ["alice"]
    )
    items = project.items_for("alice")
    assert sorted(items["item_id"]) == sorted(str(100 + i) for i in range(10))
    assert dict(zip(items["item_id"], items["text"], strict=True)) == {
        str(100 + i): f"review number {i}" for i in range(10)
    }


def test_missing_text_becomes_empty_string(tmp_path, data):
    """Missing text is shown as an empty string, not "nan"."""
    data.loc[0, "review"] = None
    project = LabellingProject.create(
        tmp_path, data, "review", SCHEMA, ["alice"], id_column="review_id"
    )
    items = project.items_for("alice").set_index("item_id")
    assert items.loc["r0", "text"] == ""


def test_load_round_trip(project):
    """A loaded project matches the one created."""
    loaded = LabellingProject.load(project.root)
    assert loaded == project
    assert loaded.instructions == "Be careful"
    assert loaded.display_columns == ["source"]


def test_load_rejects_unknown_version(project):
    """Manifests from an unsupported version can't be loaded."""
    path = f"{project.root}/project.json"
    with open(path) as f:
        manifest = json.load(f)
    manifest["version"] = 99
    with open(path, "w") as f:
        json.dump(manifest, f)
    with pytest.raises(ValueError, match="version"):
        LabellingProject.load(project.root)


def test_save_label_validates_and_stores_typed_values(project):
    """Saved labels are validated and read back with their types."""
    item = _assigned(project, "alice")[0]
    with pytest.raises(ValueError):
        project.save_label("alice", item, {"ai_label": True})
    with pytest.raises(ValueError):
        project.save_label("alice", item, {})
    assert project.labels_for("alice").empty

    saved = project.save_label("alice", item, {"ai_label": 1}, comment="clear")
    assert saved["ai_label"] == 1 and saved["note"] is None

    labels = project.labels_for("alice")
    assert list(labels.columns) == project.label_columns
    row = labels.iloc[0]
    assert row["item_id"] == item
    assert row["ai_label"] == 1 and type(row["ai_label"]) is int
    assert row["note"] is None
    assert not row["skipped"]
    assert row["comment"] == "clear"
    assert row["labeller"] == "alice"
    assert row["labelled_at"]


def test_save_label_replaces_previous_label(project):
    """Relabelling an item replaces the earlier label."""
    first, second = _assigned(project, "alice")[:2]
    project.save_label("alice", first, {"ai_label": 0})
    project.save_label("alice", second, {"ai_label": 0})
    project.save_label("alice", first, {"ai_label": 1, "note": "changed"})

    labels = project.labels_for("alice").set_index("item_id")
    assert len(labels) == 2
    assert labels.loc[first, "ai_label"] == 1
    assert labels.loc[first, "note"] == "changed"
    assert labels.loc[second, "ai_label"] == 0


def test_skip_stores_empty_values(project):
    """Skipped items keep no field values, even if some were given."""
    item = _assigned(project, "alice")[0]
    project.save_label(
        "alice", item, {"ai_label": 1}, skipped=True, comment="unclear"
    )
    row = project.labels_for("alice").iloc[0]
    assert bool(row["skipped"]) is True
    assert row["ai_label"] is None and row["note"] is None
    assert row["comment"] == "unclear"


def test_save_label_rejects_items_not_assigned(project):
    """Labellers can only label their own items, and must be on the project."""
    alice = set(_assigned(project, "alice"))
    bob_only = next(i for i in _assigned(project, "bob") if i not in alice)
    with pytest.raises(ValueError, match="not assigned"):
        project.save_label("alice", bob_only, {"ai_label": 1})
    with pytest.raises(ValueError, match="not assigned"):
        project.save_label("alice", "no-such-item", {"ai_label": 1})
    with pytest.raises(ValueError, match="not a labeller"):
        project.save_label("mallory", bob_only, {"ai_label": 1})
    assert project.labels_for("alice").empty


def test_collect_labels_ignores_unassigned_and_duplicate_rows(project):
    """Rows for items not assigned to the labeller, or repeats, are dropped."""
    alice = _assigned(project, "alice")
    bob_only = next(i for i in _assigned(project, "bob") if i not in alice)
    project.save_label("alice", alice[0], {"ai_label": 0})

    path = Path(project.root, "labellers", "alice", "labels.csv")
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    extra = raw.iloc[[0, 0]].copy()
    extra["item_id"] = [bob_only, alice[0]]
    extra["ai_label"] = ["1", "1"]
    pd.concat([raw, extra]).to_csv(path, index=False)

    labels = project.collect_labels()
    assert list(labels["item_id"]) == [alice[0]]
    assert labels.iloc[0]["ai_label"] == 1
    assert (
        project.progress().set_index("labeller").loc["alice", "labelled"] == 1
    )


def test_progress_counts(project):
    """Progress reports assigned, labelled, skipped and remaining items."""
    alice = _assigned(project, "alice")
    project.save_label("alice", alice[0], {"ai_label": 1})
    project.save_label("alice", alice[1], {"ai_label": 0})
    project.save_label("alice", alice[2], skipped=True)
    project.save_label("alice", alice[0], {"ai_label": 0})

    progress = project.progress().set_index("labeller")
    assert progress.loc["alice"].to_dict() == {
        "assigned": 6,
        "labelled": 2,
        "skipped": 1,
        "remaining": 3,
    }
    assert progress.loc["bob"].to_dict() == {
        "assigned": 6,
        "labelled": 0,
        "skipped": 0,
        "remaining": 6,
    }


def _label_shared_and_one_each(project):
    shared = _shared(project)
    only = {
        name: next(i for i in _assigned(project, name) if i not in set(shared))
        for name in project.labellers
    }
    project.save_label("alice", shared[0], {"ai_label": 1})
    project.save_label("bob", shared[0], {"ai_label": 1})
    project.save_label("alice", shared[1], {"ai_label": 1})
    project.save_label("bob", shared[1], {"ai_label": 0})
    project.save_label("alice", only["alice"], {"ai_label": 0})
    project.save_label("bob", only["bob"], skipped=True)
    return shared, only


def test_export_wide_with_column_map(project, data):
    """Wide export gives one consensus row per item, with renamed fields."""
    shared, only = _label_shared_and_one_each(project)
    result = project.export(column_map={"ai_label": "human_label"})

    assert "ai_label" not in result.columns
    assert {"item_id", "text", "source", "human_label", "n_labels"} <= set(
        result.columns
    )
    assert "secret" not in result.columns
    result = result.set_index("item_id")
    assert sorted(result.index) == sorted([*shared[:2], only["alice"]])
    assert result.loc[shared[0], "human_label"] == 1
    assert bool(result.loc[shared[0], "agreed"]) is True
    assert result.loc[shared[0], "n_labels"] == 2
    assert result.loc[shared[0], "n_assigned"] == 2
    assert result.loc[only["alice"], "n_assigned"] == 1
    assert result.loc[shared[1], "human_label"] is None
    assert bool(result.loc[shared[1], "agreed"]) is False
    assert result.loc[only["alice"], "human_label"] == 0

    merged = data.merge(
        result, left_on="review_id", right_index=True, how="inner"
    )
    assert list(merged["review"]) == list(merged["text"])


def test_export_long(project):
    """Long export has one row per label, skipped labels included."""
    shared, only = _label_shared_and_one_each(project)
    result = project.export(long=True)
    assert len(result) == 6
    assert set(zip(result["item_id"], result["labeller"], strict=True)) == {
        (shared[0], "alice"),
        (shared[0], "bob"),
        (shared[1], "alice"),
        (shared[1], "bob"),
        (only["alice"], "alice"),
        (only["bob"], "bob"),
    }
    assert {"text", "source", "comment", "skipped"} <= set(result.columns)
    skipped = result[result["skipped"].astype(bool)]
    assert list(skipped["item_id"]) == [only["bob"]]


def test_export_with_no_labels_is_empty(project):
    """Exporting before any labelling gives no rows."""
    assert project.export().empty
    assert project.export(long=True).empty


def test_create_rejects_display_column_named_like_field(tmp_path, data):
    """Display columns can't share a field's name (clashes in export)."""
    data["ai_label"] = 1
    with pytest.raises(ValueError, match="same names as schema fields"):
        LabellingProject.create(
            tmp_path,
            data,
            "review",
            SCHEMA,
            ["alice"],
            display_columns=["ai_label"],
        )


def _etag(body: bytes) -> str:
    return f'"{hashlib.md5(body).hexdigest()}"'


class FakeS3:
    """Dict-backed stand-in for a boto3 S3 client."""

    class exceptions:  # noqa: N801
        """Exceptions raised by the fake client."""

        class NoSuchKeyError(Exception):
            """Raised when reading a missing key."""

        NoSuchKey = NoSuchKeyError

    def __init__(self):
        """Start with an empty bucket store."""
        self.objects: dict[tuple[str, str], bytes] = {}
        self.conflicts = 0

    def _precondition_failed(self):
        self.conflicts += 1
        return ClientError(
            {"Error": {"Code": "PreconditionFailed"}}, "PutObject"
        )

    def put_object(self, Bucket, Key, Body, IfMatch=None, IfNoneMatch=None):  # noqa: N803
        """Store an object, honouring conditional write headers."""
        current = self.objects.get((Bucket, Key))
        if IfNoneMatch == "*" and current is not None:
            raise self._precondition_failed()
        if IfMatch is not None and (
            current is None or _etag(current) != IfMatch
        ):
            raise self._precondition_failed()
        self.objects[(Bucket, Key)] = bytes(Body)

    def get_object(self, Bucket, Key):  # noqa: N803
        """Return a stored object."""
        if (Bucket, Key) not in self.objects:
            raise self.exceptions.NoSuchKey(Key)
        body = self.objects[(Bucket, Key)]
        return {"Body": io.BytesIO(body), "ETag": _etag(body)}

    def head_object(self, Bucket, Key):  # noqa: N803
        """Raise a 404 ClientError if the object doesn't exist."""
        if (Bucket, Key) not in self.objects:
            raise ClientError(
                {"Error": {"Code": "404", "Message": "Not Found"}},
                "HeadObject",
            )
        return {}


def test_project_on_s3(mocker, data):
    """A project can be created, labelled and exported on S3."""
    fake = FakeS3()
    mocker.patch("laurium.labelling.storage._s3_client", return_value=fake)
    root = "s3://bucket/projects/reviews/"
    project = LabellingProject.create(
        root,
        data,
        "review",
        SCHEMA,
        ["alice", "bob"],
        overlap_fraction=0.2,
        seed=0,
        id_column="review_id",
        display_columns=["source"],
    )
    keys = {key for bucket, key in fake.objects}
    assert {bucket for bucket, key in fake.objects} == {"bucket"}
    assert keys == {
        "projects/reviews/project.json",
        "projects/reviews/.laurium-claim",
        "projects/reviews/items.csv",
        "projects/reviews/assignment.csv",
        "projects/reviews/labellers/alice/items.csv",
        "projects/reviews/labellers/alice/labels.csv",
        "projects/reviews/labellers/bob/items.csv",
        "projects/reviews/labellers/bob/labels.csv",
    }
    for key, body in fake.objects.items():
        assert b"private-" not in body, key

    with pytest.raises(FileExistsError):
        LabellingProject.create(root, data, "review", SCHEMA, ["carol"])

    loaded = LabellingProject.load(root)
    assert loaded.fields == project.fields
    assert loaded.labellers == ["alice", "bob"]

    first, second = loaded.items_for("alice")["item_id"].iloc[:2]
    assert loaded.labels_for("alice").empty
    loaded.save_label("alice", first, {"ai_label": 0})
    loaded.save_label("alice", second, {"ai_label": 0})
    loaded.save_label("alice", first, {"ai_label": 1, "note": "s3"})

    # A labels file missing from storage is created on first save
    del fake.objects[("bucket", "projects/reviews/labellers/bob/labels.csv")]
    assert loaded.labels_for("bob").empty
    bob_item = loaded.items_for("bob")["item_id"].iloc[0]
    loaded.save_label("bob", bob_item, skipped=True)
    assert fake.conflicts == 0

    labels = loaded.labels_for("alice").set_index("item_id")
    assert len(labels) == 2
    assert labels.loc[first, "ai_label"] == 1
    assert labels.loc[first, "note"] == "s3"
    assert labels.loc[second, "ai_label"] == 0
    progress = loaded.progress().set_index("labeller")
    assert progress.loc["alice", "labelled"] == 2
    assert progress.loc["bob", "skipped"] == 1
    exported = loaded.export(column_map={"ai_label": "human_label"})
    exported = exported.set_index("item_id")["human_label"].to_dict()
    assert exported == {first: 1, second: 0}
