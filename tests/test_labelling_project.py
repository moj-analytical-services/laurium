"""Tests for the coordinator-side LabellingProject API."""

import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

from laurium.labelling import LabellingError, LabellingProject
from laurium.labelling.session import LabellingSession
from laurium.labelling.storage import encode_record_id

COLLECT_COLUMNS = [
    "record_id",
    "text",
    "labeller_id",
    "is_overlap",
    "status",
    "comment",
    "saved_at",
]


@pytest.fixture
def sentiment_project(
    sentiment_data, sentiment_schema, sentiment_descriptions, project_location
):
    """Single-labeller sentiment project."""
    return LabellingProject.create(
        sentiment_data,
        sentiment_schema,
        project_location,
        ["alice"],
        descriptions=sentiment_descriptions,
    )


@pytest.fixture
def feedback_project(
    feedback_data, feedback_schema, feedback_descriptions, project_location
):
    """Three-labeller feedback project with 10% overlap."""
    return LabellingProject.create(
        feedback_data,
        feedback_schema,
        project_location,
        ["alice", "bob", "carol"],
        descriptions=feedback_descriptions,
        id_column="feedback_id",
        overlap=0.1,
        seed=42,
    )


FEEDBACK_VALUES = {
    "sentiment": "negative",
    "urgency": 4,
    "department": "IT",
    "action_required": "yes",
}


# --- create / open ---------------------------------------------------------


def test_create_writes_storage_layout(sentiment_project, project_location):
    """Files follow the storage layout contract."""
    root = Path(project_location)
    for name in [
        "project.json",
        "records.parquet",
        "assignments.parquet",
        "labellers/alice/task.json",
        "labellers/alice/records.parquet",
    ]:
        assert (root / name).is_file(), name

    config = json.loads((root / "project.json").read_text())
    assert config["format_version"] == 1
    assert config["seed"] == 0
    assert config["overlap"] == 0.0
    assert config["labellers"] == ["alice"]
    assert config["text_column"] == "text"
    assert config["id_column"] is None
    assert config["schema"][0]["allowed_values"] == [0, 1]
    assert len(config["schema_hash"]) == 64

    task = json.loads((root / "labellers/alice/task.json").read_text())
    assert task["labeller_id"] == "alice"
    assert task["schema_hash"] == config["schema_hash"]
    assert task["project_id"] == config["project_id"]


def test_create_generates_zero_padded_ids(sentiment_project):
    """Without an id column, ids are zero-padded row positions."""
    assignments = sentiment_project.assignments()
    assert sorted(assignments["record_id"]) == ["000000", "000001", "000002"]
    assert list(assignments.columns) == [
        "record_id",
        "labeller_id",
        "is_overlap",
        "position",
    ]


def test_properties_and_open_round_trip(feedback_project, project_location):
    """Opening a project restores its configuration."""
    opened = LabellingProject.open(project_location)
    assert opened.location == project_location
    assert opened.labellers == ["alice", "bob", "carol"]
    assert opened.overlap == 0.1
    assert opened.seed == 42
    assert [f.name for f in opened.schema] == [
        "sentiment",
        "urgency",
        "department",
        "action_required",
    ]
    pd.testing.assert_frame_equal(
        opened.assignments(), feedback_project.assignments()
    )


def test_labeller_records_exclude_passthrough_columns(
    feedback_project, project_location
):
    """Labeller files hold only id, text, position and overlap flag."""
    df = pd.read_parquet(
        Path(project_location) / "labellers/alice/records.parquet"
    )
    assert list(df.columns) == ["record_id", "text", "position", "is_overlap"]
    coordinator = pd.read_parquet(Path(project_location) / "records.parquet")
    assert "channel" in coordinator.columns


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"data": pd.DataFrame({"text": []})}, "empty"),
        ({"data": pd.DataFrame({"body": ["x"]})}, "text column"),
        ({"labellers": []}, "labeller"),
        ({"labellers": ["al ice"]}, "al ice"),
        ({"labellers": ["../bob"]}, "../bob"),
        ({"overlap": 1.5}, "overlap"),
        ({"schema": {"tags": list[str]}}, "tags"),
        ({"schema": {}}, "at least one field"),
        ({"id_column": "missing"}, "missing"),
    ],
)
def test_create_rejects_invalid_inputs(
    sentiment_data, sentiment_schema, project_location, kwargs, message
):
    """Invalid inputs raise LabellingError naming the problem."""
    args = {
        "data": sentiment_data,
        "schema": sentiment_schema,
        "location": project_location,
        "labellers": ["alice"],
    }
    args.update(kwargs)
    with pytest.raises(LabellingError, match=message):
        LabellingProject.create(**args)
    assert not Path(project_location, "project.json").exists()


@pytest.mark.parametrize(
    "ids, message", [(["a", "a", "b"], "unique"), (["a", None, "b"], "empty")]
)
def test_create_validates_supplied_ids(
    sentiment_data, sentiment_schema, project_location, ids, message
):
    """Supplied ids must be unique and non-null."""
    data = sentiment_data.assign(case_id=ids)
    with pytest.raises(LabellingError, match=message):
        LabellingProject.create(
            data,
            sentiment_schema,
            project_location,
            ["a"],
            id_column="case_id",
        )


def test_create_casts_supplied_ids_to_str(
    sentiment_data, sentiment_schema, project_location
):
    """Numeric ids become strings."""
    data = sentiment_data.assign(case_id=[10, 20, 30])
    project = LabellingProject.create(
        data, sentiment_schema, project_location, ["a"], id_column="case_id"
    )
    assert sorted(project.assignments()["record_id"]) == ["10", "20", "30"]


def test_create_refuses_existing_project(
    sentiment_project, sentiment_data, sentiment_schema, project_location
):
    """An existing project is never overwritten."""
    with pytest.raises(LabellingError, match="already"):
        LabellingProject.create(
            sentiment_data, sentiment_schema, project_location, ["bob"]
        )


def test_open_missing_or_unsupported(sentiment_project, project_location):
    """Opening a non-project or a future format fails clearly."""
    with pytest.raises(LabellingError, match="No labelling project"):
        LabellingProject.open(project_location + "-nope")

    path = Path(project_location) / "project.json"
    config = json.loads(path.read_text())
    config["format_version"] = 99
    path.write_text(json.dumps(config))
    with pytest.raises(LabellingError, match="format"):
        LabellingProject.open(project_location)


# --- collect (single labeller) ---------------------------------------------


def test_collect_single_labeller(sentiment_project, project_location):
    """Collected results match the issue's expected output shape."""
    session = LabellingSession.open(project_location, "alice")
    by_id = {}
    for _ in range(session.total):
        record = session.current
        by_id[record.record_id] = record
        session.go_next()
    session.go_to(0)
    first = session.current.record_id
    session.save({"ai_label": 1})
    session.go_to(1)
    second = session.current.record_id
    session.flag("Not sure")

    result = sentiment_project.collect()
    assert list(result.columns) == COLLECT_COLUMNS[:5] + ["ai_label"] + [
        "comment",
        "saved_at",
    ]
    assert list(result["record_id"]) == ["000000", "000001", "000002"]
    assert result["text"].tolist() == [
        "I love this product!",
        "This is terrible.",
        "It is fine, nothing special.",
    ]
    assert str(result["ai_label"].dtype) == "Int64"
    rows = result.set_index("record_id")
    assert rows.loc[first, "status"] == "labelled"
    assert rows.loc[first, "ai_label"] == 1
    assert rows.loc[second, "status"] == "flagged"
    assert pd.isna(rows.loc[second, "ai_label"])
    assert rows.loc[second, "comment"] == "Not sure"
    unlabelled = set(rows.index) - {first, second}
    assert rows.loc[list(unlabelled), "status"].eq("unlabelled").all()
    assert rows.loc[list(unlabelled), "saved_at"].isna().all()
    assert str(result["saved_at"].dtype).startswith("datetime64")


def test_collect_dtypes_for_all_kinds(project_location):
    """Each field kind keeps its type in the collected table."""
    from typing import Literal

    schema = {
        "choice": Literal["a", "b"],
        "flag": bool,
        "count": int,
        "score": float,
        "note": str,
    }
    data = pd.DataFrame({"text": ["x", "y"]})
    project = LabellingProject.create(data, schema, project_location, ["a"])
    session = LabellingSession.open(project_location, "a")
    session.save(
        {"choice": "a", "flag": True, "count": 3, "score": 0.5, "note": "ok"}
    )
    dtypes = project.collect().dtypes.astype(str)
    assert dtypes["choice"] == "string"
    assert dtypes["flag"] == "boolean"
    assert dtypes["count"] == "Int64"
    assert dtypes["score"] == "Float64"
    assert dtypes["note"] == "string"


def test_collect_warns_on_schema_hash_mismatch(
    sentiment_project, project_location
):
    """Labels saved under another schema version are reported."""
    session = LabellingSession.open(project_location, "alice")
    session.save({"ai_label": 0})
    path = (
        Path(project_location)
        / "labellers/alice/labels"
        / f"{encode_record_id(session.current.record_id)}.json"
    )
    label = json.loads(path.read_text())
    label["schema_hash"] = "different"
    path.write_text(json.dumps(label))

    with pytest.warns(UserWarning, match="different schema"):
        sentiment_project.collect()


# --- multiple labellers (US2) ----------------------------------------------


def test_create_warns_when_labellers_get_only_overlap(
    sentiment_data, sentiment_schema, project_location
):
    """More labellers than non-overlap records triggers a warning."""
    with pytest.warns(UserWarning, match="only overlap"):
        LabellingProject.create(
            sentiment_data,
            sentiment_schema,
            project_location,
            ["a", "b", "c"],
            overlap=0.34,
        )


def test_no_warning_for_balanced_project(
    feedback_data, feedback_schema, project_location
):
    """A normal project creates silently."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LabellingProject.create(
            feedback_data, feedback_schema, project_location, ["a", "b"]
        )


def test_labeller_files_isolated(feedback_project, project_location):
    """Labeller files mention only that labeller's records and id."""
    assignments = feedback_project.assignments()
    root = Path(project_location)
    for labeller in feedback_project.labellers:
        records = pd.read_parquet(
            root / "labellers" / labeller / "records.parquet"
        )
        own = assignments.loc[assignments["labeller_id"] == labeller]
        assert set(records["record_id"]) == set(own["record_id"])
        task_text = (root / "labellers" / labeller / "task.json").read_text()
        for other in set(feedback_project.labellers) - {labeller}:
            assert other not in task_text


def test_progress(feedback_project, project_location):
    """Progress counts labelled, flagged and remaining per labeller."""
    alice = LabellingSession.open(project_location, "alice")
    alice.save(FEEDBACK_VALUES)
    alice.go_next()
    alice.save(FEEDBACK_VALUES)
    alice.go_next()
    alice.flag(None)
    bob = LabellingSession.open(project_location, "bob")
    bob.save(FEEDBACK_VALUES)

    progress = feedback_project.progress()
    assert list(progress.columns) == [
        "labeller_id",
        "assigned",
        "labelled",
        "flagged",
        "remaining",
    ]
    rows = progress.set_index("labeller_id")
    assert rows.loc["alice"].tolist() == [40, 2, 1, 37]
    assert rows.loc["bob"].tolist() == [40, 1, 0, 39]
    assert rows.loc["carol"].tolist() == [40, 0, 0, 40]


def test_access_paths(feedback_project, project_location):
    """Each labeller is granted only their own prefix."""
    assert feedback_project.access_paths() == {
        name: f"{project_location}/labellers/{name}"
        for name in ["alice", "bob", "carol"]
    }


def test_collect_multiple_labellers(feedback_project):
    """One row per (record, labeller) assignment, with is_overlap."""
    result = feedback_project.collect()
    assert len(result) == 120
    assert not result.duplicated(["record_id", "labeller_id"]).any()
    assert result.loc[result["is_overlap"], "record_id"].nunique() == 10
    assert result["status"].eq("unlabelled").all()
    assert str(result["urgency"].dtype) == "Int64"


def test_collect_returns_extra_input_columns(feedback_project, feedback_data):
    """Extra input columns come back with each record's rows."""
    result = feedback_project.collect()
    assert result.columns[-1] == "channel"
    expected = feedback_data.set_index("feedback_id")["channel"]
    assert (result["channel"] == result["record_id"].map(expected)).all()


@pytest.mark.parametrize("column", ["status", "comment", "urgency"])
def test_create_rejects_input_column_clashing_with_results(
    feedback_data, feedback_schema, project_location, column
):
    """Input columns may not reuse result column names."""
    data = feedback_data.assign(**{column: "x"})
    with pytest.raises(LabellingError, match=f"Rename column.*{column}"):
        LabellingProject.create(
            data,
            feedback_schema,
            project_location,
            ["alice"],
            id_column="feedback_id",
        )


# --- consensus (US2) ---------------------------------------------------------


def _label_overlap(project, location, values_by_labeller, n=None):
    """Label overlap records; values_by_labeller maps id -> fn(i)."""
    assignments = project.assignments()
    overlap_ids = sorted(
        assignments.loc[assignments["is_overlap"], "record_id"].unique()
    )[:n]
    for labeller, make_values in values_by_labeller.items():
        session = LabellingSession.open(location, labeller)
        positions = {
            r: i
            for i, r in enumerate(session.record_ids)
            if r in set(overlap_ids)
        }
        for i, rid in enumerate(overlap_ids):
            session.go_to(positions[rid])
            values = make_values(i)
            if values is None:
                session.flag("unsure")
            else:
                session.save(values)
    return overlap_ids


def test_consensus(feedback_project, project_location):
    """Consensus marks single, agreed, disagreed and missing values."""
    overlap_ids = _label_overlap(
        feedback_project,
        project_location,
        {
            "alice": lambda i: dict(FEEDBACK_VALUES, urgency=1 + (i == 0)),
            "bob": lambda i: None if i == 1 else FEEDBACK_VALUES,
            "carol": lambda i: None if i == 1 else dict(FEEDBACK_VALUES),
        },
        n=3,
    )
    alice = LabellingSession.open(project_location, "alice")
    shared = set(feedback_project.assignments().query("is_overlap").record_id)
    single_id = next(r for r in alice.record_ids if r not in shared)
    alice.go_to(alice.record_ids.index(single_id))
    alice.save(FEEDBACK_VALUES)

    result = feedback_project.consensus().set_index("record_id")
    assert len(result) == 100
    assert "sentiment__agreement" in result.columns
    assert result.loc[single_id, "urgency__agreement"] == "single"
    assert result.loc[single_id, "urgency"] == 4

    # Record 0: alice urgency=2, others 4 -> disagreed; sentiment agreed.
    assert result.loc[overlap_ids[0], "urgency__agreement"] == "disagreed"
    assert pd.isna(result.loc[overlap_ids[0], "urgency"])
    assert result.loc[overlap_ids[0], "sentiment__agreement"] == "agreed"
    assert result.loc[overlap_ids[0], "sentiment"] == "negative"
    # Record 1: bob and carol flagged -> only alice's label counts.
    assert result.loc[overlap_ids[1], "urgency__agreement"] == "single"
    assert result.loc[overlap_ids[1], "urgency"] == 1
    # Unlabelled records are missing.
    unlabelled = set(result.index) - set(overlap_ids) - {single_id}
    assert (
        result.loc[list(unlabelled), "sentiment__agreement"]
        .eq("missing")
        .all()
    )
    assert str(result["urgency"].dtype) == "Int64"


# --- agreement (US3) ---------------------------------------------------------


def test_agreement_two_labellers(
    feedback_data, feedback_schema, project_location
):
    """Two labellers agreeing on 9 of 10 overlap records gives 90%."""
    project = LabellingProject.create(
        feedback_data,
        feedback_schema,
        project_location,
        ["alice", "bob"],
        overlap=0.1,
        seed=1,
    )
    _label_overlap(
        project,
        project_location,
        {
            "alice": lambda i: dict(
                FEEDBACK_VALUES, sentiment=["positive", "negative"][i % 2]
            ),
            "bob": lambda i: dict(
                FEEDBACK_VALUES,
                sentiment=["positive", "negative"][(i % 2) ^ (i == 0)],
            ),
        },
    )
    report = project.agreement().set_index("field")
    row = report.loc["sentiment"]
    assert row["n_records_pairwise"] == 10
    assert row["percent_agreement"] == pytest.approx(90.0)
    assert row["statistic"] == "cohen_kappa"
    assert row["n_records_kappa"] == 10
    assert row["kappa"] == pytest.approx(0.8)


def test_agreement_three_labellers_uses_fleiss(
    feedback_project, project_location
):
    """Three labellers use Fleiss' kappa on fully labelled records."""
    _label_overlap(
        feedback_project,
        project_location,
        {
            "alice": lambda i: FEEDBACK_VALUES,
            "bob": lambda i: FEEDBACK_VALUES,
            "carol": lambda i: None if i < 2 else FEEDBACK_VALUES,
        },
    )
    row = feedback_project.agreement().set_index("field").loc["sentiment"]
    assert row["statistic"] == "fleiss_kappa"
    assert row["n_records_pairwise"] == 10
    assert row["n_records_kappa"] == 8
    assert row["percent_agreement"] == pytest.approx(100.0)


@pytest.mark.parametrize("labellers, overlap", [(["a"], 0.5), (["a", "b"], 0)])
def test_agreement_cannot_compute(
    sentiment_data, sentiment_schema, project_location, labellers, overlap
):
    """No overlap or one labeller gives a note instead of an error."""
    project = LabellingProject.create(
        sentiment_data,
        sentiment_schema,
        project_location,
        labellers,
        overlap=overlap,
    )
    report = project.agreement()
    assert report["field"].tolist() == ["ai_label"]
    assert report["note"].iloc[0]
    assert pd.isna(report["kappa"].iloc[0])
