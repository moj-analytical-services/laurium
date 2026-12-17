"""Tests for the fictional labelling demo data (spec 002)."""

import re
import subprocess
import sys
from importlib import resources
from pathlib import Path
from typing import Literal

import pandas as pd
import pytest

from laurium.labelling import (
    DemoData,
    LabellingError,
    LabellingProject,
    LabellingSession,
    create_demo_project,
    demo,
    load_demo,
)


@pytest.fixture(scope="module")
def raw_demo() -> pd.DataFrame:
    """Read the packaged demo CSV, including the hidden ``sim_*`` columns."""
    path = resources.files("laurium.labelling") / "data" / "demo_feedback.csv"
    with path.open("r", encoding="utf-8") as handle:
        return pd.read_csv(handle, dtype=str, keep_default_na=False)


SENTIMENTS = ["positive", "negative", "neutral"]
URGENCIES = ["1", "2", "3", "4", "5"]
DEPARTMENTS = ["IT", "Support", "Product", "Sales", "Other"]
ACTIONS = ["yes", "no"]
CHANNELS = {"web form", "email", "phone", "app review"}
PUBLIC_COLUMNS = ["feedback_id", "text", "channel", "received_on"]
SIM_COLUMNS = [
    "sim_sentiment",
    "sim_urgency",
    "sim_department",
    "sim_action_required",
]


def test_dataset_shape_and_columns(raw_demo):
    """The CSV has 200 rows and the documented columns."""
    assert list(raw_demo.columns) == PUBLIC_COLUMNS + SIM_COLUMNS
    assert len(raw_demo) == 200


def test_dataset_ids_channels_and_dates(raw_demo):
    """Ids, channels and dates follow the DemoRecord rules."""
    assert raw_demo["feedback_id"].tolist() == [
        f"FB-{i:04d}" for i in range(1, 201)
    ]
    assert set(raw_demo["channel"]) <= CHANNELS
    assert set(raw_demo["channel"]) == CHANNELS
    dates = pd.to_datetime(raw_demo["received_on"], format="%Y-%m-%d")
    assert dates.min() >= pd.Timestamp("2026-01-01")
    assert dates.max() <= pd.Timestamp("2026-06-30")


def test_dataset_texts_are_non_empty_and_bounded(raw_demo):
    """No text is empty or over the length limit."""
    words = raw_demo["text"].str.split().str.len()
    assert (raw_demo["text"].str.strip() != "").all()
    assert words.min() >= 1
    assert words.max() <= 320


@pytest.mark.parametrize(
    ("column", "allowed"),
    [
        ("sim_sentiment", SENTIMENTS),
        ("sim_urgency", URGENCIES),
        ("sim_department", DEPARTMENTS),
        ("sim_action_required", ACTIONS),
    ],
)
def test_every_allowed_value_has_five_records(raw_demo, column, allowed):
    """Every allowed value is the base answer for five or more records."""
    counts = raw_demo[column].value_counts()
    assert set(counts.index) <= set(allowed)
    for value in allowed:
        assert counts.get(value, 0) >= 5, value


def test_dataset_includes_awkward_records(raw_demo):
    """Long, one-word, HTML-like and non-ASCII records are present."""
    texts = raw_demo["text"]
    words = texts.str.split().str.len()
    assert ((words > 150) & texts.str.contains("\n\n")).any()
    assert (words == 1).any()
    assert texts.str.contains("[<>&]").any()
    assert texts.map(lambda t: not t.isascii()).any()


def test_first_twenty_rows_are_representative(raw_demo):
    """The first 20 rows cover every sentiment and three departments."""
    head = raw_demo.head(20)
    assert set(head["sim_sentiment"]) == set(SENTIMENTS)
    assert head["sim_department"].nunique() >= 3


def test_dataset_file_is_small():
    """The data file adds less than 1 MB."""
    path = resources.files("laurium.labelling") / "data" / "demo_feedback.csv"
    assert len(path.read_bytes()) < 1_000_000


@pytest.mark.parametrize(
    "pattern",
    [
        r"[\w.+-]+@[\w-]+\.[\w.]+",  # email address
        r"(?:\+44\s?|\b0)\d{2,4}[\s-]?\d{3,4}[\s-]?\d{3,4}\b",  # UK phone
        r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b",  # UK postcode
        r"https?://|www\.",  # URL
        r"\b[A-Z]{2,}[-/]?\d{6,}\b",  # account or case reference
        r"\b(?:Mr|Mrs|Ms|Miss|Dr)\.?\s+[A-Z][a-z]+",  # titled name
    ],
)
def test_dataset_has_no_personal_data_patterns(raw_demo, pattern):
    """No text looks like personal or reference data."""
    matches = raw_demo["text"].str.extract(f"({pattern})")[0].dropna()
    assert matches.empty, matches.tolist()


README_SCHEMA = {
    "sentiment": Literal["positive", "negative", "neutral"],
    "urgency": Literal[1, 2, 3, 4, 5],
    "department": Literal["IT", "Support", "Product", "Sales", "Other"],
    "action_required": Literal["yes", "no"],
}
README_DESCRIPTIONS = {
    "sentiment": "Customer's emotional tone",
    "urgency": "How quickly this needs attention (1=low, 5=urgent)",
    "department": "Which department should handle this",
    "action_required": "Whether immediate action is needed",
}


def test_load_demo_returns_public_columns_only():
    """load_demo returns public columns and the README schema."""
    demo = load_demo()
    assert isinstance(demo, DemoData)
    data, schema, descriptions = demo
    assert list(data.columns) == PUBLIC_COLUMNS
    assert len(data) == 200
    assert all(pd.api.types.is_string_dtype(data[c]) for c in data.columns)
    assert schema == README_SCHEMA
    assert descriptions == README_DESCRIPTIONS


def test_load_demo_is_deterministic_and_fresh():
    """Each call returns equal but independent objects."""
    first = load_demo()
    first.data.loc[0, "text"] = "changed"
    first.schema.pop("urgency")
    first.descriptions.clear()
    second, third = load_demo(), load_demo()
    pd.testing.assert_frame_equal(second.data, third.data)
    assert second.data.loc[0, "text"] != "changed"
    assert "urgency" in second.schema
    assert second.descriptions == README_DESCRIPTIONS


def test_load_demo_subset_is_prefix():
    """A subset is always the first n records."""
    full = load_demo().data
    subset = load_demo(20).data
    pd.testing.assert_frame_equal(subset, full.head(20))
    assert len(load_demo(1).data) == 1
    assert len(load_demo(200).data) == 200


@pytest.mark.parametrize("n", [0, 201, -1, 2.5, "20", True])
def test_load_demo_rejects_invalid_n(n):
    """Invalid n raises LabellingError."""
    with pytest.raises(LabellingError, match="between 1 and 200"):
        load_demo(n)


def test_load_demo_feeds_project_creation(tmp_path):
    """Demo data passes straight into project creation and labelling."""
    data, schema, descriptions = load_demo()
    location = str(tmp_path / "project")
    project = LabellingProject.create(
        data,
        schema,
        location,
        ["ann", "ben"],
        descriptions=descriptions,
        id_column="feedback_id",
    )
    session = LabellingSession.open(location, "ann")
    session.save(
        {
            "sentiment": "neutral",
            "urgency": 2,
            "department": "Other",
            "action_required": "no",
        }
    )
    collected = project.collect()
    assert {"channel", "received_on"} <= set(collected.columns)
    assert (collected["status"] == "labelled").sum() == 1


def test_demo_module_imports_without_marimo():
    """The demo module needs core dependencies only."""
    code = (
        "import sys; sys.modules['marimo'] = None; "
        "import laurium.labelling.demo as d; d.load_demo(5)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.fixture(scope="module")
def demo_project(tmp_path_factory):
    """Default pre-filled demo project, shared by read-only tests."""
    return create_demo_project(str(tmp_path_factory.mktemp("demo") / "p"))


def test_demo_project_defaults(demo_project):
    """The demo project uses the documented defaults."""
    assert demo_project.labellers == ["alice", "bob", "carol"]
    assert demo_project.overlap == 0.1
    assert demo_project.seed == 42
    counts = demo_project.assignments()["labeller_id"].value_counts()
    assert counts.to_dict() == {"alice": 80, "bob": 80, "carol": 80}


def test_demo_project_progress_meets_targets(demo_project):
    """Each fictional labeller is part-way through (SC-004)."""
    progress = demo_project.progress().set_index("labeller_id")
    done = progress["labelled"] + progress["flagged"]
    assert done.to_dict() == {"alice": 56, "bob": 40, "carol": 28}
    ratio = done / progress["assigned"]
    assert ratio.between(0.2, 0.8).all()
    assert (progress["flagged"] == 2).all()
    assert (progress["remaining"] > 0).all()


def test_demo_project_flags_have_comments_and_avoid_overlap(demo_project):
    """Flags carry comments and skip overlap records."""
    collected = demo_project.collect()
    flagged = collected.loc[collected["status"] == "flagged"]
    assert len(flagged) == 6
    assert flagged["comment"].str.len().gt(0).all()
    assert not flagged["is_overlap"].any()
    overlap = collected.loc[collected["is_overlap"]]
    assert (overlap["status"] == "labelled").all()


def test_demo_project_consensus_and_agreement(demo_project):
    """Consensus and agreement show meaningful results (SC-004)."""
    consensus = demo_project.consensus()
    statuses = consensus.filter(like="__agreement").stack()
    assert (statuses == "agreed").any()
    assert (statuses == "disagreed").any()
    first_overlap = sorted(
        demo_project.assignments().query("is_overlap")["record_id"].unique()
    )[0]
    row = consensus.set_index("record_id").loc[first_overlap]
    assert (row.filter(like="__agreement") == "agreed").all()
    report = demo_project.agreement()
    assert report["kappa"].notna().all()
    assert report["note"].isna().all()


def test_demo_project_resumes_at_unfinished_record(demo_project):
    """A labeller's session opens at an unfinished record."""
    session = LabellingSession.open(demo_project.location, "bob")
    assert session.current.label is None
    assert session.completed == 40


def _without_timestamps(project):
    return project.collect().drop(columns=["saved_at"])


def test_demo_project_is_deterministic(demo_project, tmp_path):
    """Same settings give the same assignments and labels (SC-003)."""
    again = create_demo_project(str(tmp_path / "again"))
    pd.testing.assert_frame_equal(
        demo_project.assignments(), again.assignments()
    )
    pd.testing.assert_frame_equal(
        _without_timestamps(demo_project), _without_timestamps(again)
    )


def test_demo_project_without_prefill(tmp_path):
    """prefill=False leaves every record unlabelled."""
    project = create_demo_project(str(tmp_path / "p"), prefill=False)
    assert (project.collect()["status"] == "unlabelled").all()


def test_demo_project_custom_labellers(tmp_path):
    """Only built-in fictional labellers are pre-filled."""
    custom = create_demo_project(str(tmp_path / "a"), ["dan", "erin"])
    assert (custom.collect()["status"] == "unlabelled").all()
    mixed = create_demo_project(str(tmp_path / "b"), ["alice", "dan"])
    progress = mixed.progress().set_index("labeller_id")
    assert (
        progress.loc["alice", "remaining"] < progress.loc["alice", "assigned"]
    )
    assert progress.loc["dan", "remaining"] == progress.loc["dan", "assigned"]


def test_demo_project_small_subset(tmp_path):
    """A demo project can use a small subset."""
    project = create_demo_project(str(tmp_path / "p"), n=20)
    assert project.assignments()["record_id"].nunique() == 20


def _snapshot(root):
    return {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def test_demo_project_refuses_existing_project(tmp_path):
    """An existing project is never overwritten (FR-011)."""
    location = tmp_path / "p"
    create_demo_project(str(location))
    before = _snapshot(location)
    with pytest.raises(LabellingError, match="already contains a labelling"):
        create_demo_project(str(location))
    assert _snapshot(location) == before


def test_demo_project_forces_a_disagreement(tmp_path, monkeypatch):
    """The fallback guarantees a disagreement."""
    monkeypatch.setattr(demo, "_DEVIATION_PROBABILITY", 0.0)
    project = create_demo_project(str(tmp_path / "p"))
    statuses = project.consensus().filter(like="__agreement").stack()
    assert (statuses == "disagreed").sum() == 1
    assert project.agreement()["kappa"].notna().all()


REPO_ROOT = Path(__file__).resolve().parents[1]


def _python_blocks(path: Path, section: str | None = None) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if section is not None:
        start = text.index(f"\n{section}\n")
        end = text.find("\n## ", start + len(section) + 2)
        text = text[start : end if end != -1 else None]
    return re.findall(r"^```python\n(.*?)^```", text, re.M | re.S)


@pytest.mark.parametrize(
    ("document", "section"),
    [("README.md", "## Human labelling"), ("docs/labelling.md", None)],
)
def test_documentation_examples_run(document, section, tmp_path, monkeypatch):
    """Documented Python examples run unchanged (SC-005)."""
    blocks = _python_blocks(REPO_ROOT / document, section)
    assert any("load_demo" in block for block in blocks)
    monkeypatch.chdir(tmp_path)
    namespace: dict = {}
    for block in blocks:
        exec(compile(block, document, "exec"), namespace)
