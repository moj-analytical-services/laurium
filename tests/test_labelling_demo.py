"""Tests for the labelling demo data."""

import pandas as pd
import pytest

from laurium.labelling import LabellingProject, parse_schema
from laurium.labelling.demo import (
    SCHEMA,
    TRUE_PREFIX,
    create_demo_project,
    main,
    make_feedback_data,
)


def test_feedback_data_is_reproducible_and_valid():
    """The same seed gives the same data, with valid true labels."""
    data = make_feedback_data(50, seed=1)
    pd.testing.assert_frame_equal(data, make_feedback_data(50, seed=1))
    assert not data.equals(make_feedback_data(50, seed=2))

    assert data["feedback_id"].is_unique
    assert list(data.columns) == [
        "feedback_id",
        "text",
        "channel",
        "submitted",
        *(TRUE_PREFIX + field for field in SCHEMA),
    ]
    for spec in parse_schema(SCHEMA):
        for value in data[TRUE_PREFIX + spec.name]:
            spec.validate(value)


def test_demo_project_hides_true_labels_and_simulates_labelling(tmp_path):
    """Labellers only see the feedback, and simulated labels disagree."""
    project = create_demo_project(tmp_path / "demo", n=60, seed=0)

    for name in project.labellers:
        columns = set(project.items_for(name).columns)
        assert columns == {"item_id", "text", "channel", "submitted"}
    root_items = pd.read_csv(tmp_path / "demo" / "items.csv")
    assert not any(c.startswith(TRUE_PREFIX) for c in root_items.columns)

    progress = project.progress().set_index("labeller")
    assert (progress.loc[["alice", "bob"], "remaining"] == 0).all()
    assert progress.loc["carol", "remaining"] > 0

    report = project.agreement_report()
    assert set(report["field"]) == set(SCHEMA)
    assert (report["percent_agreement"] < 1).any()

    exported = project.export()
    assert (exported["n_labels"] < exported["n_assigned"]).any()


def test_main_without_simulated_labels(tmp_path, capsys):
    """The CLI creates an unlabelled project and says how to open it."""
    root = tmp_path / "demo"
    assert main(["--root", str(root), "--n", "20", "--no-simulate"]) == 0
    out = capsys.readouterr().out
    assert f"laurium-label --project {root} --labeller carol" in out

    project = LabellingProject.load(root)
    assert project.collect_labels().empty

    assert main(["--root", str(root)]) == 1
    assert "already exists" in capsys.readouterr().out


@pytest.mark.parametrize("n", [0, -1])
def test_feedback_data_needs_items(n):
    """At least one item is needed."""
    with pytest.raises(ValueError, match="at least 1"):
        make_feedback_data(n)
