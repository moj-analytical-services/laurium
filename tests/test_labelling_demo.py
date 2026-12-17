"""Tests for the labelling demo datasets, project and command."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from laurium.labelling.demo import (
    available_datasets,
    compare_to_reference,
    create_demo_project,
    load_demo_dataset,
    main,
)
from laurium.labelling.errors import ProjectExistsError
from laurium.labelling.fields import fields_from_schema
from laurium.labelling.project import open_project
from laurium.labelling.session import LabellerSession

TICKET_FIELDS = ["sentiment", "urgency", "department", "action_required"]


def _stored_text(root: Path) -> str:
    return "\n".join(
        p.read_text() for p in sorted(root.rglob("*")) if p.is_file()
    )


def _label_values(project) -> pd.DataFrame:
    labels = project.labels().drop(columns="saved_at")
    return labels.sort_values(["labeller", "id"]).reset_index(drop=True)


# Datasets


def test_available_datasets():
    """Both built-in datasets are listed."""
    assert available_datasets() == ["reviews", "tickets"]


def test_reviews_dataset():
    """The reviews dataset is binary sentiment with reference labels."""
    demo = load_demo_dataset("reviews")
    assert len(demo.data) >= 30
    assert list(demo.data.columns) == ["id", "text"]
    assert list(demo.schema) == ["ai_label"]
    assert set(demo.descriptions) == {"ai_label"}
    assert set(demo.reference["ai_label"]) == {0, 1}
    assert demo.context_columns == ()


def test_tickets_dataset():
    """The tickets dataset has four fields and a channel column."""
    demo = load_demo_dataset("tickets")
    assert len(demo.data) >= 30
    assert list(demo.data.columns) == ["id", "text", "channel"]
    assert list(demo.schema) == TICKET_FIELDS
    assert set(demo.descriptions) == set(TICKET_FIELDS)
    assert demo.context_columns == ("channel",)
    fields = {f.name: f for f in fields_from_schema(demo.schema)}
    assert fields["urgency"].options == (1, 2, 3, 4, 5)
    assert fields["department"].options == (
        "IT",
        "Support",
        "Product",
        "Sales",
        "Other",
    )


@pytest.mark.parametrize("name", ["reviews", "tickets"])
def test_dataset_references_are_valid(name):
    """Every reference value is allowed by the schema."""
    demo = load_demo_dataset(name)
    assert demo.data["id"].is_unique
    assert list(demo.reference["id"]) == list(demo.data["id"])
    for field in fields_from_schema(demo.schema, demo.descriptions):
        assert field.description
        assert set(demo.reference[field.name]) <= set(field.options)


def test_unknown_dataset_lists_choices():
    """An unknown dataset name lists the available names."""
    with pytest.raises(ValueError, match="reviews, tickets"):
        load_demo_dataset("films")


def test_datasets_are_fresh_copies():
    """Changing a loaded dataset does not affect later loads."""
    first = load_demo_dataset("reviews")
    first.data.loc[0, "text"] = "changed"
    first.reference.loc[0, "ai_label"] = 99
    second = load_demo_dataset("reviews")
    assert second.data.loc[0, "text"] != "changed"
    assert second.reference.loc[0, "ai_label"] != 99


# Creating demo projects


def test_default_demo_project(tmp_path):
    """Defaults give a tickets project for three labellers."""
    project = create_demo_project(tmp_path)
    assert list(project.schema) == TICKET_FIELDS
    assert project.labellers == ["alice", "bob", "carol"]
    assert project.overlap_fraction == 0.2
    assert len(project.assignment.shared) == 8
    assert project.context_columns == ["channel"]
    assert project.progress()["n_labelled"].tolist() == [0, 0, 0]


def test_demo_project_opens_like_any_project(tmp_path):
    """A demo project opens and labels like any project."""
    create_demo_project(tmp_path, dataset="reviews", labellers=["ann", "ben"])
    project = open_project(tmp_path)
    assert list(project.schema) == ["ai_label"]
    session = LabellerSession.open(tmp_path, "ann")
    assert (
        len(session)
        == project.summary().set_index("labeller").loc["ann", "n_assigned"]
    )
    session.save_label(session.items[0].id, {"ai_label": 1})
    assert project.progress()["n_labelled"].tolist() == [1, 0]


def test_reference_labels_not_stored(tmp_path):
    """Stored items hold only ID, text and context."""
    create_demo_project(tmp_path)
    item_files = [tmp_path / "admin" / "items.jsonl"] + sorted(
        (tmp_path / "labellers").glob("*/items.jsonl")
    )
    assert len(item_files) == 4
    for path in item_files:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            assert set(record) == {"id", "text", "context"}
            assert set(record["context"]) == {"channel"}


def test_existing_project_not_overwritten(tmp_path):
    """An existing project is kept unless overwrite is set."""
    create_demo_project(tmp_path, dataset="reviews")
    before = _stored_text(tmp_path)
    with pytest.raises(ProjectExistsError):
        create_demo_project(tmp_path)
    assert _stored_text(tmp_path) == before
    project = create_demo_project(tmp_path, overwrite=True)
    assert list(project.schema) == TICKET_FIELDS


@pytest.mark.parametrize(
    "kwargs",
    [
        {"simulate_fraction": -0.1},
        {"simulate_fraction": 1.5},
        {"disagreement": -0.5},
        {"disagreement": 2},
        {"dataset": "films"},
    ],
)
def test_invalid_options_write_nothing(tmp_path, kwargs):
    """Invalid options raise before anything is written."""
    with pytest.raises(ValueError):
        create_demo_project(tmp_path, **kwargs)
    assert list(tmp_path.iterdir()) == []


# Simulated labels


def test_full_simulation(tmp_path):
    """Simulating everything labels all items and enables agreement."""
    project = create_demo_project(tmp_path, simulate_fraction=1)
    progress = project.progress()
    assert (progress["n_labelled"] == progress["n_assigned"]).all()
    assert len(project.consolidated()) == len(
        load_demo_dataset("tickets").data
    )
    agreement = project.agreement()
    assert agreement["field"].tolist() == TICKET_FIELDS
    assert (agreement["n_items"] == 8).all()


def test_partial_simulation_labels_shared_items_first(tmp_path):
    """Shared items are labelled first, leaving work to do."""
    project = create_demo_project(tmp_path, simulate_fraction=0.5)
    shared = set(
        project.restore_ids(pd.Series(list(project.assignment.shared)))
    )
    labels = project.labels()
    for labeller in project.labellers:
        labelled = set(labels.loc[labels["labeller"] == labeller, "id"])
        assert shared <= labelled
    progress = project.progress()
    assert (progress["n_labelled"] < progress["n_assigned"]).all()


def test_simulation_rounds_down(tmp_path):
    """The simulated count is rounded down."""
    project = create_demo_project(
        tmp_path, dataset="reviews", labellers=["ann"], simulate_fraction=0.99
    )
    assert project.progress()["n_labelled"].tolist() == [39]


def test_simulation_is_repeatable(tmp_path):
    """Identical settings give identical labels."""
    settings = {"dataset": "tickets", "seed": 7, "simulate_fraction": 0.6}
    first = create_demo_project(tmp_path / "a", **settings)
    second = create_demo_project(tmp_path / "b", **settings)
    pd.testing.assert_frame_equal(_label_values(first), _label_values(second))


def test_no_disagreement_matches_reference(tmp_path):
    """With no disagreement every label matches the reference."""
    project = create_demo_project(
        tmp_path, simulate_fraction=1, disagreement=0
    )
    reference = load_demo_dataset("tickets").reference
    labels = project.labels().merge(reference, on="id", suffixes=("", "_ref"))
    for field in TICKET_FIELDS:
        assert (labels[field] == labels[f"{field}_ref"]).all()
    assert (project.agreement()["percent_agreement"] == 100).all()


def test_default_disagreement_is_valid_and_present(tmp_path):
    """Default noise keeps values valid and causes disagreement."""
    project = create_demo_project(tmp_path, simulate_fraction=1)
    fields = {f.name: f for f in project.fields}
    labels = project.labels()
    for field in TICKET_FIELDS:
        assert set(labels[field]) <= set(fields[field].options)
    shared_ids = set(
        project.restore_ids(pd.Series(list(project.assignment.shared)))
    )
    shared = labels[labels["id"].isin(shared_ids)]
    n_distinct = shared.groupby("id")[TICKET_FIELDS].nunique()
    assert (n_distinct > 1).any().any()


# Reference comparison


def test_compare_to_reference_without_disagreement(tmp_path):
    """Without noise every field fully matches the reference."""
    project = create_demo_project(
        tmp_path, simulate_fraction=1, disagreement=0
    )
    comparison = compare_to_reference(project, "tickets")
    assert comparison["field"].tolist() == TICKET_FIELDS
    assert (comparison["n_items"] == 40).all()
    assert (comparison["match_rate"] == 1.0).all()


def test_compare_to_reference_counts_consolidated_values(tmp_path):
    """Only items with a consolidated value are compared."""
    project = create_demo_project(
        tmp_path, simulate_fraction=0.5, disagreement=0.4
    )
    consolidated = project.consolidated()
    comparison = compare_to_reference(project, load_demo_dataset("tickets"))
    for row in comparison.itertuples():
        assert row.n_items == consolidated[row.field].notna().sum()
        assert row.n_matching <= row.n_items
        assert row.match_rate == row.n_matching / row.n_items
    assert (comparison["match_rate"] < 1).any()


def test_compare_to_reference_with_no_labels(tmp_path):
    """With no labels nothing is compared."""
    project = create_demo_project(tmp_path, dataset="reviews")
    comparison = compare_to_reference(project, "reviews")
    assert comparison["n_items"].tolist() == [0]
    assert comparison["n_matching"].tolist() == [0]
    assert comparison["match_rate"].isna().all()


# Command line


def test_cli_creates_reviews_demo(tmp_path, capsys):
    """The command creates a project and prints launch commands."""
    location = tmp_path / "demo project"
    assert main([str(location), "--dataset", "reviews"]) == 0
    out = capsys.readouterr().out
    assert list(open_project(location).schema) == ["ai_label"]
    for labeller in ["alice", "bob", "carol"]:
        assert (
            f"python -m laurium.labelling '{location}' --labeller {labeller}"
            in out
        )
    assert "n_assigned" in out and "n_shared" in out
    assert "Simulated labels: 0" in out


def test_cli_simulates_labels(tmp_path, capsys):
    """The command can simulate labels for chosen labellers."""
    args = [str(tmp_path), "--labellers", "ann", "ben", "--simulate", "1"]
    assert main(args) == 0
    assert "Simulated labels: 48" in capsys.readouterr().out
    assert open_project(tmp_path).labellers == ["ann", "ben"]


def test_cli_refuses_to_overwrite(tmp_path, capsys):
    """The command explains how to replace an existing project."""
    assert main([str(tmp_path)]) == 0
    capsys.readouterr()
    assert main([str(tmp_path), "--dataset", "reviews"]) == 1
    err = capsys.readouterr().err
    assert "already contains a labelling project" in err
    assert "--overwrite" in err
    assert "Traceback" not in err
    assert list(open_project(tmp_path).schema) == TICKET_FIELDS
    assert main([str(tmp_path), "--dataset", "reviews", "--overwrite"]) == 0


@pytest.mark.parametrize(
    "args",
    [
        ["--simulate", "1.5"],
        ["--disagreement", "-1"],
        ["--overlap", "abc"],
        ["--dataset", "films"],
    ],
)
def test_cli_rejects_invalid_options(tmp_path, capsys, args):
    """Invalid option values fail before writing."""
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), *args])
    assert exc.value.code != 0
    assert "error" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_cli_reports_invalid_labeller(tmp_path, capsys):
    """Project validation errors are shown plainly."""
    assert main([str(tmp_path), "--labellers", "ann", "ann"]) == 1
    assert capsys.readouterr().err.startswith("Error: ")


def test_cli_help_lists_options(capsys):
    """Help describes every option and default."""
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for option in [
        "--dataset",
        "--labellers",
        "--overlap",
        "--seed",
        "--simulate",
        "--disagreement",
        "--overwrite",
    ]:
        assert option in out
    assert "default: tickets" in out


# Notebook

NOTEBOOK = (
    Path(__file__).parents[1] / "notebooks" / "marimo" / "labelling_demo.py"
)


def _notebook_app():
    pytest.importorskip("marimo")
    spec = importlib.util.spec_from_file_location("labelling_demo", NOTEBOOK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.app


def test_notebook_waits_for_settings():
    """Before the form is submitted the notebook stops cleanly."""
    _, defs = _notebook_app().run()
    assert "settings" in defs
    assert "comparison" not in defs


def test_notebook_walkthrough(tmp_path):
    """Submitted settings create a project and show every results table."""
    location = str(tmp_path / "demo")
    settings = SimpleNamespace(
        value={
            "dataset": "tickets",
            "labellers": "alice, bob , carol",
            "overlap": 0.2,
            "simulate": 1.0,
            "disagreement": 0.0,
            "location": location,
            "overwrite": False,
        }
    )
    _, defs = _notebook_app().run(
        defs={"settings": settings, "refresh": SimpleNamespace(value=False)}
    )
    assert defs["project"].labellers == ["alice", "bob", "carol"]
    progress = defs["progress"]
    assert (progress["n_labelled"] == progress["n_assigned"]).all()
    assert len(defs["consolidated"]) == 40
    assert defs["agreement"]["field"].tolist() == TICKET_FIELDS
    assert (defs["comparison"]["match_rate"] == 1.0).all()


def test_notebook_shows_creation_errors(tmp_path):
    """Invalid settings leave no project instead of raising."""
    settings = SimpleNamespace(
        value={
            "dataset": "reviews",
            "labellers": "ann, ann",
            "overlap": 0.2,
            "simulate": 0.0,
            "disagreement": 0.15,
            "location": str(tmp_path),
            "overwrite": False,
        }
    )
    _, defs = _notebook_app().run(
        defs={"settings": settings, "refresh": SimpleNamespace(value=False)}
    )
    assert defs["project"] is None
    assert "comparison" not in defs
