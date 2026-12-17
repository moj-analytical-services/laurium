"""Tests for the labelling demo data and demo project."""

from pathlib import Path

import pandas as pd
import pytest

from laurium.labelling import demo, results, storage
from laurium.labelling.fields import FieldSpec, schema_to_specs, validate_label

SPECS = schema_to_specs(demo.DEMO_SCHEMA, demo.DEMO_DESCRIPTIONS)
FIELD_NAMES = [spec.name for spec in SPECS]
SIMULATED = list(demo.SIMULATED_ERROR_RATES)
EXAMPLES = Path(__file__).parents[1] / "examples" / "labelling"


@pytest.fixture(scope="module")
def demo_project(tmp_path_factory):
    """Create one demo project with simulated labels."""
    project = tmp_path_factory.mktemp("demo") / "project"
    demo.create_demo_project(project)
    return project


def reference_values(row: pd.Series) -> dict:
    """Return the reference labels of one row as plain Python values."""
    return {name: row[name] for name in FIELD_NAMES} | {
        "urgency": int(row["urgency"])
    }


# Demo data


def test_load_demo_data_has_40_texts_with_unique_refs():
    """The demo data has 40 texts, each with a unique ref."""
    data = demo.load_demo_data()
    assert len(data) == 40
    assert data["ref"].is_unique
    assert list(data.columns) == ["ref", "text", "channel", *FIELD_NAMES]
    assert data["text"].notna().all()


def test_demo_reference_labels_match_schema():
    """Every reference label is allowed by the demo schema."""
    data = demo.load_demo_data()
    for _, row in data.iterrows():
        assert validate_label(SPECS, reference_values(row))


def test_demo_labellers_include_demo_user_and_simulated_labellers():
    """The demo user has no simulated labels; the others do."""
    assert demo.DEMO_LABELLERS == [demo.DEMO_USER, *SIMULATED]
    assert demo.DEMO_USER not in demo.SIMULATED_ERROR_RATES


# simulate_labels


def _assignments(ids: list[str]) -> dict[str, pd.DataFrame]:
    return {
        name: pd.DataFrame({"id": ids, "text": ids, "is_overlap": True})
        for name in ("ann", "bob")
    }


def _reference(ids: list[str]) -> pd.DataFrame:
    count = len(ids)
    return pd.DataFrame(
        {
            "id": ids,
            "sentiment": (["positive", "negative", "neutral"] * count)[:count],
            "urgency": ([1, 3, 5] * count)[:count],
            "department": ["IT"] * count,
            "action_required": ["yes"] * count,
        }
    )


def test_simulate_labels_without_errors_copies_reference():
    """With no errors and no skips, the labels equal the reference."""
    ids = [f"x{number}" for number in range(12)]
    simulated = demo.simulate_labels(
        _assignments(ids),
        _reference(ids),
        SPECS,
        {"ann": 0.0, "bob": 0.0},
        skip_rate=0.0,
    )
    assert set(simulated) == {"ann", "bob"}
    for name, table in simulated.items():
        assert list(table["id"]) == ids
        assert (table["labeller"] == name).all()
        assert not table["skipped"].any()
        pd.testing.assert_frame_equal(
            table[FIELD_NAMES].astype(object),
            _reference(ids)[FIELD_NAMES].astype(object),
        )


def test_simulate_labels_with_errors_changes_every_value():
    """With an error rate of 1, every value is a different allowed value."""
    ids = [f"x{number}" for number in range(12)]
    reference = _reference(ids)
    table = demo.simulate_labels(
        _assignments(ids), reference, SPECS, {"ann": 1.0}, skip_rate=0.0
    )["ann"]
    for name in FIELD_NAMES:
        assert (table[name].to_numpy() != reference[name].to_numpy()).all()
    moves = (table["urgency"].astype(int) - reference["urgency"]).abs()
    assert (moves == 1).all()
    for _, row in table.iterrows():
        assert validate_label(SPECS, reference_values(row))


def test_simulate_labels_skips_have_no_values_and_a_note():
    """Skipped rows have missing field values and a note."""
    ids = [f"x{number}" for number in range(5)]
    table = demo.simulate_labels(
        _assignments(ids), _reference(ids), SPECS, {"ann": 0.0}, skip_rate=1.0
    )["ann"]
    assert table["skipped"].all()
    assert table[FIELD_NAMES].isna().all().all()
    assert table["note"].notna().all()


def test_simulate_labels_is_repeatable_and_depends_on_seed():
    """The same seed gives the same labels; another seed does not."""
    ids = [f"x{number}" for number in range(30)]
    args = (_assignments(ids), _reference(ids), SPECS, {"ann": 0.5})
    first = demo.simulate_labels(*args, seed=1)["ann"]
    again = demo.simulate_labels(*args, seed=1)["ann"]
    other = demo.simulate_labels(*args, seed=2)["ann"]
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(other)


def test_simulate_labels_leaves_free_text_fields_unchanged():
    """Only Literal and bool fields get errors."""
    specs = [FieldSpec(name="summary", kind="str")]
    ids = ["a", "b"]
    reference = pd.DataFrame({"id": ids, "summary": ["one", "two"]})
    table = demo.simulate_labels(
        _assignments(ids), reference, specs, {"ann": 1.0}, skip_rate=0.0
    )["ann"]
    assert list(table["summary"]) == ["one", "two"]


def test_simulate_labels_flips_bool_fields():
    """An error in a bool field gives the other value."""
    specs = [FieldSpec(name="urgent", kind="bool")]
    ids = ["a", "b"]
    reference = pd.DataFrame({"id": ids, "urgent": [True, False]})
    table = demo.simulate_labels(
        _assignments(ids), reference, specs, {"ann": 1.0}, skip_rate=0.0
    )["ann"]
    assert list(table["urgent"]) == [False, True]


# create_demo_project


def test_create_demo_project_assigns_texts(demo_project):
    """Every labeller gets the overlap texts and a share of the rest."""
    config = storage.load_config(demo_project)
    assert config.labellers == demo.DEMO_LABELLERS
    assert config.context_columns == ["channel"]
    tables = {
        name: storage.load_assignment(demo_project, config, name)
        for name in config.labellers
    }
    assert all(table["is_overlap"].sum() == 10 for table in tables.values())
    assigned = pd.concat(tables.values()).drop_duplicates("id")
    assert len(assigned) == 40
    assert "sentiment" not in tables[demo.DEMO_USER].columns


def test_create_demo_project_simulates_labels(demo_project):
    """Simulated labellers label all their texts; the demo user has none."""
    config = storage.load_config(demo_project)
    labels = results.load_labels(demo_project)
    assert demo.DEMO_USER not in set(labels["labeller"])
    for name in SIMULATED:
        assignment = storage.load_assignment(demo_project, config, name)
        own = labels.loc[labels["labeller"] == name]
        assert list(own["id"]) == list(assignment["id"])
    labelled = labels.loc[~labels["skipped"]]
    for _, row in labelled.iterrows():
        assert validate_label(SPECS, reference_values(row))
    assert labels["skipped"].any()


def test_create_demo_project_gives_partial_agreement(demo_project):
    """Simulated labellers agree often, but not always."""
    report = results.agreement_report(demo_project)
    shared = report.loc[report["n_shared"] > 0]
    assert set(shared["labeller_a"]) | set(shared["labeller_b"]) == set(
        SIMULATED
    )
    kappa = shared["cohen_kappa"].dropna()
    assert ((kappa > 0) & (kappa < 1)).any()
    assert (shared["percent_agreement"] < 100).any()


def test_create_demo_project_is_repeatable(demo_project, tmp_path):
    """A second demo project has the same simulated labels."""
    other = tmp_path / "other"
    demo.create_demo_project(other)
    pd.testing.assert_frame_equal(
        results.load_labels(demo_project), results.load_labels(other)
    )


def test_create_demo_project_without_labels(tmp_path):
    """Only empty label files are written when with_labels is False."""
    project = tmp_path / "project"
    demo.create_demo_project(project, with_labels=False)
    assert results.load_labels(project).empty


def test_create_demo_project_refuses_s3_path():
    """The demo project must be a local folder."""
    with pytest.raises(ValueError, match="local folder"):
        demo.create_demo_project("s3://bucket/demo")


def test_create_demo_project_refuses_existing_project(demo_project):
    """An existing project is not overwritten."""
    with pytest.raises(FileExistsError):
        demo.create_demo_project(demo_project)


# Static copies in examples/labelling


def test_example_feedback_csv_matches_package_data():
    """The examples copy of the demo texts is the same as the package file."""
    assert (EXAMPLES / "feedback.csv").read_bytes() == (
        demo.DEMO_DATA_FILE.read_bytes()
    )


def test_example_simulated_labels_csv_matches_code(demo_project):
    """The examples file of simulated labels matches the code output."""
    expected = demo.labels_to_csv(results.load_labels(demo_project))
    assert (EXAMPLES / "simulated_labels.csv").read_text(
        encoding="utf-8"
    ) == expected
