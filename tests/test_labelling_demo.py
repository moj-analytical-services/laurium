"""Tests for the human labelling demo data and Simulated Responses."""

from typing import Annotated

import pandas as pd
import pytest
from pydantic import Field

from laurium.labelling import (
    create_assignments,
    demo,
    merge_assignments,
    open_assignment,
)
from laurium.labelling.demo import (
    DEMO_DESCRIPTIONS,
    DEMO_GUIDELINES,
    DEMO_SCHEMA,
    load_demo_records,
    simulate_responses,
)

GARBLED_ID = "FB-020"


def make_demo_project(location, schema=DEMO_SCHEMA, df=None):
    """Create a demo project for alice, bob and carol with 25% overlap."""
    create_assignments(
        load_demo_records() if df is None else df,
        schema,
        DEMO_DESCRIPTIONS,
        labellers=["alice", "bob", "carol"],
        location=location,
        text_column="text",
        id_column="feedback_id",
        context_columns=["channel"],
        guidelines=DEMO_GUIDELINES,
        overlap=0.25,
        seed=0,
    )


def test_demo_records_set_up_a_labelling_project(tmp_path):
    """The demo data and Schema go straight into ``create_assignments``."""
    df = load_demo_records()

    create_assignments(
        df,
        DEMO_SCHEMA,
        DEMO_DESCRIPTIONS,
        labellers=["alice"],
        location=tmp_path,
        text_column="text",
        id_column="feedback_id",
        context_columns=["channel"],
        guidelines=DEMO_GUIDELINES,
    )

    assert list(df.columns) == ["feedback_id", "text", "channel"]
    assert len(df) == 20
    assert df["feedback_id"].is_unique
    assert len(open_assignment(tmp_path, "alice").records) == 20


def test_simulated_labellers_respond_to_every_record(tmp_path):
    """Chosen Labellers get a Response for every Record; others none."""
    make_demo_project(tmp_path)

    simulate_responses(tmp_path, labellers=["bob", "carol"], seed=0)

    progress = merge_assignments(tmp_path).progress.set_index("labeller")
    assert progress.loc["bob", "remaining"] == 0
    assert progress.loc["carol", "remaining"] == 0
    assert progress.loc["alice", "remaining"] == 10


def test_garbled_record_is_skipped_with_a_reason(tmp_path):
    """Every simulated Labeller Skips the garbled Record, and only that."""
    make_demo_project(tmp_path)

    simulate_responses(tmp_path, seed=0)

    labels = merge_assignments(tmp_path).labels
    skips = labels[labels["skipped"].astype(bool)]
    assert set(skips["feedback_id"]) == {GARBLED_ID}
    assert set(skips["skip_reason"]) == {"Text is garbled"}


def test_completion_fills_that_share_of_each_assignment(tmp_path):
    """60% completion of a 10-Record Assignment leaves 4 to do."""
    make_demo_project(tmp_path)

    simulate_responses(tmp_path, labellers=["carol"], completion=0.6, seed=0)

    progress = merge_assignments(tmp_path).progress.set_index("labeller")
    assert progress.loc["carol", "remaining"] == 4


def test_existing_responses_are_kept_and_count_towards_completion(tmp_path):
    """A person's labels survive, and re-running changes nothing."""
    make_demo_project(tmp_path)
    alice = open_assignment(tmp_path, "alice")
    first = alice.records[0]
    alice.skip(first.id, reason="Not sure")

    simulate_responses(tmp_path, labellers=["alice"], completion=0.5, seed=0)
    before = merge_assignments(tmp_path).labels
    simulate_responses(tmp_path, labellers=["alice"], completion=0.5, seed=1)
    after = merge_assignments(tmp_path).labels

    kept = open_assignment(tmp_path, "alice").response(first.id)
    assert kept.skip_reason == "Not sure"
    assert len(after) == 5
    pd.testing.assert_frame_equal(before, after)


def test_same_seed_gives_same_responses(tmp_path):
    """Simulated Responses are reproducible from the seed."""
    labels = []
    for name in ["first", "second"]:
        make_demo_project(tmp_path / name)
        simulate_responses(tmp_path / name, seed=7)
        labels.append(
            merge_assignments(tmp_path / name).labels.drop(columns="timestamp")
        )

    pd.testing.assert_frame_equal(*labels)


def test_simulated_labellers_mostly_but_not_always_agree(tmp_path):
    """Agreement is high, but the ambiguous Records cause disagreement."""
    make_demo_project(tmp_path)

    simulate_responses(tmp_path, seed=0)

    agreement = merge_assignments(tmp_path).agreement()
    assert agreement["percent_agreement"].mean() > 0.5
    assert agreement["percent_agreement"].min() < 1


def test_project_with_some_demo_fields_gets_only_those(tmp_path):
    """A project using part of the demo Schema is simulated on that part."""
    schema = {k: DEMO_SCHEMA[k] for k in ["sentiment", "action_required"]}
    make_demo_project(tmp_path, schema=schema)

    simulate_responses(tmp_path, labellers=["bob"], seed=0)

    labels = merge_assignments(tmp_path).labels
    labelled = labels[~labels["skipped"].astype(bool)]
    assert set(labelled["sentiment"]) <= {"positive", "negative", "neutral"}
    assert "urgency" not in labels.columns


def test_project_with_a_non_demo_field_is_rejected(tmp_path):
    """Fields outside the demo Schema cannot be simulated."""
    make_demo_project(tmp_path, schema={**DEMO_SCHEMA, "priority": bool})

    with pytest.raises(ValueError, match="priority"):
        simulate_responses(tmp_path, seed=0)

    assert merge_assignments(tmp_path).labels.empty


def test_project_with_a_changed_demo_field_is_rejected(tmp_path):
    """A demo Field name with a different type cannot be simulated."""
    narrower = Annotated[int, Field(ge=1, le=3)]
    make_demo_project(tmp_path, schema={**DEMO_SCHEMA, "urgency": narrower})

    with pytest.raises(ValueError, match="urgency"):
        simulate_responses(tmp_path, seed=0)

    assert merge_assignments(tmp_path).labels.empty


def test_project_with_non_demo_records_is_rejected(tmp_path):
    """Records whose text is not demo feedback cannot be simulated."""
    df = load_demo_records()
    df.loc[0, "text"] = "Some feedback that isn't part of the demo."
    make_demo_project(tmp_path, df=df)

    with pytest.raises(ValueError, match="not demo"):
        simulate_responses(tmp_path, seed=0)

    assert merge_assignments(tmp_path).labels.empty


def test_demo_script_sets_up_a_project_and_launches_for_alice(
    tmp_path, monkeypatch, capsys
):
    """The script prepares a part-labelled project, then relaunches it."""
    launches = []
    monkeypatch.setattr(
        demo,
        "launch",
        lambda location, labeller, **kwargs: launches.append(
            (str(location), labeller, kwargs)
        ),
    )
    location = tmp_path / "proj"

    demo.main(["--location", str(location), "--port", "2718"])

    progress = merge_assignments(location).progress.set_index("labeller")
    assert progress["remaining"].to_dict() == {
        "alice": 10,
        "bob": 0,
        "carol": 4,
    }
    assert launches == [(str(location), "alice", {"port": 2718})]
    assert str(location) in capsys.readouterr().out

    alice = open_assignment(location, "alice")
    alice.skip(alice.records[0].id, reason="Later")
    demo.main(["--location", str(location)])

    progress = merge_assignments(location).progress.set_index("labeller")
    assert progress.loc["alice", "remaining"] == 9
    assert launches[-1] == (str(location), "alice", {"port": None})


def test_partly_simulated_labellers_cover_the_overlap_subset(tmp_path):
    """Shared Records are done first, so agreement covers all of them."""
    make_demo_project(tmp_path)

    simulate_responses(tmp_path, labellers=["carol"], completion=0.6, seed=0)
    simulate_responses(tmp_path, labellers=["alice", "bob"], seed=0)

    agreement = merge_assignments(tmp_path).agreement()
    assert (agreement["n_records"] + agreement["n_skipped"]).tolist() == [
        5
    ] * 5
