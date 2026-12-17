"""Tests for scripts/labelling_demo.py."""

from __future__ import annotations

import importlib.util
import random
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from laurium.labelling import latest_labels, load_fields

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "labelling_demo.py"


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    """Return the demo script loaded as a module."""
    spec = importlib.util.spec_from_file_location("labelling_demo", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def demo_job(demo, tmp_path):
    """Return the demo job and its records, set up under ``tmp_path``."""
    return demo.set_up_demo(tmp_path / "demo")


def test_demo_data_answers_fit_the_schema(demo):
    """Every reference answer in the demo data is allowed by the schema."""
    feedback = demo.load_feedback()
    fields = load_fields(demo.SCHEMA, demo.DESCRIPTIONS)

    for field in fields:
        for value in feedback[field.name]:
            field.coerce(value)
    assert feedback["id"].is_unique
    assert feedback["text"].notna().all()


def test_set_up_demo_stores_only_id_and_text(demo_job, demo):
    """The job holds every comment's text, keyed by ID, and nothing else."""
    job, _ = demo_job
    feedback = demo.load_feedback()

    assert job.texts == dict(
        zip(feedback["id"], feedback["text"], strict=True)
    )


def test_set_up_demo_labels_every_shared_row_once_per_labeller(demo_job):
    """Each labeller labels each shared row once, with one skip and unsure."""
    job, records = demo_job
    shared = [r for r in records if r.row_id in job.allocation.shared]

    assert Counter((r.labeller, r.row_id) for r in shared) == Counter(
        {
            (name, row): 1
            for name in job.allocation.labellers
            for row in job.allocation.shared
        }
    )
    assert Counter(r.status for r in shared) == Counter(
        {"labelled": len(shared) - 2, "skipped": 1, "unsure": 1}
    )


def test_set_up_demo_leaves_half_of_own_rows_unlabelled(demo_job):
    """Half of each labeller's own rows are left to label in the app."""
    job, records = demo_job
    latest = latest_labels(records)

    for name, own in job.allocation.assigned.items():
        unlabelled = [row for row in own if (name, row) not in latest]
        assert len(unlabelled) == len(own) - len(own) // 2


def test_set_up_demo_gives_agreement_for_every_field(demo, demo_job):
    """Agreement is scored for every field, leaving out the skip and unsure."""
    job, records = demo_job

    scores = demo.agreement(job, records)

    assert list(scores["field"]) == list(demo.SCHEMA)
    assert scores["kappa"].notna().all()
    assert (scores["n_excluded"] == 2).all()


def test_simulate_answer_without_noise_gives_reference(demo):
    """With no noise, the reference answer is given in the field's type."""
    (field,) = load_fields({"urgency": demo.SCHEMA["urgency"]}, {})

    assert demo.simulate_answer(field, "3", random.Random(0), 0.0) == 3


@pytest.mark.parametrize(("reference", "allowed"), [("1", {2}), ("3", {2, 4})])
def test_simulate_answer_on_a_scale_moves_one_step(demo, reference, allowed):
    """A different answer on a numeric scale is one step away."""
    (field,) = load_fields({"urgency": demo.SCHEMA["urgency"]}, {})

    answers = {
        demo.simulate_answer(field, reference, random.Random(seed), 1.0)
        for seed in range(20)
    }

    assert answers == allowed


def test_simulate_answer_with_noise_gives_another_option(demo):
    """A different answer to a choice is one of the other options."""
    (field,) = load_fields({"sentiment": demo.SCHEMA["sentiment"]}, {})

    answers = {
        demo.simulate_answer(field, "neutral", random.Random(seed), 1.0)
        for seed in range(20)
    }

    assert answers == {"positive", "negative"}


def test_main_prints_agreement_and_app_command(demo, tmp_path, capsys):
    """The script reports agreement and how to open the app."""
    location = tmp_path / "demo"

    assert demo.main([str(location), "--labellers", "ann, ben"]) == 0

    output = capsys.readouterr().out
    assert "cohen" in output
    assert f"python -m laurium.labelling {location}" in output
    assert "ann, ben" in output


def test_main_at_existing_job_exits_with_message(demo, tmp_path, capsys):
    """Running twice at one location stops with a clear message."""
    location = str(tmp_path / "demo")
    demo.main([location])

    with pytest.raises(SystemExit) as exit_info:
        demo.main([location])

    assert exit_info.value.code == 2
    assert "already holds a job" in capsys.readouterr().err
