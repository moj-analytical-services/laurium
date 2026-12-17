"""Tests for the human labelling Streamlit app."""

import sys
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest  # noqa: E402

from laurium.labelling import app, identity, labels, storage  # noqa: E402
from laurium.labelling.fields import FieldSpec  # noqa: E402

APP_FILE = str(Path(app.__file__))
TIME = pd.Timestamp("2026-01-01T12:00:00Z")

SPECS = [
    FieldSpec(
        name="sentiment",
        kind="literal",
        values=["positive", "negative"],
        description="Tone",
    ),
    FieldSpec(name="urgent", kind="bool"),
    FieldSpec(name="summary", kind="str"),
    FieldSpec(name="priority", kind="int"),
    FieldSpec(name="score", kind="float"),
]


# Pure helpers


def test_parse_app_args_returns_project_path():
    """The project path is the first script argument."""
    assert app.parse_app_args(["app.py", "s3://b/p"]) == app.AppArgs(
        project_path="s3://b/p", labeller=None
    )


def test_parse_app_args_without_argument_raises():
    """A clear error is raised if no project path is given."""
    with pytest.raises(ValueError, match="project path"):
        app.parse_app_args(["app.py"])


def test_parse_app_args_reads_labeller_for_local_project():
    """'--labeller NAME' after a local project path sets the labeller."""
    assert app.parse_app_args(
        ["app.py", "./proj", "--labeller", "demo_user"]
    ) == app.AppArgs(project_path="./proj", labeller="demo_user")


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["app.py", "s3://b/p", "--labeller", "ann"], "local project folder"),
        (["app.py", "./proj", "--labeller", "../ann"], "labeller name"),
        (["app.py", "./proj", "--labeller"], "Unknown app arguments"),
        (["app.py", "./proj", "--other", "x"], "Unknown app arguments"),
        (["app.py", "./proj", "extra"], "Unknown app arguments"),
    ],
)
def test_parse_app_args_rejects_bad_arguments(argv, message):
    """Bad arguments, or a labeller for an S3 project, raise a ValueError."""
    with pytest.raises(ValueError, match=message):
        app.parse_app_args(argv)


@pytest.mark.parametrize(
    ("done", "start", "expected"),
    [
        (set(), 0, 0),
        ({"a"}, 0, 1),
        ({"a", "b"}, 0, 2),
        ({"b"}, 2, 2),
        ({"c"}, 2, 0),
        ({"a", "c"}, 2, 1),
        ({"a", "b", "c"}, 1, None),
    ],
)
def test_next_unlabelled_position(done, start, expected):
    """Search starts at `start` and wraps around to the beginning."""
    assert (
        app.next_unlabelled_position(["a", "b", "c"], done, start) == expected
    )


def test_next_unlabelled_position_with_no_items():
    """There is no unlabelled item when nothing is assigned."""
    assert app.next_unlabelled_position([], set(), 0) is None


def test_labelled_ids_uses_python_values():
    """Labelled ids come from the label table."""
    table = labels.upsert_label(
        labels.empty_labels(SPECS[:1]),
        SPECS[:1],
        np.int64(7),
        "ann",
        None,
        True,
        "",
        TIME,
    )
    assert app.labelled_ids(table) == {7}


@pytest.mark.parametrize(
    ("value", "options", "expected"),
    [
        ("negative", ["positive", "negative"], "negative"),
        (1.0, [1, 2], 1),
        (np.int64(2), [1, 2], 2),
        (np.float64(0.5), [0.5, 1.5], 0.5),
        (np.bool_(False), [True, False], False),
        (pd.NA, ["a"], None),
        (None, ["a"], None),
        (np.nan, [1.0], None),
        ("other", ["a"], None),
        (1, [True, False], None),
        (True, [1, 2], None),
    ],
)
def test_match_option(value, options, expected):
    """Stored values are matched back to the option with the same value."""
    result = app.match_option(value, options)
    assert result == expected
    assert type(result) is type(expected)


def test_form_defaults_without_label_are_empty():
    """A new item has no default values."""
    defaults = app.form_defaults(SPECS, None)
    assert defaults == app.FormDefaults(
        values={spec.name: None for spec in SPECS}, skipped=False, note=""
    )


def test_form_defaults_from_saved_label():
    """An existing label gives default values with Python types."""
    values = {
        "sentiment": "negative",
        "urgent": False,
        "summary": "Short",
        "priority": 3,
        "score": 0.25,
    }
    table = labels.upsert_label(
        labels.empty_labels(SPECS), SPECS, "x", "ann", values, False, "n", TIME
    )
    defaults = app.form_defaults(SPECS, app.find_label(table, "x"))
    assert defaults == app.FormDefaults(values=values, skipped=False, note="n")
    assert type(defaults.values["priority"]) is int
    assert type(defaults.values["urgent"]) is bool


def test_form_defaults_from_skipped_label():
    """A skipped label has no field values."""
    table = labels.upsert_label(
        labels.empty_labels(SPECS), SPECS, "x", "ann", None, True, "", TIME
    )
    defaults = app.form_defaults(SPECS, app.find_label(table, "x"))
    assert defaults == app.FormDefaults(
        values={spec.name: None for spec in SPECS}, skipped=True, note=""
    )


def test_find_label_returns_none_for_unlabelled_item():
    """An item without a label has no saved label."""
    assert app.find_label(labels.empty_labels(SPECS), "x") is None


def test_missing_fields_lists_empty_fields_in_order():
    """None and blank text count as missing."""
    values = {
        "sentiment": None,
        "urgent": False,
        "summary": "  ",
        "priority": 0,
        "score": None,
    }
    assert app.missing_fields(SPECS, values) == [
        "sentiment",
        "summary",
        "score",
    ]


def test_clean_values_converts_numbers():
    """Numbers are converted to the field type."""
    values = {
        "sentiment": "positive",
        "urgent": True,
        "summary": "Text",
        "priority": 2.0,
        "score": 1,
    }
    cleaned = app.clean_values(SPECS, values)
    assert cleaned == values
    assert type(cleaned["priority"]) is int
    assert type(cleaned["score"]) is float


# App smoke tests


@pytest.fixture()
def project(tmp_path):
    """Create a small local project for labeller 'ann'."""
    path = tmp_path / "project"
    storage.create_labelling_project(
        data=pd.DataFrame(
            {
                "ref": ["a1", "a2", "a3"],
                "feedback": ["First text", "Second text", "Third text"],
                "channel": ["web", "app", "phone"],
            }
        ),
        schema={
            "sentiment": Literal["positive", "negative"],
            "priority": int,
        },
        descriptions={"sentiment": "Customer tone"},
        labellers=["ann"],
        project_path=path,
        text_column="feedback",
        id_column="ref",
        context_columns=["channel"],
    )
    return str(path)


@pytest.fixture()
def run_app(project, monkeypatch):
    """Return a function that runs the app as a given labeller."""

    def _run(labeller="ann"):
        monkeypatch.setattr(sys, "argv", ["app.py", project])
        monkeypatch.setattr(identity, "get_current_labeller", lambda: labeller)
        return AppTest.from_file(APP_FILE, default_timeout=30).run()

    return _run


@pytest.fixture()
def order(project):
    """Return the assignment table of 'ann', in labelling order."""
    config = storage.load_config(project)
    return storage.load_assignment(project, config, "ann")


def saved_labels(project):
    """Load the labels saved by 'ann'."""
    config = storage.load_config(project)
    return storage.load_labeller_labels(project, config, "ann")


def markdown(at):
    """Return all markdown text on the page."""
    return "\n".join(element.value for element in at.markdown)


def first_text(at):
    """Return the text of the current item."""
    return at.text[0].value


def submit(at):
    """Press the save button."""
    return at.button(key="save").click().run()


def test_app_shows_first_text_and_progress(run_app, order):
    """The app starts at the first item and shows progress."""
    at = run_app()
    assert not at.exception
    assert first_text(at) == order.loc[0, "text"]
    assert "0 of 3 labelled" in markdown(at)
    assert at.text[1].value == order.loc[0, "channel"]
    assert at.radio(key="0:sentiment").value is None


def test_submit_saves_label_and_moves_on(run_app, project, order):
    """A complete label is saved to disk and the next item is shown."""
    at = run_app()
    at.radio(key="0:sentiment").set_value("negative")
    at.number_input(key="0:priority").set_value(2)
    at = submit(at)
    assert not at.exception
    assert not at.error
    saved = saved_labels(project)
    assert saved["id"].tolist() == [order.loc[0, "id"]]
    assert saved.loc[0, "sentiment"] == "negative"
    assert saved.loc[0, "priority"] == 2
    assert not saved.loc[0, "skipped"]
    assert first_text(at) == order.loc[1, "text"]


def test_skip_saves_skipped_row(run_app, project, order):
    """'Unsure / skip' saves a skipped row without field values."""
    at = run_app()
    at.checkbox(key="0:skipped").check()
    at.text_area(key="0:note").input("Not sure")
    at = submit(at)
    saved = saved_labels(project)
    assert saved.loc[0, "skipped"]
    assert saved.loc[0, "note"] == "Not sure"
    assert pd.isna(saved.loc[0, "sentiment"])
    assert first_text(at) == order.loc[1, "text"]


def test_missing_field_shows_error_and_saves_nothing(run_app, project, order):
    """A label with an empty field is not saved."""
    at = run_app()
    at.radio(key="0:sentiment").set_value("positive")
    at = submit(at)
    assert "priority" in at.error[0].value
    assert saved_labels(project).empty
    assert first_text(at) == order.loc[0, "text"]


def test_unknown_labeller_shows_error(run_app):
    """A labeller who is not in the project sees an error."""
    at = run_app(labeller="zed")
    assert "'zed' is not a labeller" in at.error[0].value
    assert not at.text


def test_identity_failure_shows_error(project, monkeypatch):
    """The app stops with an error if the labeller cannot be found."""

    def fail():
        raise ValueError("Not an AP role")

    monkeypatch.setattr(sys, "argv", ["app.py", project])
    monkeypatch.setattr(identity, "get_current_labeller", fail)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert "Not an AP role" in at.error[0].value
    assert not at.text


def test_labeller_option_replaces_aws_identity(project, monkeypatch, order):
    """With '--labeller', the AWS identity is not looked up."""

    def fail():
        raise AssertionError("The AWS identity must not be used.")

    monkeypatch.setattr(sys, "argv", ["app.py", project, "--labeller", "ann"])
    monkeypatch.setattr(identity, "get_current_labeller", fail)
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert not at.exception
    assert not at.error
    assert first_text(at) == order.loc[0, "text"]


def test_labeller_option_with_s3_project_shows_error(monkeypatch):
    """'--labeller' cannot be used with an S3 project."""
    monkeypatch.setattr(
        sys, "argv", ["app.py", "s3://bucket/project", "--labeller", "ann"]
    )
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    assert "local project folder" in at.error[0].value
    assert not at.text


def test_previous_shows_saved_values(run_app, order):
    """Going back to a labelled item shows the saved values."""
    at = run_app()
    at.radio(key="0:sentiment").set_value("negative")
    at.number_input(key="0:priority").set_value(5)
    at = submit(at)
    at = at.button(key="previous").click().run()
    assert first_text(at) == order.loc[0, "text"]
    assert at.radio(key="0:sentiment").value == "negative"
    assert at.number_input(key="0:priority").value == 5


def test_resume_starts_at_first_unlabelled_item(run_app, project, order):
    """The app opens at the first item without a label."""
    config = storage.load_config(project)
    table = labels.upsert_label(
        labels.empty_labels(config.fields),
        config.fields,
        order.loc[0, "id"],
        "ann",
        None,
        True,
        "",
        TIME,
    )
    storage.save_labeller_labels(project, config, "ann", table)
    at = run_app()
    assert first_text(at) == order.loc[1, "text"]
    assert "1 of 3 labelled" in markdown(at)


def jump_box(at):
    """Return the "Go to item number" input."""
    return next(
        box for box in at.number_input if box.label == "Go to item number"
    )


def test_jump_to_item(run_app, order):
    """The labeller can go to an item by number."""
    at = run_app()
    jump_box(at).set_value(3)
    at = at.button(key="go").click().run()
    assert first_text(at) == order.loc[2, "text"]


def test_jump_box_follows_current_item(run_app, order):
    """The item number box shows the current item after moving."""
    at = run_app()
    at = at.button(key="next").click().run()
    assert jump_box(at).value == 2
    at.checkbox(key="1:skipped").check()
    at = submit(at)
    assert first_text(at) == order.loc[2, "text"]
    assert jump_box(at).value == 3


def test_two_sessions_do_not_lose_labels(run_app, project, order):
    """Labels saved in one browser session are kept by another session."""
    first = run_app()
    second = run_app()
    first.checkbox(key="0:skipped").check()
    submit(first)
    second = second.button(key="next").click().run()
    second.checkbox(key="1:skipped").check()
    submit(second)

    saved = saved_labels(project)
    assert sorted(saved["id"]) == sorted(order.loc[:1, "id"])


def test_all_done_message(run_app):
    """A message is shown when every item is labelled."""
    at = run_app()
    for position in range(3):
        at.checkbox(key=f"{position}:skipped").check()
        at = submit(at)
    assert any("All items are labelled" in s.value for s in at.success)


def test_all_field_kinds_are_saved(tmp_path, monkeypatch):
    """Each field kind has a working widget."""
    path = str(tmp_path / "kinds")
    storage.create_labelling_project(
        data=pd.DataFrame({"text": ["Only text"]}),
        schema={
            "colour": Literal["a", "b", "c", "d", "e", "f", "g"],
            "urgent": bool,
            "summary": str,
            "score": float,
        },
        descriptions={},
        labellers=["ann"],
        project_path=path,
    )
    monkeypatch.setattr(sys, "argv", ["app.py", path])
    monkeypatch.setattr(identity, "get_current_labeller", lambda: "ann")
    at = AppTest.from_file(APP_FILE, default_timeout=30).run()
    at.selectbox(key="0:colour").set_value("g")
    at.radio(key="0:urgent").set_value(False)
    at.text_area(key="0:summary").input("Short")
    at.number_input(key="0:score").set_value(0.5)
    at = submit(at)
    assert not at.error
    config = storage.load_config(path)
    saved = storage.load_labeller_labels(path, config, "ann")
    assert saved.loc[0, ["colour", "urgent", "summary", "score"]].tolist() == [
        "g",
        False,
        "Short",
        0.5,
    ]
