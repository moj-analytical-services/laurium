"""Tests for the Streamlit labelling app."""

from pathlib import Path
from typing import Literal

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from laurium.labelling import LabellingProject
from laurium.labelling.cli import LABELLER_ENV, PROJECT_ENV

APP_PATH = (
    Path(__file__).parents[1] / "src" / "laurium" / "labelling" / "app.py"
)

TAGS = ["bug", "praise"]
SCHEMA = {
    "sentiment": Literal["positive", "negative"],
    "urgent": bool,
    "tags": list[Literal["bug", "praise"]],
    "note": str | None,
    "score": int | None,
}


@pytest.fixture
def project(tmp_path):
    """Create a project with three items for a single labeller."""
    data = pd.DataFrame({"text": ["<b>bold</b> *text*"] * 3})
    return LabellingProject.create(
        tmp_path / "project",
        data,
        "text",
        SCHEMA,
        ["alice"],
        descriptions={"sentiment": "Overall tone"},
        seed=0,
    )


@pytest.fixture
def app(project, monkeypatch):
    """Return a function that runs the app for the project."""
    monkeypatch.setenv(PROJECT_ENV, project.root)
    monkeypatch.setenv(LABELLER_ENV, "alice")

    def run():
        return AppTest.from_file(str(APP_PATH), default_timeout=30).run()

    return run


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def _widget(at, kind, name):
    """Find the input of the given kind for a field (or "comment")."""
    return next(
        w for w in getattr(at, kind) if w.key and w.key.endswith(f":{name}")
    )


def _fill(at, sentiment="positive", urgent=True, tags=("bug",)):
    _widget(at, "radio", "sentiment").set_value(sentiment)
    _widget(at, "radio", "urgent").set_value(urgent)
    # Multi-select values are option positions
    _widget(at, "multiselect", "tags").set_value([TAGS.index(t) for t in tags])


def _item_id(at):
    line = next(t.value for t in at.text if t.value.startswith("ID: "))
    return line.removeprefix("ID: ").split(" ·")[0]


def test_renders_a_widget_for_each_field(app):
    """Each field type gets an appropriate input."""
    at = app()
    assert not at.exception
    sentiment = _widget(at, "radio", "sentiment")
    assert sentiment.options == ["positive", "negative"]
    assert sentiment.help == "Overall tone"
    assert _widget(at, "radio", "urgent").options == ["Yes", "No"]
    assert _widget(at, "multiselect", "tags").options == ["bug", "praise"]
    assert _widget(at, "text_area", "note").value == ""
    assert _widget(at, "number_input", "score").value is None
    assert at.subheader[0].value == "Item 1 of 3"


def test_text_is_escaped(app):
    """Item text is shown literally, not rendered as markdown or HTML."""
    at = app()
    body = at.html[0].proto.body
    assert "&lt;b&gt;bold&lt;/b&gt; *text*" in body
    assert "<b>" not in body


def test_save_moves_to_next_item(app, project):
    """Saving stores the label and advances to the next item."""
    at = app()
    item_id = _item_id(at)
    _fill(at, sentiment="negative", tags=("praise", "bug"))
    _button(at, "Save and next").click().run()

    assert not at.error
    assert at.subheader[0].value == "Item 2 of 3"
    labels = project.labels_for("alice").set_index("item_id")
    assert labels.loc[item_id, "sentiment"] == "negative"
    assert bool(labels.loc[item_id, "urgent"]) is True
    assert labels.loc[item_id, "tags"] == ["bug", "praise"]
    assert labels.loc[item_id, "score"] is None


def test_missing_required_value_shows_error(app, project):
    """Required fields must be filled before saving."""
    at = app()
    _button(at, "Save and next").click().run()

    assert "A value is required for 'sentiment'" in at.error[0].value
    assert at.subheader[0].value == "Item 1 of 3"
    assert project.labels_for("alice").empty


def test_skip_saves_skipped_label(app, project):
    """Skipping an item records it as skipped with the comment."""
    at = app()
    item_id = _item_id(at)
    _widget(at, "text_input", "comment").set_value("not English")
    _button(at, "Skip").click().run()

    labels = project.labels_for("alice").set_index("item_id")
    assert labels.loc[item_id, "skipped"]
    assert labels.loc[item_id, "comment"] == "not English"
    assert labels.loc[item_id, "sentiment"] is None


def test_resumes_and_prefills_existing_labels(app, project):
    """The app starts at the first unlabelled item; saved values reload."""
    first_id = project.items_for("alice").iloc[0]["item_id"]
    project.save_label(
        "alice",
        first_id,
        {"sentiment": "negative", "urgent": False, "tags": ["praise"]},
    )

    at = app()
    assert at.subheader[0].value == "Item 2 of 3"

    _button(at, "← Previous").click().run()
    assert _item_id(at) == first_id
    assert _widget(at, "radio", "sentiment").value == "negative"
    assert _widget(at, "radio", "urgent").value is False
    assert _widget(at, "multiselect", "tags").value == [TAGS.index("praise")]


def test_switching_labeller_does_not_show_their_answers(tmp_path, monkeypatch):
    """Another labeller's unsaved or saved answers never prefill the form."""
    data = pd.DataFrame({"text": ["shared"]})
    project = LabellingProject.create(
        tmp_path / "p",
        data,
        "text",
        SCHEMA,
        ["alice", "bob"],
        overlap_fraction=1.0,
        seed=0,
    )
    project.save_label(
        "alice", "0", {"sentiment": "negative", "urgent": True, "tags": []}
    )
    monkeypatch.setenv(PROJECT_ENV, project.root)
    monkeypatch.setenv(LABELLER_ENV, "alice")
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert _widget(at, "radio", "sentiment").value == "negative"

    monkeypatch.setenv(LABELLER_ENV, "bob")
    at.run()
    assert _widget(at, "radio", "sentiment").value is None
    assert _widget(at, "radio", "urgent").value is None


def test_labeller_with_no_items(tmp_path, monkeypatch):
    """A labeller with nothing assigned sees a message, not an error."""
    project = LabellingProject.create(
        tmp_path / "p",
        pd.DataFrame({"text": ["only"]}),
        "text",
        SCHEMA,
        ["alice", "bob"],
        seed=0,
    )
    empty = next(n for n in project.labellers if project.items_for(n).empty)
    monkeypatch.setenv(PROJECT_ENV, project.root)
    monkeypatch.setenv(LABELLER_ENV, empty)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not at.exception
    assert "no items to label" in at.info[0].value


def test_unknown_labeller_is_rejected(app, monkeypatch):
    """Labellers not on the project can't label."""
    monkeypatch.setenv(LABELLER_ENV, "mallory")
    at = app()
    assert "'mallory' is not a labeller" in at.error[0].value


def test_missing_project_shows_error(monkeypatch):
    """Running without a project explains how to start the app."""
    monkeypatch.delenv(PROJECT_ENV, raising=False)
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert "No project given" in at.error[0].value


def test_multi_choice_keeps_equal_options_distinct(tmp_path, monkeypatch):
    """A saved 1 reopens as 1, not as the equal option True."""
    project = LabellingProject.create(
        tmp_path / "p",
        pd.DataFrame({"text": ["x"]}),
        "text",
        {"flags": list[Literal[True, 1]]},
        ["alice"],
    )
    project.save_label("alice", "0", {"flags": [1]})
    monkeypatch.setenv(PROJECT_ENV, project.root)
    monkeypatch.setenv(LABELLER_ENV, "alice")
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert _widget(at, "multiselect", "flags").value == [1]

    _button(at, "Save and next").click().run()
    saved = project.labels_for("alice").loc[0, "flags"]
    assert saved == [1] and type(saved[0]) is int


def test_display_columns_are_not_rendered(tmp_path, monkeypatch):
    """Display values are shown literally, so Markdown images can't load."""
    image = "![x](https://example.com/track.png)"
    project = LabellingProject.create(
        tmp_path / "p",
        pd.DataFrame({"text": ["x"], "source": [image]}),
        "text",
        SCHEMA,
        ["alice"],
        display_columns=["source"],
    )
    monkeypatch.setenv(PROJECT_ENV, project.root)
    monkeypatch.setenv(LABELLER_ENV, "alice")
    at = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert f"source: {image}" in [t.value for t in at.text]
    assert not any(image in m.value for m in at.markdown)
