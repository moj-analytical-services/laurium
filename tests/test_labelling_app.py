"""Tests for the labeller app helpers and the laurium-label launcher."""

import sys
from typing import Literal

import pytest

from laurium.labelling import LabellingProject, cli
from laurium.labelling.schema import FieldSpec, schema_to_fields

pytest.importorskip("marimo")

from laurium.labelling import app  # noqa: E402


@pytest.mark.parametrize(
    "dtype, expected",
    [
        (Literal[1, 2, 3, 4, 5, 6], "radio"),
        (Literal[1, 2, 3, 4, 5, 6, 7], "dropdown"),
        (str, "text"),
        (int, "number"),
        (float, "number"),
        (bool, "radio"),
    ],
)
def test_widget_kind(dtype, expected):
    """Choice fields with up to six values use radio buttons."""
    (field,) = schema_to_fields({"f": dtype})
    assert app.widget_kind(field) == expected


@pytest.mark.parametrize(
    "dtype, prefill",
    [
        (Literal["a", "b"], "b"),
        (Literal[1, 2, 3, 4, 5, 6, 7], 7),
        (str, "note"),
        (int, 3),
        (float, 0.5),
        (bool, False),
    ],
)
def test_make_widget_prefills_and_reads_back(dtype, prefill):
    """Widgets start empty or pre-filled and return typed values."""
    (field,) = schema_to_fields({"f": dtype})
    empty = app.make_widget(field)
    assert app.read_widget(field, empty.value) is None
    filled = app.make_widget(field, prefill)
    value = app.read_widget(field, filled.value)
    assert value == prefill
    assert type(value) is type(prefill)


def test_read_widget_number_coercion():
    """Whole floats from number inputs become ints for integer fields."""
    integer = FieldSpec("n", "integer")
    assert app.read_widget(integer, 3.0) == 3
    assert app.read_widget(integer, 3.5) == 3.5
    assert app.read_widget(FieldSpec("t", "text"), "  ") is None


def test_option_labels_disambiguate():
    """Values that print the same get distinct labels."""
    labels = app.option_labels((1, "1", True))
    assert len(set(labels)) == 3


def test_render_text_escapes_html():
    """Record text is escaped and empty text is labelled."""
    assert "&lt;script&gt;" in app.render_text("<script>")
    assert "(no text)" in app.render_text("")


def test_cli_usage_error(capsys):
    """Missing arguments exit with code 2."""
    assert cli.main([]) == 2


def test_cli_missing_project(tmp_path, capsys):
    """A missing project gives a plain-English error and exit code 1."""
    code = cli.main([str(tmp_path / "nope"), "--labeller", "alice"])
    assert code == 1
    err = capsys.readouterr().err
    assert "coordinator" in err
    assert "Traceback" not in err


def test_cli_requires_marimo(mocker, tmp_path, capsys):
    """Without marimo the user is told which extra to install."""
    mocker.patch.dict(sys.modules, {"marimo": None})
    assert cli.main([str(tmp_path), "--labeller", "alice"]) == 1
    assert "laurium[labelling]" in capsys.readouterr().err


def test_cli_launches_marimo(
    mocker, sentiment_data, sentiment_schema, project_location, capsys
):
    """A valid project launches marimo run with the app and arguments."""
    LabellingProject.create(
        sentiment_data, sentiment_schema, project_location, ["alice"]
    )
    run = mocker.patch("subprocess.run")
    run.return_value.returncode = 0
    assert cli.main([project_location, "--labeller", "alice"]) == 0

    command = run.call_args.args[0]
    assert command[:4] == [sys.executable, "-m", "marimo", "run"]
    assert command[4].endswith("app.py")
    assert command[command.index("--port") + 1] == "8081"
    assert command[command.index("--host") + 1] == "127.0.0.1"
    assert "--headless" in command
    assert command[-4:] == [
        "--location",
        project_location,
        "--labeller",
        "alice",
    ]
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8081" in out
    assert "alice-jupyter-lab-tunnel" in out


def test_cli_keyboard_interrupt(
    mocker, sentiment_data, sentiment_schema, project_location
):
    """Stopping the server with Ctrl+C is a clean exit."""
    LabellingProject.create(
        sentiment_data, sentiment_schema, project_location, ["alice"]
    )
    mocker.patch("subprocess.run", side_effect=KeyboardInterrupt)
    assert cli.main([project_location, "--labeller", "alice"]) == 0


def test_cli_resolves_labeller_from_identity(mocker, tmp_path, capsys):
    """Without --labeller the AWS identity is used."""
    resolve = mocker.patch(
        "laurium.labelling.cli.resolve_labeller_id", return_value="zed"
    )
    assert cli.main([str(tmp_path)]) == 1
    resolve.assert_called_once_with(None)


def test_render_text_handles_every_demo_record():
    """Every demo text is escaped and keeps non-ASCII characters."""
    from laurium.labelling import load_demo

    texts = load_demo().data["text"]
    for text in texts:
        body = app.render_text(text)
        assert "<Error" not in body
        assert body.count("<") == 2  # only the wrapping <div> and </div>
    rendered = " ".join(app.render_text(t) for t in texts)
    assert "£" in rendered
    assert "é" in rendered
