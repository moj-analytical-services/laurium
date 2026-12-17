"""Tests for the labelling app and its launcher."""

import sys
from typing import Literal

import pandas as pd
import pytest

from laurium.labelling import __main__ as launcher
from laurium.labelling.project import create_project

pytest.importorskip("marimo")

SCRIPT = "<script>alert(1)</script>"


@pytest.fixture()
def project_dir(tmp_path):
    """Create a one-labeller project covering every field kind."""
    df = pd.DataFrame({"id": [1], "text": [f"{SCRIPT}\n**bold**"]})
    create_project(
        df,
        id_column="id",
        text_column="text",
        schema={
            "sentiment": Literal["positive", "negative", "neutral"],
            "department": Literal["a", "b", "c", "d", "e", "f", "g", "h"],
            "flag": bool,
            "count": int,
            "notes": str,
        },
        labellers=["alice"],
        storage_uri=tmp_path,
    )
    return tmp_path


def _run_app(config):
    from laurium.labelling.app import app

    outputs, defs = app.run(defs={"config": config})
    html = "".join(o.text for o in outputs if o is not None)
    return html, defs


def test_app_renders_controls_and_plain_text(project_dir):
    """Controls match field kinds and item text is escaped."""
    html, defs = _run_app({"project": str(project_dir), "labeller": "alice"})
    kinds = {k: type(v).__name__ for k, v in defs["controls"].items()}
    assert kinds == {
        "sentiment": "radio",
        "department": "dropdown",
        "flag": "radio",
        "count": "number",
        "notes": "text_area",
    }
    assert all(c.value in (None, "") for c in defs["controls"].values()), (
        "no answer should be pre-selected"
    )
    assert SCRIPT not in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "**bold**" in html


def test_app_denies_unknown_labeller(project_dir):
    """An unknown labeller sees an error and no item content."""
    html, defs = _run_app({"project": str(project_dir), "labeller": "mallory"})
    assert "not part of" in html
    assert "alert(1)" not in html
    assert "controls" not in defs


def test_launcher_help(capsys):
    """The launcher documents both identity modes."""
    with pytest.raises(SystemExit) as info:
        launcher.main(["--help"])
    assert info.value.code == 0
    out = capsys.readouterr().out
    assert "--labeller" in out and "--identity-header" in out


def test_launcher_builds_marimo_command(mocker):
    """Arguments are passed to ``marimo run`` and the app."""
    call = mocker.patch.object(launcher.subprocess, "call", return_value=0)
    assert launcher.main(["s3://b/p", "--labeller", "alice", "-p", "9"]) == 0
    command = call.call_args.args[0]
    assert command[:4] == [sys.executable, "-m", "marimo", "run"]
    assert command[4].endswith("app.py")
    assert command[command.index("--port") + 1] == "9"
    after = command[command.index("--") + 1 :]
    assert after == ["--project", "s3://b/p", "--labeller", "alice"]


def test_launcher_rejects_both_identity_modes():
    """A labeller ID and hosted mode cannot be combined."""
    with pytest.raises(SystemExit):
        launcher.main(["p", "--labeller", "a", "--identity-header", "X"])


def test_launcher_without_marimo(mocker):
    """A missing marimo install gives an actionable error."""
    mocker.patch.object(
        launcher.importlib.util, "find_spec", return_value=None
    )
    call = mocker.patch.object(launcher.subprocess, "call")
    with pytest.raises(ImportError, match=r"laurium\[labelling\]"):
        launcher.main(["some/project", "--labeller", "alice"])
    call.assert_not_called()
