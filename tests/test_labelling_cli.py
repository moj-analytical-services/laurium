"""Tests for the laurium-label command."""

import sys
from pathlib import Path

import pytest

from laurium.labelling import cli, demo, storage


@pytest.fixture()
def fake_streamlit(monkeypatch):
    """Replace the Streamlit launcher and record its arguments."""
    pytest.importorskip("streamlit")
    from streamlit.web import cli as streamlit_cli

    calls = []

    def fake_main():
        calls.append(list(sys.argv))
        raise SystemExit(0)

    monkeypatch.setattr(streamlit_cli, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["laurium-label"])
    return calls


def test_main_runs_app_with_project_path(fake_streamlit):
    """The app file is run with the project path as a script argument."""
    assert cli.main(["s3://bucket/project"]) == 0
    app_file = str(Path(cli.__file__).with_name("app.py"))
    assert fake_streamlit == [
        [
            "streamlit",
            "run",
            app_file,
            *cli.DEFAULT_STREAMLIT_OPTIONS,
            "--",
            "s3://bucket/project",
        ]
    ]


def test_default_options_keep_app_on_this_computer():
    """By default the app only listens on localhost and runs headless."""
    assert cli.DEFAULT_STREAMLIT_OPTIONS == [
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
    ]


def test_user_options_replace_the_defaults(fake_streamlit):
    """A default is not added when the user gives the same option."""
    cli.main(["proj", "--server.address=0.0.0.0", "--server.headless", "0"])
    assert fake_streamlit[0][3:] == [
        "--server.address=0.0.0.0",
        "--server.headless",
        "0",
        "--",
        "proj",
    ]


def test_main_passes_streamlit_options(fake_streamlit):
    """Extra options are given to Streamlit, before the script arguments."""
    cli.main(["proj", "--server.port", "8502", "--server.headless=true"])
    assert fake_streamlit[0][3:] == [
        "--server.address",
        "127.0.0.1",
        "--server.port",
        "8502",
        "--server.headless=true",
        "--",
        "proj",
    ]


def test_main_returns_streamlit_exit_code(monkeypatch):
    """The exit code from Streamlit is returned."""
    pytest.importorskip("streamlit")
    from streamlit.web import cli as streamlit_cli

    def fake_main():
        raise SystemExit(2)

    monkeypatch.setattr(streamlit_cli, "main", fake_main)
    monkeypatch.setattr(sys, "argv", ["laurium-label"])
    assert cli.main(["proj"]) == 2


def test_main_without_streamlit_shows_install_message(monkeypatch, capsys):
    """A clear message is shown if Streamlit is not installed."""
    for name in ("streamlit", "streamlit.web", "streamlit.web.cli"):
        monkeypatch.setitem(sys.modules, name, None)
    assert cli.main(["proj"]) == 1
    assert 'pip install "laurium[labelling]"' in capsys.readouterr().err


def test_main_without_project_path_fails():
    """The project path is required."""
    with pytest.raises(SystemExit) as error:
        cli.main([])
    assert error.value.code == 2


def test_main_passes_labeller_to_app(fake_streamlit):
    """'--labeller' is given to the app after the project path."""
    assert cli.main(["--labeller", "ann", "./proj", "--server.port", "1"]) == 0
    assert fake_streamlit[0][3:] == [
        *cli.DEFAULT_STREAMLIT_OPTIONS,
        "--server.port",
        "1",
        "--",
        "./proj",
        "--labeller",
        "ann",
    ]


def test_main_refuses_labeller_for_s3_project(fake_streamlit, capsys):
    """'--labeller' cannot be used with an S3 project."""
    assert cli.main(["--labeller", "ann", "s3://bucket/project"]) == 2
    assert "local project folder" in capsys.readouterr().err
    assert fake_streamlit == []


def test_main_demo_creates_project_and_runs_as_demo_user(
    fake_streamlit, tmp_path, capsys
):
    """'--demo' creates the demo project and opens it as demo_user."""
    project = tmp_path / "demo"
    assert cli.main(["--demo", str(project)]) == 0
    assert storage.load_config(project).labellers == demo.DEMO_LABELLERS
    assert fake_streamlit[0][-3:] == [str(project), "--labeller", "demo_user"]
    assert "Created a demo project" in capsys.readouterr().out


def test_main_demo_reuses_existing_project(fake_streamlit, tmp_path, capsys):
    """A second '--demo' run keeps the existing project and its labels."""
    project = tmp_path / "demo"
    cli.main(["--demo", str(project)])
    created_at = storage.load_config(project).created_at
    assert cli.main(["--demo", str(project)]) == 0
    assert storage.load_config(project).created_at == created_at
    assert "Using the demo project" in capsys.readouterr().out


def test_main_demo_uses_default_folder(fake_streamlit, tmp_path, monkeypatch):
    """Without a path, the demo project is made in the current folder."""
    monkeypatch.chdir(tmp_path)
    assert cli.main(["--demo"]) == 0
    assert (tmp_path / cli.DEFAULT_DEMO_PATH / "config.json").exists()
    assert fake_streamlit[0][-3] == cli.DEFAULT_DEMO_PATH


def test_main_demo_with_other_labeller(fake_streamlit, tmp_path):
    """'--labeller' chooses which demo labeller to open."""
    project = tmp_path / "demo"
    cli.main(["--demo", "--labeller", "labeller_a", str(project)])
    assert fake_streamlit[0][-2:] == ["--labeller", "labeller_a"]


def test_main_demo_refuses_s3_path(fake_streamlit, capsys):
    """The demo project must be a local folder."""
    assert cli.main(["--demo", "s3://bucket/demo"]) == 2
    assert "local project folder" in capsys.readouterr().err
    assert fake_streamlit == []


def test_main_demo_without_streamlit_creates_nothing(
    monkeypatch, tmp_path, capsys
):
    """If Streamlit is missing, no demo project is created."""
    for name in ("streamlit", "streamlit.web", "streamlit.web.cli"):
        monkeypatch.setitem(sys.modules, name, None)
    assert cli.main(["--demo", str(tmp_path / "demo")]) == 1
    assert not (tmp_path / "demo").exists()


def test_main_refuses_empty_labeller(fake_streamlit, capsys):
    """An empty labeller name is an error, not a silent fallback."""
    assert cli.main(["--labeller", "", "./proj"]) == 2
    assert "labeller name" in capsys.readouterr().err
    assert fake_streamlit == []


def test_main_demo_passes_streamlit_options_without_path(
    fake_streamlit, tmp_path, monkeypatch
):
    """Streamlit options can follow '--demo' when no path is given."""
    monkeypatch.chdir(tmp_path)
    assert (
        cli.main(["--demo", "--server.port", "8502", "--server.headless=true"])
        == 0
    )
    assert fake_streamlit[0][3:] == [
        "--server.address",
        "127.0.0.1",
        "--server.port",
        "8502",
        "--server.headless=true",
        "--",
        cli.DEFAULT_DEMO_PATH,
        "--labeller",
        "demo_user",
    ]
