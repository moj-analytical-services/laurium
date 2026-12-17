"""Test the ``laurium-label`` command line entry point."""

import sys
from pathlib import Path

import pytest

from laurium.labelling import cli


def test_build_command_sets_env_port_and_extra_args(monkeypatch):
    """The command runs the app locally with the port, extras and env."""
    monkeypatch.delenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", raising=False)
    command, env = cli.build_command(
        "s3://bucket/proj", "alice", 8600, ["--server.headless", "true"]
    )
    assert command[:4] == [sys.executable, "-m", "streamlit", "run"]
    assert Path(command[4]).name == "app.py"
    assert Path(command[4]).exists()
    assert command[5:] == [
        "--server.address",
        "localhost",
        "--server.port",
        "8600",
        "--server.headless",
        "true",
    ]
    assert env[cli.PROJECT_ENV] == "s3://bucket/proj"
    assert env[cli.LABELLER_ENV] == "alice"
    assert env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "false"


@pytest.mark.parametrize(
    "extra",
    [["--server.address", "0.0.0.0"], ["--server.address=0.0.0.0"]],
)
def test_build_command_respects_given_address(extra):
    """A user-supplied address replaces the localhost default."""
    command, _ = cli.build_command("proj", "alice", None, extra)
    assert "localhost" not in command
    assert command[5:] == extra


def test_build_command_without_port_keeps_env(monkeypatch):
    """Port is optional; the labeller and existing env settings are used."""
    monkeypatch.setenv(cli.LABELLER_ENV, "stale")
    monkeypatch.setenv("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "true")
    monkeypatch.setenv("SOME_OTHER_VAR", "kept")
    command, env = cli.build_command("proj", "bob", None, [])
    assert "--server.port" not in command
    assert env[cli.LABELLER_ENV] == "bob"
    assert env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] == "true"
    assert env["SOME_OTHER_VAR"] == "kept"


def test_main_without_streamlit(monkeypatch, mocker, capsys):
    """Return 1 with install advice when Streamlit is missing."""
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)
    call = mocker.patch.object(cli.subprocess, "call")
    assert cli.main(["--project", "proj", "--labeller", "alice"]) == 1
    assert "laurium[labelling]" in capsys.readouterr().err
    call.assert_not_called()


def test_main_runs_streamlit(monkeypatch, mocker):
    """Run the built command and return its exit code."""
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    call = mocker.patch.object(cli.subprocess, "call", return_value=3)
    code = cli.main(
        [
            "--project",
            "my/proj",
            "--labeller",
            "bob",
            "--port",
            "9000",
            "--theme.base",
            "dark",
        ]
    )
    assert code == 3
    (command,), kwargs = call.call_args
    assert command[5:] == [
        "--server.address",
        "localhost",
        "--server.port",
        "9000",
        "--theme.base",
        "dark",
    ]
    assert kwargs["env"][cli.PROJECT_ENV] == "my/proj"
    assert kwargs["env"][cli.LABELLER_ENV] == "bob"


@pytest.mark.parametrize(
    "argv", [[], ["--project", "proj"], ["--labeller", "alice"]]
)
def test_main_requires_project_and_labeller(argv):
    """--project and --labeller are both required."""
    with pytest.raises(SystemExit):
        cli.main(argv)
