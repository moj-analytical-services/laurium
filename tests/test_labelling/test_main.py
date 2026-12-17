"""Tests for src/laurium/labelling/__main__.py."""

from __future__ import annotations

import sys
from unittest.mock import patch

from laurium.labelling.__main__ import APP_PATH, build_command, main


def test_build_command_serves_app_with_location():
    """The command runs marimo on the app and passes the location."""
    command = build_command("s3://bucket/job", 8081, "127.0.0.1")

    assert command == [
        sys.executable,
        "-m",
        "marimo",
        "run",
        str(APP_PATH),
        "--headless",
        "--host",
        "127.0.0.1",
        "--port",
        "8081",
        "--",
        "--location",
        "s3://bucket/job",
    ]
    assert APP_PATH.is_file()


def test_main_defaults_to_platform_port_and_returns_exit_code():
    """The launcher uses port 8081 and returns marimo's exit code."""
    with patch(
        "laurium.labelling.__main__.subprocess.call", return_value=3
    ) as call:
        assert main(["s3://bucket/job"]) == 3

    assert call.call_args.args[0] == build_command(
        "s3://bucket/job", 8081, "127.0.0.1"
    )


def test_main_passes_port_and_host():
    """The launcher passes the chosen port and host to marimo."""
    with patch(
        "laurium.labelling.__main__.subprocess.call", return_value=0
    ) as call:
        main(["/tmp/job", "--port", "9000", "--host", "0.0.0.0"])

    assert call.call_args.args[0] == build_command("/tmp/job", 9000, "0.0.0.0")
