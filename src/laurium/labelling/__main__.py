"""Start the labelling app with ``python -m laurium.labelling LOCATION``."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)

APP_PATH = Path(__file__).with_name("app.py")
# Analytical Platform workspaces only expose apps on port 8081.
DEFAULT_PORT = 8081
DEFAULT_HOST = "127.0.0.1"


def build_command(location: str, port: int, host: str) -> list[str]:
    """Return the command that serves the app with marimo.

    Parameters
    ----------
    location : str
        The labelling location, an S3 prefix or local directory.
    port : int
        The port to serve on.
    host : str
        The address to listen on.

    Returns
    -------
    list[str]
        The command, run with the current Python.
    """
    return [
        sys.executable,
        "-m",
        "marimo",
        "run",
        str(APP_PATH),
        "--headless",
        "--host",
        host,
        "--port",
        str(port),
        "--",
        "--location",
        location,
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the arguments, serve the app and return marimo's exit code."""
    parser = argparse.ArgumentParser(
        prog="python -m laurium.labelling",
        description="Serve the Laurium labelling app.",
    )
    parser.add_argument(
        "location",
        help="the job's labelling location: s3://bucket/prefix or a folder",
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--host", default=DEFAULT_HOST)
    args = parser.parse_args(argv)
    logger.info(f"labelling app starting host={args.host} port={args.port}")
    return subprocess.call(build_command(args.location, args.port, args.host))


if __name__ == "__main__":
    raise SystemExit(main())
