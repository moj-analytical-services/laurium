"""Launch the labelling interface: ``python -m laurium.labelling``."""

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

INSTALL_HINT = (
    "The labelling interface needs marimo. Install it with "
    "`pip install 'laurium[labelling]'`."
)


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python -m laurium.labelling",
        description=(
            "Open the Laurium labelling interface for a project. In personal "
            "mode (the default) give your labeller ID with --labeller or the "
            "LAURIUM_LABELLER environment variable, and your own storage "
            "credentials are used. In hosted mode (--identity-header) each "
            "user's identity comes only from a header set by an "
            "authenticating proxy."
        ),
    )
    parser.add_argument(
        "project", help="Project location: a local path or s3://bucket/prefix"
    )
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument(
        "--labeller", help="Your labeller ID (personal mode)."
    )
    identity.add_argument(
        "--identity-header",
        help=(
            "Hosted mode: name of the trusted request header holding the "
            "user's identity, e.g. X-Auth-Request-Email. The proxy must "
            "authenticate users and overwrite this header."
        ),
    )
    parser.add_argument("--host", help="Host to serve on.")
    parser.add_argument("-p", "--port", type=int, help="Port to serve on.")
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Do not open a browser.",
    )
    return parser


def build_command(args: argparse.Namespace) -> list[str]:
    """Return the ``marimo run`` command for parsed arguments."""
    app_path = Path(__file__).with_name("app.py")
    command = [
        sys.executable,
        "-m",
        "marimo",
        "run",
        str(app_path),
        "--no-show-tracebacks",
    ]
    if args.host:
        command += ["--host", args.host]
    if args.port:
        command += ["--port", str(args.port)]
    if args.headless:
        command.append("--headless")
    command += ["--", "--project", str(args.project)]
    if args.labeller:
        command += ["--labeller", args.labeller]
    if args.identity_header:
        command += ["--identity-header", args.identity_header]
    return command


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and run the labelling app with marimo.

    Parameters
    ----------
    argv : list[str], optional
        Command-line arguments. Defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        The marimo process exit code.

    Raises
    ------
    ImportError
        If marimo is not installed.
    """
    args = build_parser().parse_args(argv)
    if importlib.util.find_spec("marimo") is None:
        raise ImportError(INSTALL_HINT)
    return subprocess.call(build_command(args))


if __name__ == "__main__":
    sys.exit(main())
