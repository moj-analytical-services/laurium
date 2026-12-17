"""Command-line launcher for the labeller app (``laurium-label``).

Usage::

    laurium-label PROJECT_LOCATION [--labeller ID] [--port 8081]
                  [--host 127.0.0.1]

Exit codes: 0 on clean shutdown, 1 if the project cannot be opened or
marimo is missing, 2 for usage errors.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from laurium.labelling import LabellingError
from laurium.labelling.identity import resolve_labeller_id
from laurium.labelling.session import LabellingSession

AP_TUNNEL_URL = (
    "https://{username}-jupyter-lab-tunnel"
    ".tools.analytical-platform.service.justice.gov.uk"
)
APP_PATH = Path(__file__).with_name("app.py")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="laurium-label",
        description="Open the Laurium labelling app for your assigned "
        "records.",
    )
    parser.add_argument(
        "location",
        metavar="PROJECT_LOCATION",
        help="Project location given to you by your coordinator "
        "(s3://... or a local folder).",
    )
    parser.add_argument(
        "--labeller",
        help="Your labeller id. Defaults to your Analytical Platform "
        "username.",
    )
    parser.add_argument(
        "--port", type=int, default=8081, help="Port (default 8081)."
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="Address (default 127.0.0.1)."
    )
    return parser


def _error(message: str) -> int:
    print(f"laurium-label: {message}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    """Run the ``laurium-label`` command.

    Parameters
    ----------
    argv : list[str], optional
        Command-line arguments; defaults to ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code.
    """
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    try:
        import marimo  # noqa: F401
    except ImportError:
        return _error(
            "the labelling app needs extra packages. Install them with: "
            "pip install 'laurium[labelling]'"
        )

    try:
        labeller = resolve_labeller_id(args.labeller)
        session = LabellingSession.open(args.location, labeller)
    except LabellingError as exc:
        return _error(str(exc))

    url = f"http://{args.host}:{args.port}"
    print(
        f"Labelling {session.total} records as '{labeller}' "
        f"({session.completed} done)."
    )
    print(f"Open {url} in your browser.")
    if args.port == 8081:
        print(
            "On the Analytical Platform, open "
            f"{AP_TUNNEL_URL.format(username=labeller)}"
        )
    print("Press Ctrl+C to stop.")

    command = [
        sys.executable,
        "-m",
        "marimo",
        "run",
        str(APP_PATH),
        "--headless",
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--",
        "--location",
        args.location,
        "--labeller",
        labeller,
    ]
    try:
        return subprocess.run(command, check=False).returncode
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
