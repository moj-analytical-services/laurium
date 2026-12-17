"""Command line entry point for the labelling app (``laurium-label``)."""

import argparse
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ENV = "LAURIUM_LABEL_PROJECT"
LABELLER_ENV = "LAURIUM_LABEL_LABELLER"


def build_command(
    project: str, labeller: str, port: int | None, extra: list[str]
) -> tuple[list[str], dict[str, str]]:
    """Build the ``streamlit run`` command and environment for the app.

    The app only listens on this machine (``localhost``) unless
    ``--server.address`` is given in ``extra``.

    Parameters
    ----------
    project : str
        Project root (local directory or ``s3://`` URI).
    labeller : str
        Labeller name.
    port : int, optional
        Port to serve the app on.
    extra : list[str]
        Additional arguments passed to ``streamlit run``.

    Returns
    -------
    tuple[list[str], dict[str, str]]
        The command and the environment to run it with.
    """
    app_path = Path(__file__).with_name("app.py")
    command = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    if not any(arg.startswith("--server.address") for arg in extra):
        command += ["--server.address", "localhost"]
    if port is not None:
        command += ["--server.port", str(port)]
    command += extra

    env = dict(os.environ)
    env[PROJECT_ENV] = project
    env[LABELLER_ENV] = labeller
    # Don't send usage statistics, unless explicitly configured
    env.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    return command, env


def main(argv: list[str] | None = None) -> int:
    """Launch the labelling app.

    Parameters
    ----------
    argv : list[str], optional
        Command line arguments; by default ``sys.argv[1:]``.

    Returns
    -------
    int
        Exit code.
    """
    parser = argparse.ArgumentParser(
        prog="laurium-label",
        description=(
            "Open the Laurium labelling app for a project. Unrecognised "
            "options are passed on to `streamlit run`."
        ),
    )
    parser.add_argument(
        "--project",
        required=True,
        help="Project root: a local directory or s3://bucket/prefix",
    )
    parser.add_argument("--labeller", required=True, help="Your labeller name")
    parser.add_argument("--port", type=int, help="Port to serve the app on")
    args, extra = parser.parse_known_args(argv)

    if importlib.util.find_spec("streamlit") is None:
        print(
            "The labelling app needs Streamlit. Install it with "
            "`pip install 'laurium[labelling]'`.",
            file=sys.stderr,
        )
        return 1

    command, env = build_command(args.project, args.labeller, args.port, extra)
    return subprocess.call(command, env=env)


if __name__ == "__main__":
    sys.exit(main())
