"""The ``laurium-label`` command, which starts the labelling app.

Example::

    laurium-label s3://my-bucket/my-project
    laurium-label ./my-project --server.port 8502
    laurium-label --labeller ann ./my-project
    laurium-label --demo

Options after the project path are given to Streamlit. Streamlit options
(for example ``--server.port``) can also follow ``--demo`` when no project
path is given. Put ``--labeller`` and ``--demo`` before the project path.

``--labeller`` sets the labeller name by hand. It is only allowed for a
local project folder. For a project in S3, the labeller is found from the
AWS identity.

``--demo`` opens a demo project with made-up texts as ``demo_user``. The
project is created the first time. See ``laurium.labelling.demo``.

By default the app only accepts connections from this computer
(``--server.address 127.0.0.1``) and runs without opening a browser
(``--server.headless true``). The app labels as the person who started it,
so other people must not be able to open it. Give these options to change
the defaults.
"""

import argparse
import sys
from pathlib import Path

from laurium.labelling import demo, identity, storage

APP_FILE = str(Path(__file__).with_name("app.py"))
DEFAULT_DEMO_PATH = "laurium-labelling-demo"
DEFAULT_STREAMLIT_OPTIONS = [
    "--server.address",
    "127.0.0.1",
    "--server.headless",
    "true",
]

INSTALL_MESSAGE = (
    "The labelling app needs Streamlit, which is not installed. "
    'Install it with: pip install "laurium[labelling]"'
)


def split_streamlit_options(argv: list[str]) -> tuple[list[str], list[str]]:
    """Split the arguments into Laurium arguments and Streamlit options.

    Streamlit config options always have a dot in their name, for example
    ``--server.port``. Laurium options do not. The Streamlit options start
    at the first argument like this.

    Parameters
    ----------
    argv : list[str]
        The command line arguments, without the program name.

    Returns
    -------
    tuple[list[str], list[str]]
        The Laurium arguments and the Streamlit options.
    """
    index = next(
        (
            position
            for position, argument in enumerate(argv)
            if argument.startswith("--") and "." in _option_name(argument)
        ),
        len(argv),
    )
    return argv[:index], argv[index:]


def _option_name(argument: str) -> str:
    return argument.partition("=")[0]


def with_default_options(streamlit_options: list[str]) -> list[str]:
    """Add the default Streamlit options that the user did not give.

    Parameters
    ----------
    streamlit_options : list[str]
        The Streamlit options from the user.

    Returns
    -------
    list[str]
        The defaults from ``DEFAULT_STREAMLIT_OPTIONS`` that the user did
        not give, followed by the user's options.
    """
    given = {
        _option_name(argument)
        for argument in streamlit_options
        if argument.startswith("--")
    }
    pairs = zip(
        DEFAULT_STREAMLIT_OPTIONS[::2],
        DEFAULT_STREAMLIT_OPTIONS[1::2],
        strict=True,
    )
    defaults = [
        part
        for name, value in pairs
        if name not in given
        for part in (name, value)
    ]
    return [*defaults, *streamlit_options]


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="laurium-label",
        description="Start the Laurium human labelling app.",
    )
    parser.add_argument(
        "--labeller",
        help=(
            "Label as this labeller. Only allowed for a local project folder."
        ),
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Open a demo project with made-up texts. It is created the "
            f"first time. The default folder is ./{DEFAULT_DEMO_PATH}."
        ),
    )
    parser.add_argument(
        "project_path",
        nargs="?",
        help="The labelling project folder or s3:// path.",
    )
    parser.add_argument(
        "streamlit_options",
        nargs=argparse.REMAINDER,
        help="Options for Streamlit, for example --server.port 8502.",
    )
    own, streamlit_options = split_streamlit_options(
        sys.argv[1:] if argv is None else argv
    )
    args = parser.parse_args(own)
    if args.project_path is None and not args.demo:
        parser.error("the project path is required (or use --demo)")
    args.streamlit_options = [*args.streamlit_options, *streamlit_options]
    return args


def streamlit_argv(
    project_path: str,
    streamlit_options: list[str],
    labeller: str | None = None,
) -> list[str]:
    """Build the Streamlit command line that runs the labelling app.

    Parameters
    ----------
    project_path : str
        The labelling project folder or ``s3://`` path.
    streamlit_options : list[str]
        Extra options for Streamlit, for example ``["--server.port",
        "8502"]``. Defaults from ``DEFAULT_STREAMLIT_OPTIONS`` are added
        for options that are not given.
    labeller : str, optional
        A labeller name given by hand. If None, the app finds the labeller
        from the AWS identity.

    Returns
    -------
    list[str]
        The arguments, starting with ``"streamlit"``. The project path and
        the labeller are given to the app after ``"--"``.
    """
    labeller_args = ["--labeller", labeller] if labeller is not None else []
    return [
        "streamlit",
        "run",
        APP_FILE,
        *with_default_options(streamlit_options),
        "--",
        project_path,
        *labeller_args,
    ]


def _prepare_demo(project_path: str) -> None:
    """Create the demo project, unless a project is already there."""
    if Path(storage.config_path(project_path)).exists():
        print(f"Using the demo project at {project_path}.")
        return
    demo.create_demo_project(project_path)
    print(f"Created a demo project at {project_path}.")


def _exit_code(error: SystemExit) -> int:
    if error.code is None:
        return 0
    return error.code if isinstance(error.code, int) else 1


def main(argv: list[str] | None = None) -> int:
    """Start the labelling app for a project.

    Parameters
    ----------
    argv : list[str], optional
        The command line arguments, without the program name. If not
        given, ``sys.argv[1:]`` is used.

    Returns
    -------
    int
        The exit code. It is 1 if Streamlit is not installed, and 2 if the
        arguments are not valid.
    """
    args = _parse_args(argv)
    project_path = args.project_path or DEFAULT_DEMO_PATH
    labeller = (
        args.labeller
        if args.labeller is not None
        else (demo.DEMO_USER if args.demo else None)
    )
    try:
        from streamlit.web import cli as streamlit_cli
    except ImportError:
        print(INSTALL_MESSAGE, file=sys.stderr)
        return 1
    try:
        if labeller is not None:
            identity.check_labeller_override(project_path, labeller)
        if args.demo:
            _prepare_demo(project_path)
    except ValueError as error:
        print(f"laurium-label: {error}", file=sys.stderr)
        return 2
    sys.argv = streamlit_argv(project_path, args.streamlit_options, labeller)
    try:
        streamlit_cli.main()
    except SystemExit as error:
        return _exit_code(error)
    return 0
