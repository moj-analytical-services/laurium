"""Start the labelling app for one Labeller."""

import os
import subprocess
import sys
from pathlib import Path

from laurium.labelling.assignments import open_assignment

_APP = Path(__file__).with_name("_app.py")
LOCATION_VARIABLE = "LAURIUM_LABELLING_LOCATION"
LABELLER_VARIABLE = "LAURIUM_LABELLING_LABELLER"


def launch(
    location: str | Path,
    labeller: str,
    *,
    port: int | None = None,
    headless: bool = False,
) -> None:
    """Open the labelling app in a browser for a Labeller's Assignment.

    Every label and Skip is saved as soon as it is submitted, so the app can
    be closed at any time; launching it again resumes at the first Record
    without a label or Skip. This call blocks until the app is stopped.

    Parameters
    ----------
    location : str or pathlib.Path
        The local directory or ``s3://`` prefix passed to
        :func:`~laurium.labelling.create_assignments`.
    labeller : str
        The Labeller whose Assignment to work through.
    port : int, optional
        The port to serve the app on; marimo picks one if not given.
    headless : bool, default False
        If True, do not open a browser window automatically.

    Raises
    ------
    ImportError
        If marimo is not installed (``pip install 'laurium[labelling]'``).
    """
    open_assignment(location, labeller)
    try:
        import marimo  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "The labelling app needs marimo: pip install 'laurium[labelling]'"
        ) from e

    command = [sys.executable, "-m", "marimo", "run", str(_APP)]
    if port is not None:
        command += ["--port", str(port)]
    if headless:
        command.append("--headless")
    # marimo's argument parser turns values like "123" or "a=b" into other
    # things, so the app gets its settings from the environment instead.
    env = {
        **os.environ,
        LOCATION_VARIABLE: str(location),
        LABELLER_VARIABLE: labeller,
    }
    subprocess.run(command, check=True, env=env)
