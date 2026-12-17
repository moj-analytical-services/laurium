"""Tests for launching the labelling app for a Labeller."""

import os
import subprocess
import sys
from typing import Literal

import pandas as pd
import pytest

from laurium.labelling import create_assignments, launch, open_assignment


@pytest.mark.parametrize("labeller", ["123", "true", "-bob", "Nan"])
def test_app_opens_the_assignment_launch_was_given(
    tmp_path, monkeypatch, labeller
):
    """Names and locations reach the app exactly as given to launch."""
    location = tmp_path / "team=feedback"
    create_assignments(
        pd.DataFrame({"text": ["Great service", "Too slow"]}),
        {"sentiment": Literal["positive", "negative"]},
        {"sentiment": "Overall sentiment"},
        labellers=[labeller, "alice"],
        location=location,
        text_column="text",
        seed=0,
    )
    launched = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda command, **kwargs: launched.append((command, kwargs)),
    )

    launch(location, labeller, headless=True)

    # Replay what the app process would receive: marimo parses the
    # arguments after "--" with the same parser in script mode.
    command, kwargs = launched[0]
    app_args = command[command.index("--") + 1 :] if "--" in command else []
    monkeypatch.setattr(sys, "argv", ["_app.py", *app_args])
    monkeypatch.setattr(os, "environ", kwargs.get("env") or os.environ)
    from laurium.labelling._app import app

    _, defs = app.run()
    assignment = defs["assignment"]
    assert assignment.labeller == labeller
    assert assignment.records == open_assignment(location, labeller).records
