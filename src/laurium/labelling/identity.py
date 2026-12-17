"""Resolve which labeller is using the interface.

Personal mode takes the labeller ID from launch configuration. Hosted mode
takes it only from a trusted request header set by an authenticating proxy.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from laurium.labelling.errors import (
    AccessDeniedError,
    InvalidLabellerIdError,
    NotALabellerError,
)
from laurium.labelling.session import LabellerSession
from laurium.labelling.storage import Storage

LABELLER_ENV_VAR = "LAURIUM_LABELLER"


def personal_identity(labeller: str | None = None) -> str:
    """Return the labeller ID for personal mode.

    Parameters
    ----------
    labeller : str, optional
        An explicit labeller ID. Defaults to the ``LAURIUM_LABELLER``
        environment variable.

    Returns
    -------
    str
        The labeller ID.

    Raises
    ------
    AccessDeniedError
        If no labeller ID is configured.
    """
    labeller = labeller or os.environ.get(LABELLER_ENV_VAR)
    if not labeller:
        raise AccessDeniedError(
            "No labeller configured. Launch with --labeller or set "
            f"{LABELLER_ENV_VAR}."
        )
    return labeller.strip()


def hosted_identity(
    headers: Mapping[str, str] | None, identity_header: str
) -> str:
    """Return the lowercased identity from a trusted request header.

    Parameters
    ----------
    headers : Mapping[str, str] or None
        The request headers.
    identity_header : str
        Name of the header set by the authenticating proxy. Matched
        case-insensitively.

    Returns
    -------
    str
        The identity, lowercased.

    Raises
    ------
    AccessDeniedError
        If the header is missing or empty.
    """
    wanted = identity_header.strip().lower()
    for name, value in (headers or {}).items():
        if name.lower() == wanted and value and value.strip():
            return value.strip().lower()
    raise AccessDeniedError("Access denied: you are not signed in.")


def open_labeller_session(
    storage_uri: "str | Path | Storage",
    *,
    labeller: str | None = None,
    identity_header: str | None = None,
    headers: Mapping[str, str] | None = None,
) -> LabellerSession:
    """Open the session for the labeller using the interface.

    Parameters
    ----------
    storage_uri : str, pathlib.Path or Storage
        The project location.
    labeller : str, optional
        Personal mode labeller ID. Defaults to ``LAURIUM_LABELLER``. Not
        allowed in hosted mode.
    identity_header : str, optional
        Enables hosted mode, taking identity from this request header.
    headers : Mapping[str, str], optional
        The request headers, used in hosted mode.

    Returns
    -------
    LabellerSession
        The labeller's session.

    Raises
    ------
    AccessDeniedError
        If the labeller cannot be identified or may not access the project.
    NotALabellerError
        In personal mode, if the labeller is not part of the project.
    """
    if identity_header:
        if labeller:
            raise ValueError(
                "A labeller ID cannot be given in hosted mode; identity "
                "comes only from the trusted header."
            )
        identity = hosted_identity(headers, identity_header)
        try:
            return LabellerSession.open(storage_uri, identity)
        except (NotALabellerError, InvalidLabellerIdError):
            raise AccessDeniedError(
                "Access denied: you are not a labeller on this project."
            ) from None
    return LabellerSession.open(storage_uri, personal_identity(labeller))


def session_for_request(
    storage_uri: "str | Path | Storage",
    request: Any,
    *,
    labeller: str | None = None,
    identity_header: str | None = None,
) -> LabellerSession:
    """Open the session for the labeller making a web request.

    Only the request headers are read, and only in hosted mode. Query
    parameters and any other request data are ignored, so they cannot be
    used to choose a labeller.

    Parameters
    ----------
    storage_uri : str, pathlib.Path or Storage
        The project location.
    request : Any
        The request, with a ``headers`` mapping, or None outside a web
        session.
    labeller : str, optional
        Personal mode labeller ID.
    identity_header : str, optional
        Enables hosted mode, taking identity from this request header.

    Returns
    -------
    LabellerSession
        The labeller's session.
    """
    headers = getattr(request, "headers", None) if identity_header else None
    return open_labeller_session(
        storage_uri,
        labeller=labeller,
        identity_header=identity_header,
        headers=headers,
    )
