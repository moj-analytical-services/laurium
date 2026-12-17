"""Resolve and validate labeller identifiers.

On the Analytical Platform each user's tools run under an AWS role named
``alpha_user_<username>``; the labeller id is that username. Elsewhere, pass
the labeller id explicitly.
"""

import re
from typing import Any

from laurium.labelling import LabellingError

_LABELLER_ID = re.compile(r"[A-Za-z0-9._-]+")
_AP_ROLE = re.compile(r":(?:assumed-role|role)/alpha_user_([^/]+)")


def validate_labeller_id(labeller_id: Any) -> str:
    """Check that a labeller id is safe to use as a storage path segment.

    Parameters
    ----------
    labeller_id : str
        Candidate labeller id.

    Returns
    -------
    str
        The labeller id.

    Raises
    ------
    LabellingError
        If the id is not made of letters, digits, ``.``, ``_`` or ``-``, or
        is ``.`` or ``..``.
    """
    if (
        not isinstance(labeller_id, str)
        or not _LABELLER_ID.fullmatch(labeller_id)
        or labeller_id in {".", ".."}
    ):
        raise LabellingError(
            f"Invalid labeller id {labeller_id!r}: use only letters, digits, "
            "'.', '_' and '-' (for example an Analytical Platform username)."
        )
    return labeller_id


def resolve_labeller_id(
    override: str | None = None, *, sts_client: Any = None
) -> str:
    """Return the current labeller's id.

    Parameters
    ----------
    override : str, optional
        Explicit labeller id; used as-is (after validation) if given.
    sts_client : optional
        boto3 STS client; created with default credentials if omitted.

    Returns
    -------
    str
        The labeller id.

    Raises
    ------
    LabellingError
        If no override is given and the AWS identity is not an Analytical
        Platform user role.
    """
    if override is not None:
        return validate_labeller_id(override)

    hint = "Pass your username with --labeller."
    try:
        if sts_client is None:
            import boto3

            sts_client = boto3.client("sts")
        arn = sts_client.get_caller_identity()["Arn"]
    except Exception:
        raise LabellingError(
            f"Could not work out who you are from your AWS identity. {hint}"
        ) from None
    match = _AP_ROLE.search(arn)
    if not match:
        raise LabellingError(
            "Your AWS identity is not an Analytical Platform user role. "
            + hint
        )
    return validate_labeller_id(match.group(1))
