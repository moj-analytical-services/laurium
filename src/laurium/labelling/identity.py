"""Find the person who is labelling.

On the Analytical Platform (AP), each user works with an AWS role called
``alpha_user_<username>``. The username in the role name identifies the
labeller.

For a local project folder, for example the demo project, the labeller can
be given by hand instead. This is never allowed for a project in Amazon S3.
"""

import re
from typing import Any

import boto3

from laurium.labelling.assign import check_labeller_names
from laurium.labelling.storage import is_s3_path

_AP_ARN_PATTERN = re.compile(
    r"arn:aws:sts::\d{12}:assumed-role/alpha_user_(?P<user>[^/]+)/[^/]+"
)


def labeller_from_arn(arn: str) -> str:
    """Get the AP username from an STS caller ARN.

    Parameters
    ----------
    arn : str
        The caller ARN (Amazon Resource Name) from STS
        ``get_caller_identity``. On the AP this has the form
        ``arn:aws:sts::<account>:assumed-role/alpha_user_<username>/<session>``.

    Returns
    -------
    str
        The username.

    Raises
    ------
    ValueError
        If the ARN does not have the AP user role form.
    """
    match = _AP_ARN_PATTERN.fullmatch(arn)
    if match is None:
        raise ValueError(
            f"Cannot find the labeller from the AWS identity {arn!r}. "
            "Expected an Analytical Platform user role of the form "
            "'arn:aws:sts::<account>:assumed-role/alpha_user_<username>/"
            "<session>'."
        )
    return match.group("user")


def get_current_labeller(sts_client: Any | None = None) -> str:
    """Get the AP username of the current AWS caller.

    Parameters
    ----------
    sts_client : Any, optional
        A boto3 STS client. If not given, a new client is created with
        ``boto3.client("sts")``.

    Returns
    -------
    str
        The username.

    Raises
    ------
    ValueError
        If the caller is not an AP user role.
    """
    client = sts_client if sts_client is not None else boto3.client("sts")
    return labeller_from_arn(client.get_caller_identity()["Arn"])


def check_labeller_override(project_path: str, labeller: str) -> None:
    """Check that a labeller name may be given by hand.

    A labeller name given by hand (for example with ``--labeller``) is only
    allowed for a local project folder. For a project in Amazon S3, the
    labeller must come from the AWS identity, so that people cannot label
    as someone else.

    Parameters
    ----------
    project_path : str
        The project folder or ``s3://`` path.
    labeller : str
        The labeller name given by hand.

    Raises
    ------
    ValueError
        If the project is in S3, or the name is not a valid labeller name.
    """
    if is_s3_path(project_path):
        raise ValueError(
            "A labeller name can only be given for a local project folder. "
            "For a project in S3, the labeller is found from your AWS "
            "identity."
        )
    check_labeller_names([labeller])
