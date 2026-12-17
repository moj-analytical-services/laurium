"""Find the labeller's Analytical Platform username."""

from __future__ import annotations

import logging
import re
from typing import Any

import boto3
from botocore.config import Config

logger = logging.getLogger(__name__)

# Analytical Platform users assume an IAM role named alpha_user_<username>.
_ROLE_PATTERN = re.compile(r":assumed-role/alpha_user_([^/]+)/")
_STS_CONFIG = Config(
    connect_timeout=3, read_timeout=3, retries={"max_attempts": 1}
)


def platform_username(sts_client: Any = None) -> str | None:
    """Return the platform username from the workspace's AWS identity.

    The AWS identity comes from the workspace's credentials, which the
    labeller can't easily change, unlike environment variables.

    Parameters
    ----------
    sts_client : optional
        A ``boto3`` STS client to use; one is created if not given.

    Returns
    -------
    str or None
        The username, or None if the lookup fails or the identity isn't an
        Analytical Platform user role. The app then asks the labeller to
        type their name.
    """
    # The app must start whatever goes wrong, so any failure falls back to a
    # typed name.
    try:
        client = sts_client or boto3.client("sts", config=_STS_CONFIG)
        match = _ROLE_PATTERN.search(client.get_caller_identity()["Arn"])
    except Exception as exc:
        logger.warning(
            f"platform username lookup failed err={type(exc).__name__}"
        )
        return None
    if match is None:
        logger.warning("platform username not found in the AWS identity")
        return None
    return match.group(1)
