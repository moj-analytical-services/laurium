"""Tests for src/laurium/labelling/identity.py."""

from __future__ import annotations

import logging
from unittest.mock import MagicMock, patch

import pytest
from botocore.exceptions import EndpointConnectionError, NoCredentialsError

from laurium.labelling.identity import platform_username

AP_ARN = (
    "arn:aws:sts::123456789012:assumed-role/alpha_user_jane-doe/"
    "botocore-session-1700000000"
)


def _sts(arn: str = AP_ARN) -> MagicMock:
    """Return an STS client whose caller identity has the given ARN."""
    client = MagicMock()
    client.get_caller_identity.return_value = {"Arn": arn}
    return client


def test_platform_role_gives_username():
    """An Analytical Platform user role gives the username."""
    assert platform_username(_sts()) == "jane-doe"


def test_default_client_is_created_when_none_given():
    """An STS client is created when none is given."""
    with patch(
        "laurium.labelling.identity.boto3.client", return_value=_sts()
    ) as client:
        assert platform_username() == "jane-doe"

    assert client.call_args.args == ("sts",)


@pytest.mark.parametrize(
    "arn",
    [
        "arn:aws:iam::123456789012:user/jane",
        "arn:aws:sts::123456789012:assumed-role/other_role/session",
    ],
)
def test_other_identity_gives_none(arn):
    """An identity that isn't a platform user role gives no username."""
    assert platform_username(_sts(arn)) is None


@pytest.mark.parametrize(
    "error",
    [
        NoCredentialsError(),
        EndpointConnectionError(endpoint_url="https://sts.amazonaws.com"),
    ],
)
def test_failed_lookup_gives_none_and_logs_without_arn(error, caplog):
    """A failed lookup gives no username and doesn't log the account."""
    client = MagicMock()
    client.get_caller_identity.side_effect = error

    with caplog.at_level(logging.WARNING):
        assert platform_username(client) is None

    assert "lookup failed" in caplog.text
    assert "123456789012" not in caplog.text


def test_denied_lookup_gives_none(client_error):
    """A denied lookup gives no username."""
    client = MagicMock()
    client.get_caller_identity.side_effect = client_error("AccessDenied")

    assert platform_username(client) is None


def test_unexpected_response_gives_none():
    """A response without an ARN gives no username rather than an error."""
    client = MagicMock()
    client.get_caller_identity.return_value = {}

    assert platform_username(client) is None
