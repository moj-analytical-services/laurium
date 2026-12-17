"""Tests for finding the current labeller."""

from unittest.mock import MagicMock

import pytest

from laurium.labelling import identity

AP_ARN = (
    "arn:aws:sts::123456789012:assumed-role/alpha_user_jane-doe/"
    "botocore-session-1700000000"
)


def test_labeller_from_arn_returns_username():
    """An AP assumed-role ARN gives the username."""
    assert identity.labeller_from_arn(AP_ARN) == "jane-doe"


@pytest.mark.parametrize(
    "arn",
    [
        "",
        "not an arn",
        "arn:aws:iam::123456789012:user/jane-doe",
        "arn:aws:sts::123456789012:assumed-role/other_role/session",
        "arn:aws:sts::123456789012:assumed-role/alpha_user_/session",
        "arn:aws:sts::123456789012:assumed-role/alpha_user_jane-doe",
        "arn:aws:sts::123456789012:assumed-role/alpha_user_jane-doe/",
        "arn:aws:sts::123456789012:assumed-role/alpha_user_a/b/c",
        "arn:aws:sts::12345:assumed-role/alpha_user_jane-doe/session",
    ],
)
def test_labeller_from_arn_rejects_other_formats(arn):
    """ARNs that are not AP user roles raise a ValueError."""
    with pytest.raises(ValueError, match="Analytical Platform"):
        identity.labeller_from_arn(arn)


def test_get_current_labeller_uses_sts_client():
    """The labeller comes from the caller identity of the STS client."""
    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {"Arn": AP_ARN}

    assert identity.get_current_labeller(sts_client) == "jane-doe"
    sts_client.get_caller_identity.assert_called_once_with()


def test_get_current_labeller_creates_default_client(monkeypatch):
    """Without a client, a default boto3 STS client is used."""
    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {"Arn": AP_ARN}
    created = []

    def fake_client(service_name):
        created.append(service_name)
        return sts_client

    monkeypatch.setattr(identity.boto3, "client", fake_client)

    assert identity.get_current_labeller() == "jane-doe"
    assert created == ["sts"]


def test_get_current_labeller_rejects_non_ap_identity():
    """A non-AP caller identity raises a ValueError."""
    sts_client = MagicMock()
    sts_client.get_caller_identity.return_value = {
        "Arn": "arn:aws:iam::123456789012:user/jane-doe"
    }

    with pytest.raises(ValueError):
        identity.get_current_labeller(sts_client)


def test_check_labeller_override_allows_local_project(tmp_path):
    """A labeller name may be given by hand for a local project."""
    identity.check_labeller_override(str(tmp_path), "demo_user")
    identity.check_labeller_override("relative/folder", "ann.b-1")


@pytest.mark.parametrize("path", ["s3://bucket/project", "s3://bucket"])
def test_check_labeller_override_refuses_s3_project(path):
    """For S3 projects the labeller must come from the AWS identity."""
    with pytest.raises(ValueError, match="local project folder"):
        identity.check_labeller_override(path, "ann")


@pytest.mark.parametrize("name", ["", "../ann", "ann/bob", "-ann"])
def test_check_labeller_override_refuses_bad_names(name):
    """Labeller names must be safe to use in file names."""
    with pytest.raises(ValueError, match="labeller"):
        identity.check_labeller_override("project", name)
