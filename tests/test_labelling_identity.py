"""Tests for resolving the labeller identity."""

import pytest
from botocore.exceptions import NoCredentialsError

from laurium.labelling import LabellingError
from laurium.labelling.identity import (
    resolve_labeller_id,
    validate_labeller_id,
)


def _sts(mocker, arn):
    client = mocker.MagicMock()
    client.get_caller_identity.return_value = {"Arn": arn}
    return client


def test_override_wins(mocker):
    """An explicit labeller id is used without calling AWS."""
    sts = _sts(mocker, "unused")
    assert resolve_labeller_id("alice", sts_client=sts) == "alice"
    sts.get_caller_identity.assert_not_called()


@pytest.mark.parametrize(
    "arn",
    [
        "arn:aws:sts::123456789012:assumed-role/alpha_user_jbloggs/botocore",
        "arn:aws:iam::123456789012:role/alpha_user_jbloggs",
    ],
)
def test_alpha_user_role(mocker, arn):
    """The AP role name alpha_user_<name> gives <name>."""
    assert resolve_labeller_id(sts_client=_sts(mocker, arn)) == "jbloggs"


def test_unrecognised_identity(mocker):
    """Other identities ask the user to pass --labeller."""
    sts = _sts(mocker, "arn:aws:iam::123456789012:user/someone")
    with pytest.raises(LabellingError, match="--labeller"):
        resolve_labeller_id(sts_client=sts)


def test_no_credentials(mocker):
    """Missing credentials ask the user to pass --labeller."""
    sts = mocker.MagicMock()
    sts.get_caller_identity.side_effect = NoCredentialsError()
    with pytest.raises(LabellingError, match="--labeller"):
        resolve_labeller_id(sts_client=sts)


@pytest.mark.parametrize("bad", ["", "a b", "a/b", "..", ".", 3])
def test_validate_labeller_id_rejects(bad):
    """Labeller ids must be safe single path segments."""
    with pytest.raises(LabellingError):
        validate_labeller_id(bad)
