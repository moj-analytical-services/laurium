"""Test LLM functions."""

import os
from types import SimpleNamespace

import pytest
import requests
from langchain_core.exceptions import OutputParserException

from laurium.decoder_models.extract import BatchExtractor
from laurium.decoder_models.llm import create_llm


def is_ollama_available(api_url: str = "http://localhost:11434/v1") -> bool:
    """Check whether the Ollama server is active."""
    try:
        response = requests.get(api_url[:-3])
    except requests.exceptions.ConnectionError:
        return False
    return response.status_code == 200


@pytest.mark.parametrize(
    "args",
    [
        pytest.param(
            {
                "llm_platform": "bedrock",
                "model_name": "eu.anthropic.claude-haiku-4-5-20251001-v1:0",
            },
            marks=pytest.mark.skipif(
                not os.environ.get("AWS_ROLE_ARN"),
                reason="No AWS credentials found",
            ),
        ),
        pytest.param(
            {
                "llm_platform": "bedrock",
                "model_name": (
                    "arn:aws:bedrock:eu-west-1:593291632749:inference-profile/"
                    "eu.amazon.nova-micro-v1:0"
                ),
                "aws_model_family": "amazon",
            },
            marks=pytest.mark.skipif(
                not os.environ.get("AWS_ROLE_ARN"),
                reason="No AWS credentials found",
            ),
        ),
        pytest.param(
            {
                "llm_platform": "ollama",
                "model_name": "qwen2.5",
            },
            marks=pytest.mark.skipif(
                not is_ollama_available(),
                reason="No ollama instance available",
            ),
        ),
    ],
)
def test_create_llm(args):
    """Test the `create_llm` function for a range of models and providers."""
    llm = create_llm(**args)
    # Based on https://python.langchain.com/docs/integrations/chat/bedrock/
    messages = [
        (
            "system",
            "You are a helpful assistant that translates English to French."
            "Translate the user sentence.",
        ),
        ("human", "I love programming."),
    ]
    ai_msg = llm.invoke(messages)
    assert isinstance(ai_msg.content, str)
    assert ai_msg.content != ""


@pytest.mark.parametrize("second_retry_succeeds", [True, False])
def test_batch_extraction_failure_summary(mocker, second_retry_succeeds):
    """Only extractions still failing after retries should be counted."""
    mocker.patch.object(BatchExtractor, "__init__", return_value=None)
    extractor = BatchExtractor(
        llm=mocker.Mock(),
        prompt=mocker.Mock(),
        parser=mocker.Mock(),
    )
    extractor.parser = mocker.Mock()
    extractor.parser.pydantic_object.model_fields = {"label": None}
    extractor.chain = mocker.Mock()
    extractor.logger = mocker.Mock()
    extractor.max_concurrency = 5
    extractor.max_retries = 1
    extractor.chain.batch.return_value = [SimpleNamespace(label=None), None]
    extractor.chain.invoke.return_value = (
        SimpleNamespace(label="success") if second_retry_succeeds else None
    )

    results = extractor._process_batch(["first", "second"])

    assert results == [
        {"label": None},
        {"label": "success" if second_retry_succeeds else None},
    ]
    if second_retry_succeeds:
        extractor.logger.warning.assert_not_called()
    else:
        extractor.logger.warning.assert_called_once_with(
            "%d of %d texts could not be extracted after retries.", 1, 2
        )


@pytest.mark.parametrize(
    "error_type, failure",
    [
        (OutputParserException, "Parsing"),
        (ValueError, "Individual processing"),
    ],
)
def test_individual_retry_logs_do_not_include_exception_text(
    mocker, error_type, failure
):
    """Keep model output and other exception details out of retry logs."""
    mocker.patch.object(BatchExtractor, "__init__", return_value=None)
    extractor = BatchExtractor(
        llm=mocker.Mock(),
        prompt=mocker.Mock(),
        parser=mocker.Mock(),
    )
    extractor.parser = mocker.Mock()
    extractor.parser.pydantic_object.model_fields = {"label": None}
    extractor.chain = mocker.Mock()
    extractor.logger = mocker.Mock()
    extractor.max_concurrency = 5
    extractor.max_retries = 2
    extractor.chain.batch.return_value = [None]
    extractor.chain.invoke.side_effect = error_type("sensitive content")

    assert extractor._process_batch(["text"]) == [{"label": None}]
    assert extractor.chain.invoke.call_count == 2
    assert extractor.logger.warning.call_args_list[0] == mocker.call(
        "Attempt %d/%d: %s failed for text %d. Retrying...",
        1,
        2,
        failure,
        0,
    )
    extractor.logger.error.assert_called_once_with(
        "%s failed for text %d after %d attempts.", failure, 0, 2
    )
    assert "sensitive content" not in str(extractor.logger.mock_calls)
