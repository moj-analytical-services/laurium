"""Check the decoder's own logging on batch and retry failures."""

import logging
from unittest.mock import Mock

from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from laurium.decoder_models import BatchExtractor


class Result(BaseModel):
    """Synthetic decoder result."""

    label: str


def test_decoder_logs_exclude_error_payload(caplog):
    """Keep failure types and retry positions without echoed model output."""
    extractor = BatchExtractor(
        RunnableLambda(lambda _: ""),
        ChatPromptTemplate.from_template("{text}"),
        PydanticOutputParser(pydantic_object=Result),
        max_retries=2,
    )
    extractor.chain = Mock()
    extractor.chain.batch.side_effect = OutputParserException("BATCH_MARKER")
    extractor.chain.invoke.side_effect = ValueError("ITEM_MARKER")

    with caplog.at_level(logging.WARNING, logger=extractor.logger.name):
        result = extractor._process_batch(["SOURCE_MARKER"])

    assert result == [{"label": None}]

    assert "OutputParserException" in caplog.text
    assert "Attempt 1/2 failed for text 0: ValueError" in caplog.text
    assert "after 2 attempts: ValueError" in caplog.text
    for marker in ["BATCH_MARKER", "ITEM_MARKER", "SOURCE_MARKER"]:
        assert marker not in caplog.text
