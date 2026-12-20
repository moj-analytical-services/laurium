"""Check decoder fallback across mixed batch outcomes."""

from collections import Counter

import pandas as pd
import pytest
from httpx import ConnectError
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from laurium.decoder_models import BatchExtractor


class Result(BaseModel):
    """Synthetic decoder result."""

    label: str


def make_extractor(respond):
    """Create a decoder with a deterministic, in-process model."""
    return BatchExtractor(
        RunnableLambda(respond),
        ChatPromptTemplate.from_template("{text}"),
        PydanticOutputParser(pydantic_object=Result),
        max_concurrency=1,
        max_retries=2,
    )


def test_mixed_batch_retries_only_failures():
    """Retain successes and respect per-item retry limits and ordering."""
    names = ["first", "second", "third"]
    calls = Counter()

    def respond(prompt):
        message = prompt.to_messages()[-1].content
        name = next(name for name in names if name in message)
        calls[name] += 1
        if name == "first":
            return '{"label":"ready"}'
        if name == "second" and calls[name] == 2:
            return '{"label":"recovered"}'
        return "invalid"

    result = make_extractor(respond).process_chunk(
        pd.DataFrame({"text": names}), "text"
    )
    assert result["label"].tolist() == ["ready", "recovered", None]
    assert calls == {"first": 1, "second": 2, "third": 3}


@pytest.mark.parametrize(
    ("error", "expected"), [(ConnectError, RuntimeError), (KeyError, KeyError)]
)
def test_non_parser_batch_errors_propagate(error, expected):
    """Keep connection diagnostics and unexpected exceptions visible."""

    def respond(_):
        raise error("synthetic failure")

    with pytest.raises(expected) as caught:
        make_extractor(respond).process_chunk(
            pd.DataFrame({"text": ["first"]}), "text"
        )
    if error is ConnectError:
        assert isinstance(caught.value.__cause__, ConnectError)
