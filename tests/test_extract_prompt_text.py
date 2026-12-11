"""Check prompt rendering at the decoder's model boundary."""

import pandas as pd
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel

from laurium.decoder_models import BatchExtractor


class Result(BaseModel):
    """Synthetic decoder result."""

    label: str


def test_batch_and_retry_render_original_text():
    """Deliver the original string to the model on both attempts."""
    received = []

    def respond(prompt):
        received.append(prompt.to_messages()[-1].content)
        return "invalid" if len(received) == 1 else '{"label":"found"}'

    extractor = BatchExtractor(
        RunnableLambda(respond),
        ChatPromptTemplate.from_messages([("human", "Read: {text}")]),
        PydanticOutputParser(pydantic_object=Result),
    )
    text = "Box {'colour': 'blue'}\non shelf 2"
    result = extractor.process_chunk(pd.DataFrame({"text": [text]}), "text")

    assert received == [f"Read: {text}", f"Read: {text}"]
    assert result["label"].tolist() == ["found"]
