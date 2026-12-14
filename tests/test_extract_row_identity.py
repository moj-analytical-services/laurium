"""Check that decoder predictions stay attached to their source rows."""

from unittest.mock import Mock

import pandas as pd
import pytest

from laurium.decoder_models import BatchExtractor


@pytest.mark.parametrize("labels", [[40, 50], [1, 0], ["a", "a"], []])
def test_process_chunk_preserves_row_identity(labels):
    """Join positional predictions without aligning unrelated index labels."""
    index = pd.Index(labels, name="record")
    texts = ["first", "second"][: len(index)]
    data = pd.DataFrame({"text": texts}, index=index)
    extractor = Mock(spec=BatchExtractor)
    extractor._process_texts.return_value = [{"result": t} for t in texts]

    result = BatchExtractor.process_chunk(extractor, data, "text")

    extractor._process_texts.assert_called_once_with(texts)
    pd.testing.assert_frame_equal(result[data.columns], data)
    if texts:
        assert result["result"].tolist() == texts
