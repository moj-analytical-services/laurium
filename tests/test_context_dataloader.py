"""Tests for NLI context-to-dataloader preprocessing."""

from unittest.mock import Mock

import pandas as pd
import pytest
import torch

from laurium.encoder_models.transformers import preprocess


@pytest.mark.parametrize("gendered", [True, False])
def test_context_dataloader_pairs_hypotheses_in_row_order(
    monkeypatch, gendered
):
    """Keep repeated clusters in order and preserve the ungendered call."""
    tokenizer = Mock(
        return_value={
            "input_ids": torch.tensor([[1], [2], [3]]),
            "token_type_ids": torch.zeros(3, 1, dtype=torch.long),
            "attention_mask": torch.ones(3, 1, dtype=torch.long),
        }
    )
    monkeypatch.setattr(
        preprocess.AutoTokenizer,
        "from_pretrained",
        Mock(return_value=tokenizer),
    )
    processor = preprocess.Preprocessor(
        "local", "default", gendered_hypotheses=gendered
    )
    frame = pd.DataFrame(
        {"cluster_id": [4, 2, 4], "context": ["first", "second", "third"]}
    )
    genders = {2: "M", 4: "F"}
    if gendered:
        with pytest.raises(ValueError, match="hypothesis_dict"):
            processor.df_context_to_dataloader(frame, genders)
        loader = processor.df_context_to_dataloader(
            frame, genders, hypothesis_dict={"M": "his", "F": "hers"}
        )
        expected = ["hers", "his", "hers"]
    else:
        loader = processor.df_context_to_dataloader(frame, genders)
        expected = ["default"] * 3

    assert tokenizer.call_args.args == (frame["context"].tolist(), expected)
    assert next(iter(loader))[0].tolist() == [[1], [2], [3]]
