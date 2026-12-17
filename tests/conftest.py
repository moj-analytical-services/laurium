"""Shared dummy data for evaluation tests."""

import pandas as pd
import pytest


@pytest.fixture(name="sentiment_df")
def sentiment_df_fixture() -> pd.DataFrame:
    """Binary sentiment: 3 TP, 2 FP, 2 FN, 3 TN (1 = positive)."""
    return pd.DataFrame(
        {
            "text": [f"review {i}" for i in range(10)],
            "human_label": [1, 1, 1, 1, 0, 0, 0, 0, 1, 0],
            "ai_label": [1, 1, 1, 0, 0, 0, 1, 1, 0, 0],
        }
    )


@pytest.fixture(name="email_df")
def email_df_fixture() -> pd.DataFrame:
    """Multi-field email classification; one text contains a script tag."""
    return pd.DataFrame(
        {
            "text": [
                "refund please",
                "<script>alert(1)</script>",
                "server down",
                "contract query",
                "holiday request",
                "lawsuit threat",
            ],
            "department_human": ["hr", "it", "it", "legal", "hr", "legal"],
            "department_ai": ["hr", "it", "legal", "legal", "it", "legal"],
            "sentiment_human": [
                "negative",
                "negative",
                "neutral",
                "neutral",
                "positive",
                "negative",
            ],
            "sentiment_ai": [
                "negative",
                "positive",
                "negative",
                "negative",
                "positive",
                "negative",
            ],
            "action_human": [True, False, True, False, False, True],
            "action_ai": [True, False, False, False, True, True],
        }
    )
