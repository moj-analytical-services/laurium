"""Shared synthetic fixtures for the labelling tests."""

from typing import Literal

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sentiment_data() -> pd.DataFrame:
    """Three synthetic sentiment texts, as in the issue example."""
    return pd.DataFrame(
        {
            "text": [
                "I love this product!",
                "This is terrible.",
                "It is fine, nothing special.",
            ]
        }
    )


@pytest.fixture
def sentiment_schema() -> dict:
    """Single-field binary sentiment schema from the README."""
    return {"ai_label": Literal[0, 1]}


@pytest.fixture
def sentiment_descriptions() -> dict[str, str]:
    """Descriptions for the sentiment schema."""
    return {"ai_label": "Sentiment classification (1=positive, 0=negative)"}


@pytest.fixture
def feedback_data() -> pd.DataFrame:
    """100 deterministic synthetic customer-feedback texts."""
    rng = np.random.default_rng(1234)
    topics = ["login", "invoice", "delivery", "app crash", "refund"]
    tones = ["great", "slow", "broken", "confusing", "fine"]
    texts = [
        f"Feedback {i}: the {rng.choice(topics)} was {rng.choice(tones)}."
        for i in range(100)
    ]
    return pd.DataFrame(
        {
            "feedback_id": [f"FB-{i:03d}" for i in range(100)],
            "text": texts,
            "channel": rng.choice(["email", "phone", "web"], size=100),
        }
    )


@pytest.fixture
def feedback_schema() -> dict:
    """Four-field customer-feedback schema from the README."""
    return {
        "sentiment": Literal["positive", "negative", "neutral"],
        "urgency": Literal[1, 2, 3, 4, 5],
        "department": Literal["IT", "Support", "Product", "Sales", "Other"],
        "action_required": Literal["yes", "no"],
    }


@pytest.fixture
def feedback_descriptions() -> dict[str, str]:
    """Descriptions for the customer-feedback schema from the README."""
    return {
        "sentiment": "Customer's emotional tone",
        "urgency": "How quickly this needs attention (1=low, 5=urgent)",
        "department": "Which department should handle this",
        "action_required": "Whether immediate action is needed",
    }


@pytest.fixture
def project_location(tmp_path) -> str:
    """Local directory path for a new labelling project."""
    return str(tmp_path / "project")
