"""Test the HTML error report."""

import json
import re
from pathlib import Path

import pandas as pd
import pytest

from laurium.components.error_analysis import evaluate_extraction
from laurium.components.error_report import build_error_report


def _payload(html: str) -> dict:
    match = re.search(
        r'<script id="data" type="application/json">(.*?)</script>',
        html,
        re.S,
    )
    assert match
    return json.loads(match.group(1))


def test_build_error_report_lists_each_error_once(
    sentiment_df: pd.DataFrame,
) -> None:
    """Test every FP/FN document is embedded under the right error type."""
    results = evaluate_extraction(
        sentiment_df, {"sentiment": ("ai_label", "human_label")}
    )

    rows = _payload(build_error_report(results))["sentiment"]["rows"]

    by_type: dict[str, list[str]] = {}
    for row in rows:
        by_type.setdefault(row["error_type"], []).append(row["text"])
    assert by_type["FP"] == ["review 6", "review 7"]
    assert by_type["FN"] == ["review 3", "review 8"]
    assert len(rows) == 10


def test_build_error_report_multi_field_tabs_and_matrix(
    email_df: pd.DataFrame,
) -> None:
    """Test one entry per field carrying labels, matrix, rows and ai/human."""
    results = evaluate_extraction(
        email_df,
        {
            "department": ("department_ai", "department_human"),
            "action": ("action_ai", "action_human"),
        },
    )

    payload = _payload(build_error_report(results))

    assert set(payload) == {"department", "action"}
    assert payload["department"]["labels"] == ["hr", "it", "legal"]
    dept = payload["department"]
    assert dept["matrix"] == [[1, 1, 0], [0, 1, 1], [0, 0, 2]]
    mismatch = [r for r in dept["rows"] if r["error_type"] != "correct"]
    assert {(r["human"], r["ai"]) for r in mismatch} == {
        ("it", "legal"),
        ("hr", "it"),
    }


def test_build_error_report_escapes_document_text(
    email_df: pd.DataFrame, tmp_path: Path
) -> None:
    """Test document markup cannot break out of the embedded script."""
    results = evaluate_extraction(
        email_df, {"department": ("department_ai", "department_human")}
    )
    out = tmp_path / "report.html"

    html = build_error_report(results, out, title="<b>x</b>")

    assert "<script>alert(1)" not in html
    assert "<b>x</b>" not in html
    assert html.count("<script") == 2
    assert out.read_text(encoding="utf-8") == html
    texts = [r["text"] for r in _payload(html)["department"]["rows"]]
    assert "<script>alert(1)</script>" in texts


def test_build_error_report_is_offline(sentiment_df: pd.DataFrame) -> None:
    """Test the report references no external resources."""
    results = evaluate_extraction(
        sentiment_df, {"s": ("ai_label", "human_label")}
    )

    html = build_error_report(results)

    assert "http://" not in html
    assert "https://" not in html
    assert "src=" not in html


def test_build_error_report_empty_results_raises() -> None:
    """Test an empty result set is rejected."""
    with pytest.raises(ValueError, match="at least one field"):
        build_error_report({})
