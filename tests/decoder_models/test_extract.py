"""Tests for decoder extraction and multi-run agreement."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from unittest.mock import Mock, patch

import pandas as pd
import pytest
from httpx import ConnectError
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from laurium.decoder_models.extract import BatchExtractor, _field_agreement


class Labels(BaseModel):
    """Schema with optional values and a non-null default."""

    label: str | None = None
    flags: list[int] | None = None
    rating: int | None = 0


@pytest.fixture
def scripted_extractor() -> Iterator[tuple[BatchExtractor[Labels], Mock]]:
    """Use a real prompt and parser with a scripted model boundary."""
    extractor = BatchExtractor(
        FakeListChatModel(responses=[], cache=False),
        ChatPromptTemplate.from_template("Label this text: {text}"),
        PydanticOutputParser(pydantic_object=Labels),
        batch_size=2,
        max_concurrency=1,
        max_retries=2,
    )
    with patch.object(FakeListChatModel, "_call", autospec=True) as calls:
        yield extractor, calls


@pytest.mark.parametrize(
    ("reference", "comparisons", "field", "expected"),
    [
        (Labels(label="A"), [Labels(label="A")], "label", (0.0, 1, "ok")),
        (
            Labels(label="A"),
            [Labels(label="A"), Labels(label="B"), None],
            "label",
            (0.5, 2, "ok"),
        ),
        (
            Labels(label=None),
            [Labels(label=None), Labels(), Labels(label="A")],
            "label",
            (0.5, 2, "ok"),
        ),
        (Labels(rating=0), [Labels(rating=0)], "rating", (0.0, 1, "ok")),
        (Labels(label=""), [Labels(label="")], "label", (0.0, 1, "ok")),
        (
            Labels(flags=[1, 2]),
            [Labels(flags=[2, 1])],
            "flags",
            (1.0, 1, "ok"),
        ),
        (
            Labels(rating=0),
            [Labels(), None],
            "rating",
            (1.0, 0, "no_usable_comparisons"),
        ),
        (
            Labels(),
            [Labels(rating=0)],
            "rating",
            (1.0, 0, "reference_missing"),
        ),
        (None, [Labels(label=None)], "label", (1.0, 0, "reference_failed")),
    ],
)
def test_field_agreement_uses_only_explicit_valid_votes(
    reference: Labels | None,
    comparisons: list[Labels | None],
    field: str,
    expected: tuple[float, int, str],
) -> None:
    """Compare exact values without counting failures or defaulted fields."""
    assert _field_agreement(reference, comparisons, field) == expected


def test_legacy_fallback_keeps_recoveries_and_flattens_failures(
    scripted_extractor: tuple[BatchExtractor[Labels], Mock],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Legacy output uses schema values and nulls for exhausted rows."""
    extractor, calls = scripted_extractor
    calls.side_effect = [
        '{"label":"discarded batch result"}',
        "private output not JSON",
        '{"label":"recovered"}',
        "private output not JSON",
        "private output not JSON",
    ]
    chunk = pd.DataFrame({"text": ["first", "second"]})

    result = extractor.process_chunk(chunk, "text")

    assert result.columns.tolist() == ["text", "label", "flags", "rating"]
    assert result.loc[0, "label"] == "recovered"
    assert result.loc[1, ["label", "flags", "rating"]].isna().all()
    pd.testing.assert_series_equal(result["text"], chunk["text"])
    assert calls.call_count == 5
    assert "private output" not in caplog.text
    assert any(
        record.levelno == logging.ERROR
        and "err=OutputParserException" in record.message
        for record in caplog.records
    )


@pytest.mark.parametrize("with_uncertainty", [False, True])
@pytest.mark.parametrize(
    ("failure", "expected", "message"),
    [
        (ConnectError("offline"), RuntimeError, "ollama serve"),
        (ValueError("provider configuration"), ValueError, "configuration"),
    ],
)
def test_primary_provider_errors_propagate(
    scripted_extractor: tuple[BatchExtractor[Labels], Mock],
    with_uncertainty: bool,
    failure: Exception,
    expected: type[Exception],
    message: str,
) -> None:
    """Fatal batch errors are not mistaken for uncertainty or retried."""
    extractor, calls = scripted_extractor
    calls.side_effect = failure
    chunk = pd.DataFrame({"text": ["first"]})

    with pytest.raises(expected, match=message):
        if with_uncertainty:
            extractor.process_chunk_with_uncertainty(
                chunk, "text", 2, ["label"]
            )
        else:
            extractor.process_chunk(chunk, "text")
    assert calls.call_count == 1


def test_uncertainty_keeps_reference_and_aligns_batches_by_position(
    scripted_extractor: tuple[BatchExtractor[Labels], Mock],
) -> None:
    """All passes use the same batches and retain the reference row values."""
    extractor, calls = scripted_extractor
    responses = [
        '{"label":"A","flags":[1,2],"rating":1}',
        '{"label":"X","flags":[],"rating":2}',
        '{"label":"Z","flags":[3],"rating":3}',
        '{"label":"B","flags":[2,1]}',
        '{"label":"X","flags":[]}',
        '{"label":"Z","flags":[3]}',
        '{"label":"B","flags":[1,2]}',
        '{"label":"X","flags":[]}',
        '{"label":"W","flags":[3]}',
    ]
    calls.side_effect = responses
    chunk = pd.DataFrame(
        {"text": ["first", "second", "third"], "id": [1, 2, 3]},
        index=pd.Index([8, 8, 3], name="source"),
    )

    with patch.object(
        FakeListChatModel,
        "batch",
        autospec=True,
        side_effect=FakeListChatModel.batch,
    ) as batches:
        result = extractor.process_chunk_with_uncertainty(
            chunk, "text", 3, ["label", "flags"]
        )

    pd.testing.assert_frame_equal(result[["text", "id"]], chunk)
    assert result["label"].tolist() == ["A", "X", "Z"]
    assert result["rating"].tolist() == [1, 2, 3]
    assert result["label__uncertainty"].tolist() == [1.0, 0.0, 0.5]
    assert result["flags__uncertainty"].tolist() == [0.5, 0.0, 0.0]
    assert result["row_uncertainty"].tolist() == [1.0, 0.0, 0.5]
    assert result["label__usable_comparisons"].tolist() == [2, 2, 2]
    assert result["flags__status"].tolist() == ["ok"] * 3
    assert result["failed_runs"].tolist() == [0, 0, 0]
    assert "rating__uncertainty" not in result
    assert [len(call.args[1]) for call in batches.call_args_list] == [2, 1] * 3
    assert calls.call_count == 9
    pass_prompts = [call.args[1] for call in calls.call_args_list]
    assert pass_prompts[:3] == pass_prompts[3:6] == pass_prompts[6:]

    calls.side_effect = responses
    repeated = extractor.process_chunk_with_uncertainty(
        chunk, "text", 3, ["label", "flags"]
    )
    pd.testing.assert_frame_equal(repeated, result)


def test_uncertainty_counts_successful_retry_as_one_vote(
    scripted_extractor: tuple[BatchExtractor[Labels], Mock],
) -> None:
    """An exhausted later run is excluded; a recovered run counts once."""
    extractor, calls = scripted_extractor
    calls.side_effect = [
        '{"label":"A"}',
        "not JSON",
        '{"label":"A"}',
        '{"label":"B"}',
        "not JSON",
        "not JSON",
        "not JSON",
    ]

    result = extractor.process_chunk_with_uncertainty(
        pd.DataFrame({"text": ["first"]}), "text", 4, ["label"]
    )

    assert result.loc[0, "label__uncertainty"] == 0.5
    assert result.loc[0, "label__usable_comparisons"] == 2
    assert result.loc[0, "failed_runs"] == 1
    assert calls.call_count == 7


@pytest.mark.parametrize(
    ("responses", "status", "count", "failed_runs", "score"),
    [
        (
            ['{"label":null,"flags":null,"rating":null}'] * 2,
            "ok",
            1,
            0,
            0.0,
        ),
        (
            ["not JSON"] * 3 + ['{"label":"later"}'],
            "reference_failed",
            0,
            1,
            1.0,
        ),
        (["{}", '{"label":"later"}'], "reference_missing", 0, 0, 1.0),
        (['{"label":null}', "{}"], "no_usable_comparisons", 0, 0, 1.0),
    ],
)
def test_uncertainty_distinguishes_null_from_missing_or_failed(
    scripted_extractor: tuple[BatchExtractor[Labels], Mock],
    responses: list[str],
    status: str,
    count: int,
    failed_runs: int,
    score: float,
) -> None:
    """The real parser preserves explicit null and omission information."""
    extractor, calls = scripted_extractor
    calls.side_effect = responses

    result = extractor.process_chunk_with_uncertainty(
        pd.DataFrame({"text": ["first"]}), "text", 2, ["label"]
    )

    row = result.iloc[0]
    assert pd.isna(row["label"])
    assert row["label__status"] == status
    assert row["label__usable_comparisons"] == count
    assert row["failed_runs"] == failed_runs
    assert row["row_uncertainty"] == row["label__uncertainty"] == score


@pytest.mark.parametrize(
    ("n_runs", "fields", "columns", "message"),
    [
        (1, ["label"], ["text"], "n_runs"),
        (2.5, ["label"], ["text"], "n_runs"),
        (True, ["label"], ["text"], "n_runs"),
        (2, [], ["text"], "fields"),
        (2, "label", ["text"], "fields"),
        (2, ["unknown"], ["text"], "schema fields"),
        (2, ["label", "label"], ["text"], "duplicates"),
        (2, ["label"], ["other"], "text column"),
        (2, ["label"], ["text", "text"], "text column"),
        (2, ["label"], ["text", "label__status"], "collide"),
        (2, ["label"], ["text", "row_uncertainty"], "collide"),
    ],
)
def test_uncertainty_invalid_inputs_do_not_call_model(
    scripted_extractor: tuple[BatchExtractor[Labels], Mock],
    n_runs: int | float,
    fields: list[str] | str,
    columns: list[str],
    message: str,
) -> None:
    """Validate opt-in configuration before starting the first pass."""
    extractor, calls = scripted_extractor
    chunk = pd.DataFrame([["sample"] * len(columns)], columns=columns)

    with pytest.raises(ValueError, match=message):
        extractor.process_chunk_with_uncertainty(chunk, "text", n_runs, fields)
    calls.assert_not_called()


def test_uncertainty_diagnostics_cannot_replace_schema_fields() -> None:
    """A reserved output name also collides when it is a schema field."""

    class CollidingLabels(BaseModel):
        """Schema with a field reserved for row diagnostics."""

        row_uncertainty: str

    extractor = BatchExtractor(
        FakeListChatModel(responses=[], cache=False),
        ChatPromptTemplate.from_template("{text}"),
        PydanticOutputParser(pydantic_object=CollidingLabels),
    )
    with (
        patch.object(FakeListChatModel, "_call", autospec=True) as calls,
        pytest.raises(ValueError, match="collide"),
    ):
        extractor.process_chunk_with_uncertainty(
            pd.DataFrame({"text": ["first"]}), "text", 2, ["row_uncertainty"]
        )
    calls.assert_not_called()


def test_uncertainty_empty_chunk_returns_layout_without_calls(
    scripted_extractor: tuple[BatchExtractor[Labels], Mock],
) -> None:
    """Empty results still include the schema and selected diagnostics."""
    extractor, calls = scripted_extractor
    chunk = pd.DataFrame({"text": []}, index=pd.Index([], name="source"))

    result = extractor.process_chunk_with_uncertainty(
        chunk, "text", 2, ["label"]
    )

    assert result.empty
    pd.testing.assert_index_equal(result.index, chunk.index)
    assert result.columns.tolist() == [
        "text",
        "label",
        "flags",
        "rating",
        "label__uncertainty",
        "label__usable_comparisons",
        "label__status",
        "failed_runs",
        "row_uncertainty",
    ]
    calls.assert_not_called()
