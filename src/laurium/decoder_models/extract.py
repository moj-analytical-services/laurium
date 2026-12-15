"""Module for batch processing text samples with LLM extraction."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import pandas as pd
from httpx import ConnectError
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

logger = logging.getLogger(__name__)


def _field_agreement(
    reference: BaseModel | None,
    comparisons: Sequence[BaseModel | None],
    field: str,
) -> tuple[float, int, str]:
    """Return uncertainty, the number of comparisons used, and a status."""
    if reference is None:
        return 1.0, 0, "reference_failed"
    if field not in reference.model_fields_set:
        return 1.0, 0, "reference_missing"

    reference_value = getattr(reference, field)
    usable = matching = 0
    for result in comparisons:
        if result is not None and field in result.model_fields_set:
            usable += 1
            matching += getattr(result, field) == reference_value

    if not usable:
        return 1.0, 0, "no_usable_comparisons"
    return 1 - matching / usable, usable, "ok"


class BatchExtractor[OutputT: BaseModel]:
    """A class for batch processing text samples using LLM extraction.

    This class handles the batch processing of text samples through a language
    model and fallback to individual processing when batch processing fails.

    Parameters
    ----------
    llm : BaseChatModel
        The language model to use for extraction.
    prompt : ChatPromptTemplate
        The prompt template for the extraction task.
    parser : PydanticOutputParser
        Parser for structured output.
    batch_size : int, optional
        The number of samples to process in each batch, default is 1000.
    max_concurrency : int, optional
        Maximum number of concurrent operations, default is 5.
    max_retries : int, optional
        Maximum number of retries for fallback individual processing,
        must be at least 1, default is 1.

    Attributes
    ----------
    batch_size : int
        The size of batches for processing.
    max_concurrency : int
        Maximum number of concurrent operations allowed.
    max_retries : int
        Maximum number of retries for fallback individual processing.
    prompt : ChatPromptTemplate
        The configured prompt template.
    logger : logging.Logger
        Logger instance for the class.
    parser : PydanticOutputParser
        Parser for structured output.
    chain : Chain
        The processing chain combining prompt, LLM, and parser.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        prompt: ChatPromptTemplate,
        parser: PydanticOutputParser[OutputT],
        batch_size: int = 1000,
        max_concurrency: int = 5,
        max_retries: int = 1,
    ) -> None:
        """Initialize the BatchExtractor.

        Parameters
        ----------
        llm : BaseChatModel
            The language model to use for extraction tasks.
        prompt : ChatPromptTemplate
            The prompt template that defines the extraction task.
        parser : PydanticOutputParser
            Parser for structured output.
        batch_size : int, optional
            Number of samples to process in each batch, default is 1000.
        max_concurrency : int, optional
            Maximum number of concurrent operations allowed, default is 5.
        max_retries : int, optional
            Maximum number of retries for fallback individual processing,
            must be at least 1, default is 1.

        Notes
        -----
        The initializer sets up the processing chain combining the prompt
        template, language model, and Pydantic output parser for structured
        data extraction.
        """
        if max_retries < 1:
            raise ValueError(
                f"max_retries must be at least 1, got {max_retries}. "
            )

        self.batch_size = batch_size
        self.max_concurrency = max_concurrency
        self.max_retries = max_retries
        self.prompt = prompt
        self.logger = logger
        self.parser = parser
        self.chain = {"text": lambda x: x} | prompt | llm | parser

    def _process_batch(self, texts: list[str]) -> list[BaseModel | None]:
        """Process a batch of texts with fallback to individual processing.

        Parameters
        ----------
        texts : list[str]
            List of text samples to process.

        Returns
        -------
        list[BaseModel | None]
            Parsed results, with None for exhausted failures.

        Notes
        -----
        A batch parser exception triggers individual retries for the whole
        batch. Otherwise, only empty results are retried.
        """
        try:
            batch_results: list[BaseModel | None] = self.chain.batch(
                [{"text": text} for text in texts],
                {"max_concurrency": self.max_concurrency},
            )
            processed_results = [
                result if result else None for result in batch_results
            ]
        except OutputParserException as exc:
            self.logger.warning(
                f"batch extraction failed err={type(exc).__name__}"
            )
            processed_results = [None] * len(texts)
        except ConnectError as exc:
            raise RuntimeError(
                "Could not connect to Ollama - have you run `ollama serve`?"
            ) from exc

        for i, text in enumerate(texts):
            if processed_results[i] is not None:
                continue
            for attempt in range(1, self.max_retries + 1):
                log_failure = (
                    self.logger.error
                    if attempt == self.max_retries
                    else self.logger.warning
                )
                try:
                    result = self.chain.invoke({"text": text})
                except Exception as exc:
                    log_failure(
                        f"individual extraction failed index={i} "
                        f"attempt={attempt} err={type(exc).__name__}"
                    )
                else:
                    if result:
                        processed_results[i] = result
                        break
                    log_failure(
                        f"individual extraction failed index={i} "
                        f"attempt={attempt} err=empty_result"
                    )

        return processed_results

    def _process_texts(self, texts: list[str]) -> list[BaseModel | None]:
        """Process a list of texts in batches.

        Parameters
        ----------
        texts : list[str]
            List of text samples to process.

        Returns
        -------
        list[BaseModel | None]
            Parsed results in input order, with None for exhausted failures.
        """
        all_results = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            results = self._process_batch(batch)
            all_results.extend(results)
        return all_results

    def process_chunk(
        self,
        chunk_df: pd.DataFrame,
        text_column: str,
    ) -> pd.DataFrame:
        """Process a single chunk of data and return the processed DataFrame.

        Parameters
        ----------
        chunk_df : pd.DataFrame
            Input DataFrame containing the text samples.
        text_column : str
            Name of the column containing text samples.

        Returns
        -------
        pd.DataFrame
            A copy of the input DataFrame with additional columns for
            structured output attributes. Column names are the parser field
            names

        Notes
        -----
        The method preserves all original columns and adds or updates
        the specified output attribute columns.
        """
        texts = chunk_df[text_column].tolist()
        failure_result = dict.fromkeys(
            self.parser.pydantic_object.model_fields
        )
        extracted_results = [
            result.__dict__ if result is not None else failure_result
            for result in self._process_texts(texts)
        ]

        # Create a DataFrame from the extracted results and combine with the
        # original input DataFrame
        extracted_results_df = pd.DataFrame(extracted_results)
        merged_df = pd.concat([chunk_df, extracted_results_df], axis=1)
        return merged_df

    def process_chunk_with_uncertainty(
        self,
        chunk_df: pd.DataFrame,
        text_column: str,
        n_runs: int,
        fields: Sequence[str],
    ) -> pd.DataFrame:
        """Extract records and score agreement with the first logical run.

        Parameters
        ----------
        chunk_df : pd.DataFrame
            Input records, kept in their original order with their index.
        text_column : str
            Name of the input text column.
        n_runs : int
            Number of sequential extraction passes, at least two. Each pass
            uses the configured batch size, concurrency and retry limit.
        fields : Sequence[str]
            Non-empty selection of distinct schema fields to score.

        Returns
        -------
        pd.DataFrame
            Input columns followed by the first run's schema fields. For
            each selected field, adds ``<field>__uncertainty`` (one minus the
            fraction of usable comparisons that match),
            ``<field>__usable_comparisons`` (number used), and
            ``<field>__status`` (``ok``, ``reference_failed``,
            ``reference_missing`` or
            ``no_usable_comparisons``). A non-``ok`` status scores 1.0.
            ``failed_runs`` counts exhausted runs, including the first;
            ``row_uncertainty`` is the maximum selected field score.
            Empty input has the same columns and makes no model calls.

        Raises
        ------
        ValueError
            If the text column is missing or ambiguous, the run count or
            fields are invalid, or a diagnostic name collides with an input
            column or schema field.

        Notes
        -----
        Comparisons use exact equality of validated values. Explicit nulls
        are comparable; omitted fields and failed runs are not. Retries
        resolve a logical run rather than add votes. Expect one primary model
        invocation per row per run without caching, plus fallback attempts.
        Agreement measures stability, not correctness. Deterministic settings
        and caching may inflate agreement; provider samples may vary.
        """
        text_series = chunk_df.get(text_column)
        if not isinstance(text_series, pd.Series):
            raise ValueError(
                f"text column {text_column!r} must be present and unique"
            )
        if not isinstance(n_runs, int) or n_runs < 2:
            raise ValueError("n_runs must be an integer of at least 2")
        if isinstance(fields, (str, bytes)) or not isinstance(
            fields, Sequence
        ):
            raise ValueError("fields must be a non-empty sequence of names")
        schema_fields = self.parser.pydantic_object.model_fields
        if not fields or any(
            not isinstance(field, str) or field not in schema_fields
            for field in fields
        ):
            raise ValueError(
                "fields must be a non-empty selection of schema fields"
            )
        if len(set(fields)) != len(fields):
            raise ValueError("fields must not contain duplicates")

        diagnostic_columns = [
            f"{field}__{suffix}"
            for field in fields
            for suffix in ("uncertainty", "usable_comparisons", "status")
        ] + ["failed_runs", "row_uncertainty"]
        if any(
            name in chunk_df.columns or name in schema_fields
            for name in diagnostic_columns
        ):
            raise ValueError(
                "diagnostic columns collide with input or schema columns"
            )

        texts = text_series.tolist()
        runs = (
            [self._process_texts(texts) for _ in range(n_runs)]
            if texts
            else []
        )
        rows = []
        for reference, *comparisons in zip(*runs, strict=True):
            row = {
                field: getattr(reference, field)
                if reference is not None
                else None
                for field in schema_fields
            }
            row_scores = []
            for field in fields:
                score, usable, status = _field_agreement(
                    reference, comparisons, field
                )
                row[f"{field}__uncertainty"] = score
                row[f"{field}__usable_comparisons"] = usable
                row[f"{field}__status"] = status
                row_scores.append(score)
            row["failed_runs"] = sum(
                result is None for result in (reference, *comparisons)
            )
            row["row_uncertainty"] = max(row_scores)
            rows.append(row)

        extracted = pd.DataFrame(
            rows,
            index=chunk_df.index,
            columns=[*schema_fields, *diagnostic_columns],
        )
        return pd.concat([chunk_df, extracted], axis=1)
