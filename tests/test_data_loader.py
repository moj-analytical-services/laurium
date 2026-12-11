"""Test SQL data loading functions."""

import tempfile
from pathlib import Path
from typing import Generator

import pandas as pd
import pandasql
import pytest
from pytest_mock.plugin import MockerFixture

from laurium.components.load import data_loader, stream_query


@pytest.fixture
def free_text_df() -> Generator[pd.DataFrame, None, None]:
    """Fixture data frame of free text.

    Yields
    ------
    pandas.DataFrame
        A data frame of free text.
    """
    df = pd.DataFrame(
        {
            "name": ["Alice", "Bob", "Charlie"],
            "free_text": [
                "Alice was helpful today.",
                "Bob was disruptive.",
                "Charlie is concerned about his son's health.",
            ],
        }
    )

    yield df


@pytest.fixture
def query_template() -> Generator[Path, None, None]:
    """Fixture query template file.

    Yields
    ------
    pathlib.Path
        Filepath to the template query file.
    """
    template = """
    SELECT *
    FROM free_text
    ORDER BY name
    LIMIT {{ offset }},{{ chunk_size }}
    """

    with tempfile.TemporaryDirectory() as tempdir:
        template_path = Path(tempdir) / "template.sql"
        with open(template_path, "w") as f:
            f.write(template)

        yield template_path


@pytest.fixture
def mocked_db(mocker: MockerFixture, free_text_df: pd.DataFrame) -> None:
    """Fixture to mock calls to AWS Athena.

    Parameters
    ----------
    mocker : pytest_mock.plugin.MockerFixture
        pytest-mock plugin
    free_text_df : pandas.DataFrame
        The data frame fixture to be queried in the mocked call
    """

    # The rows are stable, but Athena need not scan them in the same order.
    source = free_text_df

    def patched_read_sql(query, **kwargs):
        nonlocal source
        source = source.iloc[::-1]
        return pandasql.sqldf(query, {"free_text": source})

    mocker.patch("pydbtools.read_sql_query", side_effect=patched_read_sql)


def test_data_loader(
    mocked_db: None,
    free_text_df: pd.DataFrame,
    query_template: Path,
) -> None:
    """Test `data_loader`.

    Parameters
    ----------
    mocked_db : None
        A fixture that will mock calls to Athena.
    free_text_df : pd.DataFrame
        The ground truth database to compare with data_loader.
    query_template : Path
        The path to the SQL query template to use.
    """
    loader = data_loader(1, query_template)
    for actual, (_, expected) in zip(
        loader, free_text_df.iterrows(), strict=True
    ):
        pd.testing.assert_series_equal(
            actual.loc[0],  # type: ignore[arg-type]
            expected,
            check_names=False,
        )


@pytest.mark.parametrize(
    "max_chunks,expected", [(None, [4, 1, 3]), (1, [4, 1])]
)
def test_stream_query_reads_one_result(
    mocker, tmp_path, max_chunks, expected
):
    """One query supplies every requested frame without ORDER BY."""
    path = tmp_path / "query.sql"
    path.write_text("SELECT id FROM {{ table }}", encoding="utf-8")
    frames = iter([pd.DataFrame({"id": [4, 1]}), pd.DataFrame({"id": [3]})])
    read = mocker.patch("pydbtools.read_sql_query", return_value=frames)

    result = list(stream_query(2, path, max_chunks, table="notes"))

    assert pd.concat(result)["id"].tolist() == expected
    read.assert_called_once_with(
        "SELECT id FROM notes", ctas_approach=False, chunksize=2
    )


def test_stream_query_zero_chunks_skips_query(mocker, tmp_path):
    """Requesting no frames must not submit an Athena query."""
    read = mocker.patch("pydbtools.read_sql_query")
    assert list(stream_query(2, tmp_path / "query.sql", max_chunks=0)) == []
    read.assert_not_called()
