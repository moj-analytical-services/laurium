"""Loading data from S3 and locally."""

import itertools as it
from copy import deepcopy
from pathlib import Path
from typing import Any, Generator, Iterable, Optional

import pandas as pd
import pydbtools


def data_loader(
    chunk_size: int,
    query_template_path: str | Path,
    max_chunks: Optional[int] = None,
    **template_args: Any,
) -> Generator[pd.DataFrame, None, None]:
    """Generate chunks of free text data.

    Parameters
    ----------
    chunk_size : int
        The number of entries to include in each chunk
    query_template_path: str or pathlib.Path
        The path to the SQL query template to fetch. The SQL query must define
        `offset` and `chunk_size` variables. Each page is a separate
        query. All queries must read the same fixed snapshot and apply the
        same total ordering (including a unique tie-breaker) before slicing.
        Otherwise rows can be omitted or repeated. For an unpaginated SELECT,
        use `stream_query` to read chunks from a single execution.
    max_chunks : int, optional
        The number of chunks to yield. If None, all data will be loaded
        Default is None
    **template_args
        Any additional arguments to be passed to the Jinja templating engine.

    Yields
    ------
    Generator[pd.DataFrame]
        Data frames with free text entries, chunked into chunk_size chunks.
    """
    # Read query template
    with open(query_template_path, encoding="utf-8") as f:
        template = f.read()

    # Loop over records in steps of chunk_size
    if max_chunks is not None:
        # Loop until final chunk
        offsets: Iterable[int] = range(0, chunk_size * max_chunks, chunk_size)
    else:
        # Loop infinitely in steps of chunk_size
        offsets = it.count(step=chunk_size)

    jinja_args = deepcopy(template_args)
    jinja_args["chunk_size"] = chunk_size

    for offset in offsets:
        # Populate query
        jinja_args["offset"] = offset
        sql = pydbtools.render_sql_template(
            template,
            jinja_args=jinja_args,
        )

        # Load results
        # NB ctas_approach=False required because of issues with datetime cols
        # See aws/aws-sdk-pandas#2252
        results = pydbtools.read_sql_query(sql, ctas_approach=False)

        # No results - have passed the final chunk
        if len(results.index) == 0:
            break

        yield results


def stream_query(
    chunk_size: int,
    query_template_path: str | Path,
    max_chunks: int | None = None,
    **template_args: Any,
) -> Generator[pd.DataFrame, None, None]:
    """Yield chunks from one Athena result for an unpaginated SELECT.

    Supply a complete query without offset/chunk_size template variables.
    The service runs it once and divides its result into frames of at most
    chunk_size rows. max_chunks limits frames consumed, not query cost.
    Specify a unique total ORDER BY and pin the source snapshot if separate
    runs must return identical rows in identical order.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if max_chunks is not None and max_chunks < 0:
        raise ValueError("max_chunks must be nonnegative")
    if max_chunks == 0:
        return

    template = Path(query_template_path).read_text(encoding="utf-8")
    sql = pydbtools.render_sql_template(template, jinja_args=template_args)
    frames = pydbtools.read_sql_query(
        sql, ctas_approach=False, chunksize=chunk_size
    )
    for frame in it.islice(frames, max_chunks):
        if not frame.empty:
            yield frame
