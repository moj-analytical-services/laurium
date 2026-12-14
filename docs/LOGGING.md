# Logging Standards

One-line, greppable log events with a stable shape.

General Python style (f-strings, exception handling, no `print()`) lives in
[CODING_STANDARDS.md](CODING_STANDARDS.md); this doc covers logging specifics.

## Logger names

Each module creates one logger at module level, named after the module:

```python
import logging

logger = logging.getLogger(__name__)
```

`__name__` gives names under the package, such as
`laurium.decoder_models.extract`, so callers can filter or silence logging for
a package or a single module. Don't hard-code logger names.

Laurium is a library. It never calls `logging.basicConfig`, adds handlers or
sets levels. The application that uses Laurium configures logging.

## Message format

A message is a short lower-case event name followed by `key=value` pairs, on
one line:

```python
✓  logger.warning(f"extraction retry failed index={i} attempt={n} err={type(exc).__name__}")
✗  logger.warning(f"Attempt {n} failed for text {i}: {exc}. Retrying...")
```

- Build the message with an f-string, as set out in
  [CODING_STANDARDS.md](CODING_STANDARDS.md).
- Use `snake_case` keys and put the exception last as `err=`. Log the
  exception type (`err={type(exc).__name__}`); use `err={exc}` only when the
  exception text can't contain input.
- Values contain no spaces. Quote or omit anything free-form.
- Log identifiers, counts, sizes and indexes. Never log input text, model
  output, prompts, API keys or other credentials: the data Laurium processes
  can be sensitive. An exception message can contain such text, so log its
  type (`err={type(exc).__name__}`) when the source of the exception may
  include input.

## Levels

- `DEBUG`: detail for diagnosing a run, such as batch sizes and chunk offsets.
- `INFO`: normal milestones, such as a chunk starting or finishing.
- `WARNING`: something failed but processing continues, such as a retry after
  a failed item.
- `ERROR`: an item or operation failed and its result is missing or wrong, such
  as an item that failed all retries.
- `logger.exception(...)` inside an `except` block when the traceback is
  useful. It logs at `ERROR`.

Log an exception where it is handled. Code that re-raises immediately leaves
the logging to the higher-level handler, so the same failure isn't logged at
every layer.

## Exceptions

Every `except` block logs or re-raises; see
[CODING_STANDARDS.md](CODING_STANDARDS.md#exception-handling).
