
# Copilot CLI harness: setup tasks

Remaining work to make the instructions, agents, skills and docs fit Laurium.

## Done

1. Project description and conventions in `.github/copilot-instructions.md`.
2. `docs/ARCHITECTURE.md` written from the code.
3. `tests/` mirrors `src/laurium/`; `docs/TESTING.md` describes the real layout.
4. `docs/LOGGING.md` written (logger names, message format, levels).
5. Formatting and linting standardised on Ruff (`.ruff.toml`, line length 79); Black and isort references removed.
6. Review report template moved to `.github/templates/review-report.md`; the
   `reviewer` agent and `review-changes` skill use it and report in chat.
7. `documentation` skill filled in (doc map, mkdocs generated docs). The
   `mkdocs build` command is unverified: the docs group isn't installed here.
8. Package placeholders in `tests.instructions.md` and `doc.instructions.md`
   replaced with the real layout.
9. `CODING_STANDARDS.md` and the instructions cleaned of another project's
   examples (Viewpoint, `pipeline.toml`, `src.x`), with NumPy docstrings.
10. Agent tools use the documented name `shell` (was `execute`); `reviewer`
    keeps it for read-only git and test commands, limited by its Safety section.
11. Harness committed, one commit per file (nothing pushed).
12. Stray files: `__marimo__/` and `checkpoints/` gitignored; `test.py`,
    `notebooks/prompt_engineering.py` and `prompts/` deliberately left
    untracked and untouched.
13. Trial run of planner, implementer and reviewer on the `BatchExtractor`
    logging change (reviewer: APPROVE). The `extract.py` change and
    `tests/decoder_models/test_extract.py` are not committed yet; open
    findings are below.

## Blockers

6. `scripts/validate_harness.py` is listed in `copilot-instructions.md` but
   does not exist; you are providing it.

## Specification template

7. **Fill in `docs/SPECIFICATION.md`** when the first feature is chosen. It is
   one live spec, overwritten per feature (casing is now consistent). Switch
   to a template plus `docs/specs/<feature>.md` if you want a record per
   feature.

## Repo hygiene

14. **Establish a green baseline.** Install the `encoder` extra
    (`uv sync --extra encoder`) and run `uv run pytest -q`. Without it, the
    encoder tests and `tests/components/test_eval_metrics.py` fail on missing
    `setfit`, `peft`, `torch` and `sklearn`. The coverage gate is 75%.

## Open harness findings from the trial run

- `.github/skills/review-changes/SKILL.md` and the `reviewer` agent assume a
  branch diff against `main`. Add an explicit mode for reviewing only
  uncommitted changes.
- `docs/CODING_STANDARDS.md` and the instruction files need an explicit rule
  for docstrings in tests: Ruff `D103` requires one on every public test
  function, but `docs/TESTING.md` and its example omit them.
- Decide whether the Definition of done's full-suite run is expected during a
  read-only review.
- The `review-changes` skill doesn't say how to grade a gap that was left
  unfixed on purpose.
- The review report template has a blank-line layout that breaks its tables.
- Agents wrote a file via a bash script once, against the edit-tool rule;
  consider reinforcing it in the `implementer` agent.

## Follow-ups from tasks 1 to 11

- Existing code uses `typing.Optional` (`components/load.py`,
  `components/extract_context.py`), which `CODING_STANDARDS.md` forbids.
  Standards are not retroactive; change it only when editing those lines.
- `docs/CODING_STANDARDS.md` still has the generic "Data" and "Abstractions"
  sections from the MoJ guidance; review whether they fit.
- `src/laurium/decoder_models/extract.py::BatchExtractor._process_batch`
  returns a failure result silently when the chain returns a falsy result: the
  batch path substitutes the all-`None` result and the retry loop re-invokes
  without logging. Log it, or decide that a falsy result is an error.
- No tests exist for `encoder_models/transformers/nli.py`,
  `components/generate_pii.py` and parts of `components/utils.py`.
- `tests/decoder_models/test_llm.py` calls real Bedrock or Ollama when
  credentials or a server are present, which breaks the hermetic rule. Mock the
  clients. It also hard-codes an AWS ARN.
- Local `uv` and `ruff` warn that `exclude-newer = "PT72H"` in `pyproject.toml`
  cannot be parsed; check the pinned `uv` version.
- `docs/ARCHITECTURE.md`: confirm the encoder path description, which is
  specific to `genders_dict` in `Preprocessor.df_context_to_dataloader`, and
  that Bedrock uses the default boto3 credential chain.
