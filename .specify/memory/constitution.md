# Laurium Constitution

## Core Principles

### I. Provider-Agnostic LLM Access

- Library code that calls a language model MUST accept a LangChain `BaseChatModel` (or a
  compatible abstraction) rather than a provider-specific client.
- Provider-specific configuration (Ollama, AWS Bedrock, OpenAI-compatible gateways,
  Anthropic) MUST be confined to `laurium.decoder_models.llm` or an equivalent factory;
  extraction, prompting and evaluation modules MUST NOT branch on provider.
- Every user-facing LLM feature MUST be usable with a local model (e.g. Ollama) so that
  sensitive data never has to leave the user's environment.

Rationale: users span local, cloud and MoJ AI Gateway deployments; coupling features to one
provider blocks adoption and forces data to third parties.

### II. Schema-Driven Structured Output

- Every extraction feature MUST define its output as an explicit schema (Python types such
  as `Literal`) and validate LLM responses through a Pydantic model built from that schema.
- The same schema and field descriptions MUST be the single source for both the prompt's
  format instructions and the output parser; they MUST NOT be duplicated by hand.
- Malformed or unparseable LLM output MUST be surfaced explicitly (error, null value or
  flagged row) and MUST NOT be silently coerced into a valid-looking value.

Rationale: Laurium's value is turning free text into trustworthy tabular data for decision
makers; unvalidated output undermines every downstream statistic.

### III. Data Protection & Privacy (NON-NEGOTIABLE)

- Real personal, operational or otherwise sensitive data MUST NOT be committed to the
  repository, including in tests, notebooks, docs or fixtures. Use public datasets or
  synthetic data (e.g. `laurium.components.generate_pii`).
- Secrets (API keys, AWS credentials, gateway tokens) MUST NOT appear in code or history;
  they MUST be read from the environment or standard credential chains.
- Notebook outputs MUST be stripped before commit, and files over 5 MB MUST NOT be added.
- The secret-scanning, output-stripping and large-file pre-commit hooks MUST NOT be
  removed or bypassed.

Rationale: Laurium is built and used within the Ministry of Justice on sensitive text; a
single leak is unrecoverable.

### IV. Tested & Reproducible

- New or changed behaviour in `src/laurium` MUST ship with pytest tests in `tests/`.
- Overall line coverage of `src/` MUST remain at or above the threshold configured in
  `pyproject.toml` (currently 75%); changes MUST NOT lower it.
- Unit tests MUST NOT require network access, cloud credentials or a running model server;
  tests that exercise real providers MUST be skipped automatically when the provider is
  unavailable.
- LLM defaults MUST favour determinism (e.g. `temperature=0.0`), and the dependency set
  MUST be locked via `uv.lock`, with CI installing using `--frozen`.
- The test suite MUST pass on every Python version in the CI matrix.

Rationale: LLM behaviour is inherently variable; the surrounding code must be predictable
and verifiable without external services.

### V. Lean Core, Optional Heavy Dependencies

- The standard install (`laurium`) MUST provide LLM-based extraction without requiring
  deep-learning frameworks (e.g. `torch`, `transformers`, `setfit`).
- Heavy or specialised dependencies MUST live in optional extras (`encoder`, `notebooks`,
  `all`), and core modules MUST NOT import them at module import time.
- Any dependency that cannot be installed through the package manager (e.g. the spaCy
  `en_core_web_sm` model) MUST be documented with explicit install steps in `README.md`.
- New runtime dependencies MUST be justified in the pull request.

Rationale: most users only need decoder-based extraction; keeping the core small reduces
install friction, attack surface and dependency conflicts.

## Engineering Standards

- **Language & tooling**: Python version per `requires-python` in `pyproject.toml`
  (currently >=3.13); dependencies managed with `uv`; package built with `hatchling`.
- **Style**: code MUST pass `ruff check` (rules B, D, E, F, I, N) and `ruff format --check`
  with a 79-character line limit.
- **Public API documentation**: every public module, class and function MUST have a
  NumPy-style docstring and type annotations; the MkDocs API reference is generated from
  these and MUST build without errors.
- **User documentation**: changes to public behaviour, installation steps or supported
  providers MUST update `README.md` and/or `docs/` in the same pull request.
- **Package versioning**: the package follows Semantic Versioning. Breaking public API
  changes require a MAJOR bump (MINOR while pre-1.0), new features a MINOR bump, and fixes a
  PATCH bump. The version in `pyproject.toml` MUST NOT decrease; merging a higher version to
  `main` triggers tagging and PyPI publication.
- **Supply chain**: third-party GitHub Actions and pre-commit hooks MUST be pinned to full
  commit SHAs.

## Development Workflow & Quality Gates

- All changes reach `main` through a pull request that uses the repository PR template,
  links the related issue where one exists, and describes how the change was tested.
- A pull request MUST NOT be merged until CI is green: format check, lint, tests on all
  matrix Python versions, coverage report and SLSA check.
- At least one maintainer review is required for non-automated pull requests; reviewers
  MUST check compliance with this constitution.
- Contributors SHOULD run `pre-commit` locally; CI is the authoritative gate.
- Automated dependency updates (Dependabot) MAY be auto-merged only when all CI checks
  pass.

## Governance

- This constitution supersedes other development practices for Laurium. Where guidance in
  `README.md`, templates or agent instructions conflicts with it, this document wins.
- **Amendments** are made by pull request that edits this file, states the version bump
  and its rationale, and is approved by a maintainer. Dependent Spec Kit templates and
  guidance MUST be reviewed for consistency in the same change.
- **Versioning of this document** follows Semantic Versioning: MAJOR for removing or
  redefining a principle in a backward-incompatible way; MINOR for adding a principle or
  section or materially expanding guidance; PATCH for clarifications and wording fixes.
- **Compliance**: feature plans MUST pass a Constitution Check before design and again
  after design. Any deviation MUST be recorded with justification in the plan's Complexity
  Tracking section and accepted by a reviewer.
- Compliance with this constitution SHOULD be reviewed whenever the CI pipeline, packaging
  or supported providers change.

**Version**: 1.0.0 | **Ratified**: 2026-12-17 | **Last Amended**: 2026-12-17
