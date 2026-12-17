# Configurable AutoML Engine — Project Instructions

## Project Structure

The repository contains two independently versioned Python distributions:

- `src/configurable_automl_engine/` — AutoML engine.
- `configurable-automl-contracts/src/automl_contracts/` — public contracts.
- `tests/` — automated tests; `tests/contracts/` covers contracts and compatibility.
- `scripts/` and `tools/` — development and verification tooling.

The engine implements configuration-driven AutoML for tabular regression.
Classification is outside the current project scope.

Consult relevant sections of `architecture.md`, `API_REFERENCE.md`, and the
contract package README rather than reading these documents in full.

## Environment

- Target Python 3.11+ and preserve all supported Python versions.
- Reuse the existing environment and installed tools.
- Install missing dependencies only when required for implementation or a
  targeted reproduction; static review does not require them. Install the
  local contract package before the engine. Follow both `pyproject.toml` files.
- Do not update dependencies unless the task requires it.

If required development dependencies are missing:

    python -m pip install -e ./configurable-automl-contracts
    python -m pip install -e ".[test]"

Install additional optional extras only when required. Use the environment
provided by the CI runner instead of reinstalling Python or the CLI.

## Architecture

### Import Layers

Preserve the import direction:

    training_engine
        -> hpo / tuner / trainer / explain
        -> ML building blocks
        -> common

- Dependencies must not point upward; HPO and trainer modules must not import
  each other; circular imports are prohibited.
- Keep package imports at module level except for the existing lazy public API
  proxies. Apply the same layer rules to TYPE_CHECKING imports.
- Follow the import-linter contracts in both `pyproject.toml` files.

### State Ownership

Only the designated owner mutates its state:

- `_OptimizeRunner` — `hpo/runner.py`.
- `ModelTrainer` — `trainer.py`.
- `PhaseContext` — `training_engine/component.py`.

New computational steps should be pure functions returning immutable plans,
results, or outcomes. The owner applies the returned state changes.
Use `logging.getLogger(__name__)` for module logging.

### Contract Boundaries

- Keep the contract package independent of the engine and its ML dependencies.
- Public configuration models, structural validation rules, DTOs, enums,
  protocols, and stable error codes belong in the contract package.
- Runtime validation, environment checks, training, preprocessing, HPO and
  engine-only APIs belong in the engine.
- Import contract symbols from `automl_contracts` in new code.
- Preserve documented compatibility re-exports; do not duplicate definitions.

## Public API and Compatibility

- Preserve documented public APIs, configuration semantics, defaults, result
  structures, import paths, and artifact compatibility unless the task
  explicitly requires a change.
- Evaluate compatibility impact and follow independent versioning policies.

For public contract or schema changes:

1. Determine the compatibility impact.
2. Update affected contract definitions.
3. Regenerate the canonical JSON Schema and its compatibility mirror.
4. Update package versions and dependency ranges when required.
5. Update affected API documentation and compatibility tables.
6. Add focused contract and integration regression tests.

Generate schemas using:

    python configurable-automl-contracts/scripts/generate_schema.py
    python schema_generator.py

Do not edit generated schemas manually.

## Machine Learning Correctness

- Prevent data leakage between training, validation, and holdout data.
- Fit data-dependent transformations, feature selection, target transformations,
  and oversampling on training data only.
- Preserve consistent preprocessing between HPO and final training.
- Preserve the distinction between tuning scores and independent estimates
  of model quality (holdout and BBC-CV).
- Preserve metric direction, numerical semantics, and deterministic behavior
  for fixed random seeds.
- Handle non-finite values, invalid inputs, and small datasets according to
  documented behavior. Do not weaken statistical or numerical guarantees.

## Security and Artifacts

- Use the existing artifact container implementation.
- Preserve integrity and authentication checks before deserialization.
- Do not introduce independent pickle or joblib loading paths.
- Never deserialize artifacts from untrusted sources.
- Keep secrets and signing keys out of artifacts, logs, and committed config.

## Code Standards

- Use modern Python 3.11-compatible syntax and type annotations.
- Follow strict Mypy and Ruff configuration, including complexity limits.
  Avoid explicit `Any` outside existing documented exceptions.
- Do not weaken static analysis or architecture checks.
- Avoid unrelated refactoring and unnecessary abstractions or dependencies.
- Use concise English Google-style docstrings for public modules, classes, and
  functions. Use short docstrings for private functions unless semantics
  require more detail (e.g. units, shapes, metric sign, or NaN handling).
- Do not repeat annotated types in docstring parameter descriptions.
- Comments explain rationale, invariants, and non-obvious behavior, not what
  the next line does. Document current behavior, not implementation history.
- Do not include task identifiers, issue references, or workflow details in
  source code comments and docstrings. Document user-facing behavior in
  `API_REFERENCE.md`.

## Testing

- Use Pytest and existing test conventions and fixtures.
- Add focused regression tests for defects and cover positive, negative, and
  boundary cases where applicable.
- Prefer behavior-oriented tests; use small deterministic datasets and
  minimal sufficient optimization budgets. Do not test the wording or
  formatting of Markdown documentation; verify executable behavior,
  schemas, and public contracts instead.
- Preserve regression, mutation, and statistical assertions. Do not weaken
  tests or acceptance thresholds to make CI pass.
- Use existing markers where applicable: `mutation`, `platform_sensitive`,
  `linux_only`, `statistical`, and `slow`.
- Do not modify statistical reference data or mutation baselines without
  an explicit, justified change in expected behavior.

## Developer Local Validation

- Run focused tests for changed components, e.g.
  `python -m pytest tests/test_metrics.py -q`.
- Format modified Python source files with Ruff. Use targeted lint and type
  checks where useful, respecting the checks and scopes defined by CI.
- Use focused architecture or schema checks when changing those boundaries.
- Validate changed CI checks with an appropriate focused command or syntax
  check; do not run unrelated quality gates.
- Do not run the full test suite, full coverage, mutation suite, statistical
  regression suite, benchmarks, or platform matrix during routine development.
  Run expensive checks locally only if explicitly required or necessary to
  reproduce a specific CI failure.

## Code Review

- Review the task requirements, current diff, unresolved previous findings,
  and available CI results for the reviewed revision. Read other code or
  documentation only when needed to assess a concrete risk.
- Prioritize the architecture and contract boundaries, ML correctness,
  numerical and statistical guarantees, compatibility and independent
  package versioning, artifact security, and meaningful regression coverage
  for changed behavior. Apply only the relevant project rules.
- Review generated schema changes and compatibility impact where relevant;
  do not regenerate schemas or modify files during review.
- Do not install packages, run Ruff, Mypy, import-linter, full test suites,
  mutation or statistical suites, coverage, benchmarks, compatibility
  matrices, or builds for routine review. Run only a minimal targeted
  reproduction if necessary to confirm a suspected defect.
- On subsequent rounds, inspect changes since the previous review and
  verify all unresolved findings. Do not repeat unrelated checks.
- Publish each required fix as an individual actionable PR comment requiring
  resolution (SourceCraft `--need-resolution` / `awaiting_resolution`). Keep
  the summary, optional observations, and replies non-blocking; do not
  duplicate required findings in the summary. For a confirmed fix, resolve
  the existing required comment only after verifying it; keep unresolved
  findings open even if their diff location is outdated.
- Publish exactly one concise unanchored summary per round and record the
  review decision. The automatic fix workflow consumes only published
  required unresolved comments, not the agent's terminal output.
- Do not modify repository files during review. Review approval is separate
  from CI status. Report unavailable or pending checks accurately without
  waiting for them.

## CI/CD Quality Gates

SourceCraft and GitHub CI own comprehensive verification: Ruff, strict Mypy,
import-linter, architecture/function-size constraints, full Pytest and 90%
coverage, mutation and statistical regression tests, contract compatibility,
schema reproducibility, distribution builds, platform/dependency checks,
and security checks.

CI runs on pushes (branches and release tags) and explicit manual runs; it is
never triggered by a pull request, so opening or updating a PR does not
duplicate a run. An ordinary push runs only the cheap tier (Ruff, Mypy,
import-linter, the architecture and release-configuration guards, the security
scan and a small smoke/platform selection on Python 3.11 and 3.14 across every
OS). The heavy tier (the full platform matrix, the 90% coverage gate, mutation,
the statistical regression, the minimum-dependency run and the distribution
checks) runs only for a release tag. Engine publication to PyPI requires a
green CI run of the released tag itself.

The exact scopes, thresholds, and execution conditions are defined by
project configuration and CI workflows. Checks are event-driven.
Do not duplicate comprehensive CI validation locally, wait for its completion,
or poll pipeline status. Address CI failures in subsequent fix iterations.
