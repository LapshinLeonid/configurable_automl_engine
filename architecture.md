# Architecture

The engine is a pipeline of steps over a few state objects, each with a single
owner:

* `hpo.runner._OptimizeRunner` — one HPO run of one algorithm (`tuner.optimize`);
* `trainer.ModelTrainer` — the training, validation and saving of one model;
* `training_engine.state.PhaseContext` — the state of the phase pipeline,
  owned by `training_engine/component.py`.

Only the owner mutates its state. The computational steps are pure functions:
they read their inputs and return a frozen result — a plan
(`hpo/plans.py`), a trainer state group (`trainer_state.py`) or an outcome
(`SelectOutcome`, `WorkerOutcome`, `TargetDomainOutcome` in
`training_engine/state.py`) — and the owner assigns it in one visible line.
`tests/test_ownership.py` checks the rule statically, and the pure steps have
direct unit tests (inputs unchanged, two calls give equal results). Every
module logs under its own name (`logging.getLogger(__name__)`).

## Import layers

The modules form four layers. Each layer imports only from itself and from
the layers below it — top-level, function-level and `TYPE_CHECKING` imports
alike — and there are no import cycles:

| Layer | Modules |
|---|---|
| 3 — orchestration | `training_engine/` (config schema, phases, selection, artifact saving, `run_parallel`) |
| 2 — engines | `hpo/`, `tuner.py`; `trainer.py`, `trainer_*.py`; `explain.py`. HPO and the trainer modules do not import each other; `tuner.py` is the façade over `hpo` |
| 1 — ML building blocks | `models`, `outliers_presets`, `preprocessing_presets`, `preprocessing`, `oversampling`, `validation`, `feature_selection`, `isotonic`, `experiment` |
| 0 — shared utilities | `common/` (and the generated `_version`) |

`training_engine/config_runtime.py` belongs to layer 3 with the rest of
`training_engine/`; `hpo/fold_eval.py`, `hpo/repeats.py` and
`hpo/trial_stats.py` belong to layer 2 with the rest of `hpo/`. The external
`automl_contracts` package is a dependency, not a layer of this package:
importing it never creates a new layer or an upward import.

The package `__init__` is the public façade on top; it loads
`training_engine.component` (and with it Optuna) only on the first call of
`train_best_model` / `run_training`. The rules are `import-linter` contracts in
`pyproject.toml`, checked in CI by `lint-imports`; package imports inside
functions are not allowed (except the lazy `train_best_model` / `run_training`
proxies in `training_engine/__init__.py`). If a lower module needs something
from above, move that thing down.

Inside the `preprocessing` package the import direction is:
`builder -> features -> columns`, `encoders -> columns` and
`builder -> encoders -> columns`; `outliers` must not import any other
preprocessing module (it is a pure, self-contained transformer; its classes
are pickled inside saved models, so its module path is part of the artifact
format and the module must stay where it is).

The numerical pipeline assembled by `build_preprocessor` is
`[Winsorizer] -> SimpleImputer -> [scaler]`: the winsorization
(`outliers`, an `OutlierSpec` from `outliers_presets`) comes strictly before
the imputer, so the imputed value is not biased by the extreme values and the
missing-value indicator columns are not clipped. The preset that decides
whether the winsorization step exists, which imputation strategy and which
scaler are used, is resolved once per algorithm by
`resolve_preprocessing_preset` (`preprocessing_presets`) with the precedence
"class preset < run-level `general.preprocessing` < per-algorithm override",
and the same resolution is shared by the HPO trial pipeline and the final
trainer.

The step order shared by the HPO trial pipeline
(`hpo/trial_pipeline.py::assemble_estimator`) and the final `ModelTrainer`
pipeline is
`preprocessor → [isotonic_selector] → [feature_selector] → [sampler] →
model`, where for a non-`none` target transformation
(`HpoRequest.target_transform` / `general.target_transform`) the last
`model` step is the regressor wrapped into a `TransformedTargetRegressor`
(`wrap_with_target_transform`): the HPO trials, the final trainer and the
hold-out trainer all fit on the transformed `y`, so the selected
hyperparameters match the returned model. The target-domain guard of the
GLM algorithms (`hpo/target_domain.py`, applied once before the first HPO
phase) is checked against the transformed target when a concrete
transformation is configured; a domain violation of the transformation
itself fails once before the first trial (`validate_target_for_transform`).

The `auto` mode of the target transform has two decision points, by the
estimation design: with a reserved outer hold-out the concrete method is
decided once in `prepare_dataset` on the train part of the split (every
stage sees the resolved method); without a hold-out the `auto` placeholder
reaches the trainers and every CV fold (and the final full fit) resolves
its own method from its own `y_train` via `AutoTargetTransformer`
(`preprocessing/target_transform.py`) — the validation-fold target values
never influence the transformation the folds are scored with (a leak the
BBC-CV estimate would be especially exposed to).

## Artifact container

Every saved model — a `ModelTrainer` (`ModelTrainer.save`) or an
`EnsembleModel` (`EnsembleModel.save`) — is a single self-contained file
written by `common/artifact_container.py`. The layout is fixed:

```
0   : 8 bytes   — container signature and version, b"AUTOMLA\x01"
8   : uint32    — header length (big-endian), at most 64 KiB
12  : header    — canonical UTF-8 JSON (sorted keys, no spaces)
... : payload   — a pickle or joblib stream
```

The header fields are `kind` (`trainer` or `ensemble`), `serialization`
(`pickle` or `joblib`), `payload_size`, `payload_sha256`,
`artifact_format_version`, `engine_version`, `sklearn_version` and
`created_at`; a signed artifact also carries an optional `auth` field (see
"Artifact trust model" below). The serialization format is recorded in the
header, so loading never guesses it from the file extension.

`write_container` serializes the payload to a temporary file next to the
target, records its size and digest in the header, writes signature + header
+ payload to a second temporary file and `os.replace`s it over the target, so
a failure never leaves a partial artifact or damages a previously saved one.

`load_container` reads in a fixed order: signature, header, `kind` and
`artifact_format_version` check, an engine / scikit-learn `major.minor`
mismatch warning, a streamed SHA-256 digest check of the payload, and only
then deserialization from the start of the payload. `verify_container` runs
the same checks without deserializing; `experiment/export.py` calls it on a
source artifact before copying it into a bundle (a damaged source raises
`ExportError` and leaves the previous bundle untouched).

`artifact_container.py` is the only module in `src/` that calls
`pickle.load/loads/dump/dumps` or `joblib.load/dump`; a static test
(`tests/test_artifact_container.py`) enforces this. Old artifacts without the
container signature (including raw pickles) are refused with a "save the
model again" error: the container is the only accepted on-disk format, so a
payload paired with a `<name>.sha256` sidecar is not a loadable artifact.

## Artifact trust model

The container SHA-256 digest detects **corruption** (a truncated or flipped
payload), but a party who can replace the file can recompute the header
digest, and the header fields (`kind`, versions) are not covered by the
payload digest at all. An artifact can therefore be **signed** so that a key
holder detects substitution.

When a signing key is available, `write_container` adds an `auth` field to
the header:

```
"auth": {"alg": "hmac-sha256", "tag": "<hex>"}
```

The tag is `HMAC-SHA256(key, canonical_header_without_auth || payload_sha256)`
— it covers every other header field (kind, serialization, payload size and
digest, artifact format version, engine and scikit-learn versions) and the
payload digest, so it authenticates the header and, through the digest, the
payload. The key is a `hmac_key: bytes | None` argument of `save`/`load`
(`ModelTrainer`, `EnsembleModel`) and of the container helpers, or the
`AUTOML_ARTIFACT_HMAC_KEY` environment variable (used as UTF-8 bytes) when
the argument is omitted; the key is never written to the artifact, the
configuration or any metadata. The library neither generates nor stores keys.

`load_container` resolves the key and then:

* a signed artifact loaded without a key is refused ("the artifact is signed
  but no signing key was provided");
* an unsigned artifact loaded with a key is refused ("the artifact is not
  signed but a signing key was provided");
* a tag mismatch is refused ("the artifact signature does not match the
  provided key").

The tag is compared with `hmac.compare_digest`. Every check runs on the
header, before the payload is hashed or deserialized. `verify_container`
checks the signature only when an explicit key is passed, so the export can
copy a signed artifact as-is (the copy keeps the signature).

Signing protects against substitution by a party who does **not** hold the
key; it does not make loading a foreign artifact safe. Deserialization still
executes code from a `pickle`/`joblib` stream, so an artifact received from an
untrusted source must not be loaded even when it looks signed — use a format
that does not execute code on load (e.g. ONNX or `skops`) for untrusted
sources.

## Repeated (multi-split) validation

`general.n_repeats` (default `1`) re-draws the resolved validation strategy R
times, and `general.split_aggregation` (`median` by default, `mean` as the
arithmetic average) combines the per-repeat estimates into the single score that
drives the HPO trial value, the finalist ranking and the ensemble selection.
The Sanity Gate keeps its own fixed median aggregation of the per-repeat
values. Repeat `r` uses the deterministic seed `random_state + r` (wrapped
into the scikit-learn seed range; `None` stays non-deterministic), so two runs
with the same `random_state` see identical repeated splits.

Every split of a repeated run is a `RepeatedSplit` — the split tuple
plus a `repeat_index` attribute — so the existing unpacking and the OOF
channel keep working. Each repeat produces its own OOF vector and its own
estimate: the trainer combines the per-repeat values by
`split_aggregation`, and the HPO phase stacks the per-repeat OOF vectors as
separate BBC-CV configurations instead of mixing rows from different splits.
A non-finite repeat is penalized with `HPO_WORST_SCORE` (or excluded from the
trainer aggregate) with a WARNING while the remaining repeats still carry the
evidence; the trial fails only when every repeat failed.

With `n_repeats = 1` the behavior is exactly the single split. The
`loo` strategy has deterministic folds, so any `n_repeats > 1` is ignored with
a WARNING — the same applies when `auto` resolves to `loo`. Every repeat
multiplies the validation cost, so the contract `check_multi_split` rule
(re-exported by `training_engine/config/general_rules.py`) rejects a
prohibitive budget at config validation: it sums `n_trials` over the
`all_algorithms`/`refine` phases and multiplies by `n_repeats` and by
`n_folds` for the fold-based strategies (`k_fold`, `auto`), while a hold-out
repeat counts as one split.

## CI policy

Every check is event-driven: GitHub Actions workflows and SourceCraft pipelines
run on `push` (branches and release tags) and on explicit manual runs only.
There are no `pull_request`, scheduled, nightly or otherwise periodic runs — a
pushed commit already runs the checks, so opening or updating a pull request
must not duplicate them.

The checks are split by cost. An ordinary push runs the cheap tier: Ruff,
Mypy, import-linter, the architecture and release-configuration guards, the
security scan and the shared `smoke` functional set on the extreme
interpreters (`3.11` and `3.14`) across every declared OS. The SourceCraft push
pipeline runs the same `smoke` selection, so the engine behaviour is verified
before a pull request is merged. The heavy tier — the full platform matrix
(every OS crossed with Python 3.11–3.14, including every `platform_sensitive`
test), the 90% coverage gate, mutation, the statistical regression, the
minimum-dependency run and the distribution checks — runs only for a release
tag. Publication to PyPI waits for a green CI run of the released tag itself,
not of an arbitrary run for the same commit.

# Project Structure

```
├── benchmarks                              # Quality benchmarks of Sanity Gate, Complexity Guard, oversampling
├── scripts
│   └── compare_with_base.py                # Differential behavior check against the base commit (optional CI workflow: manual run or the `compare-with-base` PR label)
├── src                                     # Project source code root
│   └── configurable_automl_engine          # Main AutoML engine package
│       ├── common                          # Layer 0: shared utilities (imports nothing above common)
│       │   ├── bbc_cv.py                   # BBC-CV: bootstrap bias-corrected estimate of the selection procedure (split out of common.metrics; common.metrics re-exports the public names so the documented import path keeps working)
│       │   ├── custom_metrics.py           # CustomMetricSpec: user metrics/scorers by dotted path, scorer cache, process-local registry
│       │   ├── datetime_features.py        # Datetime/timedelta input columns: the datetime policy, expansion at fit and predict time
│       │   ├── definitions.py              # Constants, enums and literals (validation, encoding, serialization)
│       │   ├── dependency_utils.py         # Optional library and dependency checks
│       │   ├── errors.py                   # TrainingError
│       │   ├── log_setup.py                # Centralized logging setup (setup_logging)
│       │   ├── metrics.py                  # Evaluation metrics (built-in and registered custom), BBC-CV estimate
│       │   ├── artifact_container.py       # Self-contained artifact container (signature + JSON header + payload): the single place that pickles/unpickles artifacts
│       │   ├── settings.py                 # Setting groups shared by HPO and the trainer (encoding, oversampling, input policies)
│       │   ├── shared_frame.py             # SharedDataFrame: a DataFrame passed between processes through shared memory
│       │   ├── sklearn_compat.py           # Stable adapter over the private scikit-learn details (scorer_raw_parts, scorer_sign, check_feature_names): the only place in the package that names the private attributes
│       │   └── validation_utils.py         # Validation strategy choice, target checks, validate_features, effective train size
│       ├── hpo                             # Layer 2: hyperparameter optimization engine behind tuner.optimize
│       │   ├── complexity_guard.py         # Adaptive tightening of tree/boosting search spaces on small data
│       │   ├── complexity_rules.py         # The complexity guard rules (Rule, _rule_* functions, rule tables)
│       │   ├── default_spaces.py           # Default search spaces, clipping, and constraints
│       │   ├── evaluation.py               # Trial scoring (score_trial): hold-out, fold-wise with pruning reports, pooled OOF
│       │   ├── fold_eval.py                # Shared per-fold fit/predict helpers and their failure WARNINGs
│       │   ├── plans.py                    # Frozen plans returned by the pure setup steps (validation, preprocessing, ...)
│       │   ├── pruning.py                  # Early stopping (pruning) plan
│       │   ├── repeats.py                  # Repeat plan: deterministic repeat seeds, per-repeat OOF buffers, failure policy, median/mean aggregation
│       │   ├── request.py                  # HpoRequest: the settings of one HPO run
│       │   ├── runner.py                   # _OptimizeRunner: run loop, circuit breaker, best trial; plan_validation
│       │   ├── search_space.py             # Search space plan, complexity guard, boundary warnings
│       │   ├── target_domain.py            # Target-domain guard for GLMs (Poisson, Gamma, Tweedie)
│       │   ├── trial_pipeline.py           # Preprocessing plan and trial pipeline assembly
│       │   ├── trial_stats.py              # Aggregation of the trial states of the current HPO phase (TrialStats)
│       │   └── types.py                    # Exceptions, OptimizeResult, worst-score constants
│       ├── experiment                      # Layer 1: experiment result model, run history, leaderboard, reporters
│       │   ├── ensemble.py                 # Experimental top-K ensemble core: select_top_k, compute_weights, resolve_metric_direction (the shared public resolver), EnsembleModel (save/load, report section); EnsembleModelError is the module's base error
│       │   ├── export.py                   # export_experiment: the artifact bundle of a run into a directory (atomic two-phase swap, <run_id>_* names; the model AND ensemble artifact copies, the stored explain payload, metadata with the artifact source paths)
│       │   ├── leaderboard.py              # Leaderboard: the algorithm ranking table built from an ExperimentResult
│       │   ├── reporting                   # Reporters: pure consumers of ExperimentResult (no engine, no mlflow imports)
│       │   │   ├── base.py                # Reporter (generic ABC), CompositeReporter (several reporters in one call)
│       │   │   ├── json_reporter.py       # JSONReporter: atomic full-snapshot JSON (model_dump, utf-8, overwrite)
│       │   │   ├── markdown                # Markdown report sections, one module per section
│       │   │   │   ├── common.py          # Shared escaping, score/spread/duration formatting and section helpers
│       │   │   │   ├── config_snapshot.py # Collapsed JSON configuration snapshot
│       │   │   │   ├── ensemble.py        # Experimental top-K ensemble section
│       │   │   │   ├── explanations.py    # Stored explain() payload section
│       │   │   │   ├── failure.py         # Failure message section
│       │   │   │   ├── header.py          # Report title and run metadata
│       │   │   │   ├── leaderboard.py     # Ranked-algorithms table
│       │   │   │   ├── outcome.py         # Outcome, winner and honest scores
│       │   │   │   ├── run_details.py     # Per-algorithm detail sections
│       │   │   │   └── sanity_gate.py     # Sanity Gate sections and their multi-split predicates
│       │   │   ├── markdown_reporter.py   # MarkdownReporter: assembles the section renderers in report order
│       │   │   └── mlflow_reporter.py     # MLflowReporter (optional extra [mlflow]): the only component that knows about MLflow (lazy guarded import)
│       │   ├── result.py                   # ExperimentResult / AlgorithmRun: the central serializable result model (incl. the ensemble section and the stored explain payload)
│       │   └── store.py                    # ExperimentStore: thread-safe run history, JSONL persist, damaged-line skip
│       ├── training_engine                 # Layer 3: orchestration
│       │   ├── artifact.py                 # Trainer assembly, final fit, artifact saving and the result report
│       │   ├── component.py                # Main orchestrator: run_training / train_best_model, the phase loop; applies the step outcomes
│       │   ├── config                      # Config schema: engine re-exports of the contract models, one module per section
│       │   │   ├── algorithms.py          # Contract algorithms / oversampling sections (AlgoCfg, OversamplingCfg); engine keeps the runtime package mapping
│       │   │   ├── complexity_guard.py    # Contract general.complexity_guard (ComplexityGuardCfg)
│       │   │   ├── ensemble.py            # Contract general.ensemble (EnsembleCfg): the experimental top-K ensemble section
│       │   │   ├── general.py             # Contract general section (GeneralCfg, fields only)
│       │   │   ├── general_rules.py       # Contract cross-field rules; engine keeps the environment-dependent checks
│       │   │   ├── phases.py              # Contract pipeline steps (HPOPhaseCfg) and pruning (PruningCfg)
│       │   │   ├── root.py                # Contract Config plus the engine read_config (YAML load and runtime validation)
│       │   │   └── sanity_gate.py         # Contract general.sanity_gate (SanityGateCfg)
│       │   ├── config_parser.py            # Façade: re-exports the config schema (the public import path)
│       │   ├── config_runtime.py           # Runtime validation of a structurally valid config: installed packages, estimator signatures, custom metrics, platform limits
│       │   ├── data_prep.py                # Config loading, X/y preparation, hold-out, validation strategy
│       │   ├── ensemble_step.py            # The experimental top-K ensemble step: runs after the terminal select, never aborts the run; reuses experiment.ensemble.resolve_metric_direction (the single shared direction resolver)
│       │   ├── experiment_facade.py        # AutoMLExperiment: the object facade (run / leaderboard / best_model / ensemble_model / report / export / explain); explain() stores its JSON-safe payload on the run result (the last call wins)
│       │   ├── finalists.py                # Winner selection, finalists pool, training of the finalists
│       │   ├── hpo_phases.py               # HPO phase execution: the HPO request and the workers
│       │   ├── parallel_deadlines.py       # run_parallel: pure deadline policy (task timeout, queue budget)
│       │   ├── parallel_executor.py        # run_parallel: ProcessPoolExecutor adapter (forced shutdown, exit codes)
│       │   ├── parallel_logging.py         # run_parallel: forwards the workers' log records to the parent
│       │   ├── parallel_outcome.py         # run_parallel: TaskOutcome, the result of one task
│       │   ├── parallel_supervisor.py      # run_parallel: process-pool supervisor (timeout and crash restarts)
│       │   ├── parallel_transport.py       # run_parallel: shared memory / disk cache / pickle payload transport
│       │   ├── parallel_worker.py          # run_parallel: worker side (start signal, argument restore)
│       │   ├── robust_winner.py            # Robust winner: Sanity Gate audit of the finalists, fallback ranking
│       │   ├── run_result.py               # build_experiment_result: assembly of the ExperimentResult model
│       │   ├── training_run.py             # TrainingRun: the caller-owned outcome of run_training (summary / experiment / error)
│       │   ├── sanity_circuits.py          # Sanity Gate circuits A–D (diversity, unique, dead features, gap)
│       │   ├── sanity_gate.py              # ModelSanityGate: settings, check(), audit logging
│       │   ├── sanity_repeats.py           # Median aggregation of circuits A/B over repeated OOF vectors
│       │   ├── sanity_result.py            # SanityCheckResult, severity, input checks
│       │   ├── select_steps.py             # Select steps: cv_best and sanity_gate strategies (return a SelectOutcome)
│       │   ├── state.py                    # Shared pipeline dataclasses (PhaseResult, PhaseContext, step outcomes, ...)
│       │   └── thread_pool.py              # run_parallel / run_parallel_outcomes: threads runner, fallback policy
│       ├── feature_selection.py            # Layer 1: optional feature selection step and its config (FeatureSelectionCfg)
│       ├── isotonic.py                     # Layer 1: IsotonicDataTransformer, the isotonic regression data adapter
│       ├── models.py                       # Layer 1: model factory, hyperparameter cleaning
│       ├── oversampling                    # Layer 1: experimental target-aware oversampling
│       │   ├── columns.py                  # Categorical/indicator columns, Gaussian noise, dtype restoration
│       │   ├── experimental.py             # Experimental status flag and its warn-once WARNING
│       │   ├── sampler.py                  # DataOversampler and oversample()
│       │   ├── smoter.py                   # SMOTER-style generator for a regression target
│       │   └── targets.py                  # Binning of a regression target, sampling strategy, decoding
│       ├── preprocessing                   # Layer 1: feature preprocessing: winsorization (outliers), imputation, scaling, encoding
│       │   ├── builder.py                  # build_preprocessor: the single preprocessor entry point ([Winsorizer] -> SimpleImputer -> [scaler] for numeric columns)
│       │   ├── columns.py                  # ColumnNameSelector: column selection by name
│       │   ├── encoders.py                 # Target / frequency / hashing / split categorical encoders
│       │   ├── features.py                 # Feature type detection, uninformative columns, feature count estimate
│       │   ├── outliers.py                 # Winsorizer: standalone winsorization transformer (must not import the other preprocessing modules; its classes are pickled inside saved models, so the module path is part of the artifact format)
│       │   ├── quantile.py                 # _FoldSafeQuantileTransformer: QuantileTransformer with fold-size-aware n_quantiles clipping
│       │   └── target_transform.py         # TargetTransformer (log1p / boxcox / yeo-johnson), AutoTargetTransformer (fold-local 'auto'), wrap_with_target_transform, the 'auto' resolution from the target skewness
│       ├── outliers_presets.py             # Layer 1: OutlierSpec specs (none / quantile / iqr), re-exported by preprocessing_presets (a sibling, not a member of the preprocessing package: the package __init__ imports the builder which imports preprocessing_presets — a member module would create an import cycle)
│       ├── preprocessing_presets.py        # Layer 1: per-algorithm preprocessing presets (imputation, scaling, outliers; precedence: class preset < general < algorithm)
│       ├── explain.py                      # Layer 2: winner explainability: permutation importance, optional SHAP, Markdown rendering
│       ├── trainer.py                      # Layer 2: ModelTrainer: training, validation and saving of a single model
│       ├── trainer_artifact.py             # Layer 2: saved-artifact metadata and load-time version checks
│       ├── trainer_data.py                 # Layer 2: ModelTrainer input data: X/y, diagnostics, preprocessor, alignment
│       ├── trainer_feature_selection.py    # Layer 2: ModelTrainer feature selection decision and auto-check
│       ├── trainer_params.py               # Layer 2: ModelTrainer constructor argument validation
│       ├── trainer_quick.py                # Layer 2: the logic of the train_model() facade
│       ├── trainer_scoring.py              # Layer 2: ModelTrainer validation scoring and the OOF channel
│       ├── trainer_state.py                # Layer 2: ModelTrainer state groups (TrainerSettings, ...) and the artifact format version
│       ├── tuner.py                        # Layer 2: public HPO entry point optimize() (façade over hpo)
│       └── validation.py                   # Layer 1: high-level cross-validation strategies
├── tests                                   # Unit and integration test suites
├── AGENTS.md                               # Repository-specific instructions for AI agents
├── API_REFERENCE.md                        # User guide and API reference
├── config.schema.json                      # JSON Schema of the config (generated)
├── example.py                              # Quick start example
└── schema_generator.py                     # Generates config.schema.json from the Pydantic models
```
