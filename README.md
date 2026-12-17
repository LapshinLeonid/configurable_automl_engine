![PyPI - Version](https://img.shields.io/pypi/v/configurable-automl-engine)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/configurable-automl-engine)
![PyPI - License](https://img.shields.io/pypi/l/configurable-automl-engine)
![PyPI - Types](https://img.shields.io/pypi/types/configurable-automl-engine)
[![codecov](https://codecov.io/gh/LapshinLeonid/configurable_automl_engine/branch/main/graph/badge.svg?token=TAUHARATUM)](https://codecov.io/gh/LapshinLeonid/configurable_automl_engine)
[![CI](https://github.com/LapshinLeonid/configurable_automl_engine/actions/workflows/CI.yaml/badge.svg)](https://github.com/LapshinLeonid/configurable_automl_engine/actions/workflows/CI.yaml)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![Socket Badge](https://badge.socket.dev/pypi/package/configurable-automl-engine/0.6.0?artifact_id=tar-gz)](https://socket.dev/pypi/package/configurable-automl-engine/overview/0.6.0/tar-gz)


AutoML Engine is a configuration-driven automated machine learning library for
**tabular regression** in Python. You describe which regressors to try, how to
validate them and how the final model is chosen in a YAML file or a dict; the
engine tunes every algorithm with Optuna, picks a winner, reports an honest
estimate of its quality and saves the trained pipeline.

The library solves **regression only**: the target must be numeric.
Classification is not supported.

# Distributions

The repository ships two independently versioned Python distributions:

* **`configurable-automl-engine`** — the training engine described in this
  README: configuration-driven HPO, model selection, honest evaluation and
  artifact persistence.
* **`configurable-automl-contracts`** — the public data contract: configuration models,
  result DTOs, enumerations, stable error codes, `Protocol` interfaces and the
  JSON Schema. It installs without the engine and without the machine-learning
  stack.

Both distributions are released to public PyPI. A contract release is
published before the engine release that depends on it. The engine declares
`configurable-automl-contracts>=0.3.0,<0.4.0`, so installing the engine also installs a
compatible contract. Existing imports from `configurable_automl_engine` keep
working through re-exports, but new code should import contract symbols from
`automl_contracts`. See the
[contract package guide](https://github.com/LapshinLeonid/configurable_automl_engine/blob/main/configurable-automl-contracts/README.md),
the [contracts package API section](https://github.com/LapshinLeonid/configurable_automl_engine/blob/main/API_REFERENCE.md#contracts-package-configurable-automl-contracts),
the [migration table](https://github.com/LapshinLeonid/configurable_automl_engine/blob/main/API_REFERENCE.md#migration-from-engine-imports)
and the [versioning policy](https://github.com/LapshinLeonid/configurable_automl_engine/blob/main/API_REFERENCE.md#versioning-and-compatibility)
for the inclusion rules, versioning policy and contract-change process.

# Features

* **Configuration-Driven Architecture** — a YAML/dict config validated before
  training starts: unknown keys, unknown hyperparameter names, missing optional
  packages and contradictory settings are errors. See [Configuration reference](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#configuration-reference).
* **Honest Quality Estimate** — the best trial's validation score is optimistic,
  because it was used to pick the winner. Every run also reports
  `holdout_score` on rows reserved before tuning, or `bbc_score` (Bootstrap
  Bias Corrected CV) when no hold-out is reserved.
  See [Training results](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#training-results).
* **Multi-Step Pipelines** — a run is a list of steps (`general.phases`): search
  steps tune hyperparameters, select steps narrow the candidates down to the
  winner. See [How the engine works](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#how-the-engine-works).
* **Sanity Gate** — an optional select strategy that rejects degenerate models
  (constant or step-like predictions, unused features, overfitting) before the
  winner is chosen. See [Sanity Gate](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#sanity-gate-robust-winner-selection).
* **Flexible Validation Strategies** — KFold, Leave-One-Out, Train-Test Split,
  plus an `auto` strategy that picks between them based on dataset size and
  dimensionality. See [`ModelTrainer`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#modeltrainer).
* **Multi-Split (Repeated) Validation** — validation is repeated on several
  deterministic splits (`general.n_repeats`, `general.split_aggregation`). The
  results report the spread of the winner's scores in `score_std` and
  `oof_score_std`. See
  [Validation options](https://github.com/LapshinLeonid/configurable_automl_engine/blob/main/API_REFERENCE.md#general-section) and
  [Training results](https://github.com/LapshinLeonid/configurable_automl_engine/blob/main/API_REFERENCE.md#training-results).
* **Custom Metrics and Scorers** — plug in your own metric function or
  sklearn scorer by import path (`general.custom_metrics`, e.g.
  `path: "my_project.metrics:mape"`) and use it as `comparison_metric` or in
  `additional_metrics`; it is checked at config load and works in the
  processes mode. See "Custom metrics" in `API_REFERENCE.md`.
* **Dynamic Hyperparameter Optimization** — an Optuna wrapper with a built-in
  search space for every algorithm (`{}` is a valid algorithm config).
  See [`optimize`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#optimizealgo_name-x-y-request).
* **Extensible Model Factory** — 18 scikit-learn/XGBoost regressors (17 without
  the optional `xgboost` package); `glm` and `tweedieregressor` are two names
  for the same `TweedieRegressor`. See [Algorithms section](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#algorithms-section).
* **Robust Preprocessing Pipeline** — scaling, missing-value imputation,
  outlier handling (quantile/IQR winsorization), categorical encoding,
  infinite values, date/time columns, per-algorithm
  presets and optional feature selection. See
  [Categorical encoding](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#categorical-encoding) and
  [preprocessing presets](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#adaptive-feature-preprocessing-preprocessing-presets).
* **Parallel Execution Across Algorithms** — algorithms are tuned at the same
  time in threads or processes (`parallel_strategy: "algorithms"`), and the
  finalists of a `sanity_gate` select step are trained on 100% of the data
  through the same pool. A config with a single algorithm does not get faster
  with more workers. With
  `parallel_mode: "processes"` the workers start with `forkserver` (or
  `spawn`) and import the main script again: **guard the script's top-level
  code with `if __name__ == "__main__":`**, or set
  `general.start_method: "fork"`. See
  [`run_parallel`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#run_parallelfunc-args_seq-).
* **Seamless Serialization** — joblib or pickle formats for models, metadata
  and preprocessing artifacts, with a SHA-256 integrity check on load (load
  artifacts only from trusted sources, see the Security section below).
  See [`ModelTrainer`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#modeltrainer).
* **Dynamic Search Space Clipping** — hyperparameter boundaries are adjusted
  based on dataset size (e.g. `n_neighbors` capped at `n_samples - 1`). See
  [Default search spaces](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#algorithms-section).
* **Adaptive Complexity Guard** — tightens the search ranges of trees and
  boosting on small data; disable with `general.complexity_guard`. See
  [Complexity Guard configuration](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#complexity-guard-configuration-complexity_guard).
* **Broken Algorithm Circuit Breaker** — algorithms are disqualified after
  consecutive fatal failures (`MemoryError`, `RuntimeError`, `InvalidDataError`).
* **Early Stopping (Pruning)** — optional Optuna-based pruning of unpromising
  trials. See [Early stopping](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#early-stopping-pruning).
* **Phase/Task Timeouts (process mode only)** — a global timeout for a search
  step (`phase_timeout`) and a per-algorithm timeout (`task_timeout`); with
  `parallel_mode: "threads"` setting either of them is a configuration error.
  See [`run_parallel`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#run_parallelfunc-args_seq-).
* **Signature-Aware Hyperparameter Names** — the names in
  `hyperparameters` are checked against the estimator constructor signature;
  unknown names are rejected so typos do not go unnoticed (except
  `xgboosting`, which accepts arbitrary `**kwargs`).
* ⚠️ **Experimental**: **Target-Aware Oversampling** — random oversampling,
  SMOTE or ADASYN (requires `imbalanced-learn`), applied only to the training
  part of each fold. See [Oversampling section](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#oversampling-section)
* **Object Experiment API** — `AutoMLExperiment` wraps one training run in an
  object: `run()` executes the training and registers the result, then
  `leaderboard()`, `best_model()`, `report()`, `export()` and `explain()`
  serve the facets of the finished run. See
  [`AutoMLExperiment`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#automlexperiment-object-api).
* **Experiment Tracking** — every run is registered as a serializable
  `ExperimentResult` in a thread-safe `ExperimentStore` (optional JSONL
  persist), ranked into a `Leaderboard` and rendered by
  `JSONReporter` / `MarkdownReporter` / `CompositeReporter` (plus the optional
  `MLflowReporter` extra). The experimental `general.ensemble` section adds a
  weighted-average top-K ensemble next to the winner; `export_experiment`
  bundles the model, ensemble and explain artifacts with the run reports into
  a self-contained directory. See
  [`ExperimentStore`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#experimentstore-run-history),
  [`Leaderboard`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#leaderboard--build_leaderboard),
  [`export_experiment`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#export_experiment)
  and [`explain()`](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#explain--interpretability-of-the-best-model).

# ⚠️ Security: load model artifacts only from trusted sources

Saved models are serialized with `pickle` or `joblib`. Deserializing an
artifact — `ModelTrainer.load`, `AutoMLExperiment.best_model`,
`AutoMLExperiment.ensemble_model`, or any other code path that opens a saved
`.pkl`, `.pickle` or `.joblib` file — executes Python code stored in that file.
**Load model artifacts only from trusted sources**: files you produced
yourself, or files received from a party you trust. Never load an artifact
from an untrusted source, because whoever controls its bytes can run arbitrary
code in your process during loading.

Every artifact — a trainer model or an ensemble bundle — is a single
self-contained file with a signature, a JSON header and the payload. The
header records the payload kind, the serialization format, the payload size
and its SHA-256 digest, the artifact format version and the engine and
scikit-learn versions. Loading reads the header first, checks the kind and
the format version, warns about an engine/scikit-learn version mismatch and
verifies the streamed payload digest **before** deserializing anything. A
truncated, modified or foreign file (including a raw pickle without the
container signature) is rejected with a `TrainingError` instead of being
unpickled; the digest detects corruption, it does not make an untrusted file
safe.

An artifact can additionally be **signed** with an HMAC-SHA256 key: pass
`hmac_key` to `ModelTrainer.save`/`load` (or `EnsembleModel.save`/`load`), or
set the `AUTOML_ARTIFACT_HMAC_KEY` environment variable. The signature covers
the header and the payload digest, so a modified header or a replaced payload
is rejected even when the attacker recomputes the header digest; loading a
signed artifact without a key, or an unsigned artifact with a key, is refused
with a distinct message. The key is never written to the artifact or the
configuration. Signing protects against substitution by someone who does
**not** hold the key; it does **not** make an untrusted file safe — for
artifacts received from an untrusted source use a format that does not
execute code on load (e.g. ONNX or skops).

# Dependencies

We recommend using the latest version of Python. AutoML Engine supports Python 3.11 and newer.

The required dependencies (installed automatically):

* NumPy (>=1.26.4)
* SciPy (>=1.11.4)
* Pandas (>=2.2.2)
* PyArrow (>=14.0.0)
* Scikit-learn (>=1.6.0)
* Imbalanced-learn (>=0.13.0)
* Optuna (>=3.1.0)
* Pydantic (>=2.12.5)
* PyYAML (>=6.0)
* Joblib (>=1.3.0)
* `configurable-automl-contracts` (>=0.3.0,<0.4.0) — the public data contract, installed
  automatically from PyPI

## Optional Dependencies

These distributions will not be installed automatically. You can install them using the bracket syntax (e.g., `pip install "configurable-automl-engine[xgboost]"`).

| Extra | Installs | Adds |
|-------|----------|------|
| `xgboost` | `xgboost>=3.1.3` | The `xgboosting` algorithm. Without it a config that enables `xgboosting` is rejected at validation. |
| `logging` | `concurrent-log-handler>=0.9.25` | Process-safe rotating log files (`general.log_to_file`) when several processes write to the same log. Without it the standard `RotatingFileHandler` is used. |
| `mlflow` | `mlflow>=2.0.0` | The `MLflowReporter` tracking adapter: logs the metrics, params, tags and artifacts of a finished run into an MLflow run (see [MLflowReporter](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#mlflowreporter-optional-extra-mlflow)). |
| `shap` | `shap>=0.48.0` | SHAP feature importance of the winner model: `explain(method="shap")` of `AutoMLExperiment` (see [explain()](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#explain--interpretability-of-the-best-model)). |
| `all` | `xgboost` + `logging` + `mlflow` + `shap` | All of the above. |

# Installation

`configurable-automl-engine` and `configurable-automl-contracts` are published on public
PyPI. The engine declares the compatible contract range, so one command
installs both:

```bash
python -m pip install configurable-automl-engine
```

Run `python -m pip check` after the installation to confirm that all
requirements resolve. To use the contract without the engine:

```bash
python -m pip install configurable-automl-contracts
```

See the [contract package guide](https://github.com/LapshinLeonid/configurable_automl_engine/blob/main/configurable-automl-contracts/README.md)
for the package contents, the JSON Schema and the public import paths.

With the optional XGBoost algorithm:

    pip install "configurable-automl-engine[xgboost]"

With all optional extras (`xgboost`, `logging`, `mlflow` and `shap`):

    pip install "configurable-automl-engine[all]"

Testing:

    python -c "import configurable_automl_engine; print('Success!')"

# Quick Start

The example can be run from [example.py](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/example.py). It needs only the basic
installation and takes about a minute on a laptop.

```python
from sklearn.datasets import load_diabetes

import configurable_automl_engine as caml

df = load_diabetes(as_frame=True).frame

config = {
    "general": {
        "comparison_metric": "r2",
        "path_to_model": "diabetes_model.pkl",
    },
    # {} = use the built-in search space of the algorithm
    "algorithms": {
        "ridge": {},
        "random_forest": {},
    },
}

results = caml.train_best_model(config=config, df=df, target="target")

print(f"Winner: {results['algorithm']}")
print(f"Hold-out R2 (honest estimate): {results['holdout_score']:.4f}")
```

What happens here:

* Every setting that is not written has a default: 50 tuning trials per
  algorithm, then the algorithm with the best validation score is the winner
  (see [How the engine works](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md#how-the-engine-works)).
* The dataset has 442 rows, so by default (`holdout_fraction: "auto"`, data
  with at least 100 rows) 20 % of the rows are reserved **before** tuning.
  `holdout_score` is the winner's R² on these untouched rows.
* The saved model in `diabetes_model.pkl` is trained on **all** rows.

📖 For detailed API documentation and configuration file structure, see [API Reference & Configuration Guide](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/API_REFERENCE.md).

# Contributing

Small improvements, fixes, reporting issues, requesting features are always appreciated. Use [GitHub issue tracker](https://github.com/LapshinLeonid/configurable_automl_engine/issues).

If you are considering larger contributions to the source code, please contact the author first.

## Local development

Set up an editable installation with the development dependencies (the `dev`
extra combines `all` and `test`, including `import-linter`). The engine depends
on the local `configurable-automl-contracts` distribution, so install the contract first:

    python -m pip install -e ./configurable-automl-contracts
    python -m pip install -e ".[dev]"

During routine implementation, add and run focused tests for affected components,
format changed Python source files, and run targeted checks as needed. AI agents
follow [AGENTS.md](AGENTS.md) and leave comprehensive validation to CI.

To reproduce the comprehensive checks locally when needed:

```bash
ruff check src/ configurable-automl-contracts/src/
ruff format --check src/ configurable-automl-contracts/src/
mypy src
(cd configurable-automl-contracts && mypy src && lint-imports)
lint-imports
pytest --cov=src
```

Mutation testing is scoped to the critical numerical modules
(`common/bbc_cv.py`, `common/metrics.py`, `common/scorer_primitives.py`,
`hpo/target_domain.py`, `preprocessing/outliers.py`,
`training_engine/robust_winner.py`, `training_engine/sanity_circuits.py`).
The dedicated, behaviour-oriented tests carry the `mutation` pytest marker and
live next to the module tests; the runner gates each module against the kill
rate recorded in
`scripts/mutation_baseline.json` (no lower than the baseline minus two
percentage points). The mutation ratchet is a heavy gate: it runs only on a
release tag (or an explicit manual run), never on an ordinary push.

```bash
python scripts/run_mutation_tests.py --max-children 8
```

Import layers are enforced by import-linter contracts (see
[architecture.md](https://github.com/LapshinLeonid/configurable_automl_engine/blob/v0.6.0/architecture.md)).

### Test markers and platform checks

`pytest` runs with `--strict-markers`, so a marker typo fails the run instead
of silently selecting the wrong tests. Besides the built-in markers and the
`mutation` marker described above, the suite uses:

* `smoke` — the fast functional end-to-end set shared by GitHub Actions and
  SourceCraft. It covers the public API import, configuration creation and
  validation, training and prediction, a basic HPO run, model persistence,
  multiprocessing and contract compatibility. CI selects it with
  `pytest -m smoke`; the GitHub compatibility matrix and the SourceCraft push
  pipeline use the same selection, so both verify the engine the same way.
* `platform_sensitive` — tests that exercise behaviour which differs across
  operating systems (process start methods, shared memory, file locking, path
  handling, logging/rotation, artifact containers and export). They run in the
  full release suite, so a new platform-dependent test in any file is picked
  up automatically.
* `linux_only` — tests that require Linux-only facilities (the `/dev/shm`
  tmpfs, the benchmark gates, or the network tests enabled by
  `AUTOML_RUN_NETWORK_TESTS`). They are excluded from the Windows/macOS
  release runs with `pytest -m "not linux_only"`.
* `slow` — long-running tests, reserved for future long-running test
  selection (`pytest -m slow`).

The platform-sensitive selection and the release checks are wired as follows:

1. CI runs on pushes (branches and release tags) and on explicit manual runs.
   Opening or updating a pull request never triggers a separate run: the pushed
   commit already runs the checks, so a pull request cannot duplicate them.
2. An ordinary push runs the cheap tier only: Ruff lint and format check,
   Mypy, import-linter, the architecture and release-configuration guards, the
   Bandit security scan, and the shared `smoke` set. That matrix is reduced to
   the extreme interpreters (`3.11` and `3.14`) on every declared OS (the
   `versions` job), and the SourceCraft push pipeline runs the same `smoke` set
   so the engine behaviour is verified before a pull request is merged. The
   full suite (including every `platform_sensitive` test), coverage, mutation,
   the statistical regression and the minimum-dependency run are not part of an
   ordinary push.
3. A release tag runs the full 12-combination matrix (every OS crossed with
   Python 3.11–3.14). Linux runs the whole suite (including the `linux_only`
   tests and the network tests), Windows and macOS run the suite with
   `linux_only` excluded, and the release also runs the coverage gate (≥ 90%),
   mutation, the statistical regression, the minimum-dependency and the
   distribution checks.
4. The manual **Platform measurement** workflow
   (`.github/workflows/platform-measurement.yaml`, run from the Actions tab)
   runs the full suite on the combinations the reduced push matrix does not
   cover (Python 3.12/3.13 on every OS). Use it to classify and fix or mark a
   platform failure before the release-tag job is trusted; it is manual only,
   with no scheduled tier.
5. `scripts/check_release_configuration.py` and `tools/contract_boundaries.py`
   read `.github/workflows/CI.yaml` and `.sourcecraft/ci.yaml` and fail when the
   release wiring drifts; they run in the `test`/`contracts` jobs and in
   `pytest tests/contracts`.

If you contribute, please ensure your code:

* At least 90% covered by tests (`fail_under = 90`).
* Has 0 errors when checked by the ruff linter and passes `ruff format --check`.
* Has 0 errors when checked by the mypy static analyzer.
* All docstrings written in English.

# ⚠️ NeuroSlop Warning

This project utilizes Large Language Models (LLMs) to assist in development and maintenance. To ensure transparency regarding the origin of the codebase, please note the following:

* Original Core & Architecture: The fundamental architecture, core logic, and overall project conceptualization are 100% original and authored by the human creator.
* Automated Testing: The test suite is almost entirely LLM-generated. While these tests aim for high coverage and functional verification, they were synthesized based on the provided source code.
* Source Code Generation: Portions of non-critical source code were also LLM-generated. However, all generated code has undergone a manual code review by the author to the full extent of their technical expertise and competence to ensure quality and logic. Additionally, the code is fully compliant with modern development standards, showing no issues or warnings from ruff and mypy, and maintains at least 90% unit test coverage to ensure reliability and correctness.
* Commit History: All commit messages and titles have been generated by an LLM. This ensures a consistent (though automated) narrative of the project's evolution.
* Documentation: The project documentation, including parts of this README and inline comments, is partially LLM-generated. AI was used to expand on technical details and improve readability based on the original technical specifications.

While this project leverages neural synthesis for scaffolding, verification, and non-critical components, users and contributors should be aware that the intellectual core, architectural vision, and primary logic remain entirely human-made. The AI serves as an assistant, while the fundamental value and creative direction are the result of deliberate human engineering.

# Contact

If you'd like to contact the author, you can use Telegram @Lapshin_LA or email leonid.lapshin.a@gmail.com
