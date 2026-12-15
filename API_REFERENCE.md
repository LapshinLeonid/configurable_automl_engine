# User Guide & API Reference

The library solves **tabular regression only**: the target must be numeric.

This document starts with the shortest path to a trained model and then goes
deeper. You do not need to read past [Quick start](#quick-start) and
[How the engine works](#how-the-engine-works) to use the library: every other
setting has a sensible default.

**Contents**

1. [Quick start](#quick-start) — a complete example and the smallest working config.
2. [How the engine works](#how-the-engine-works) — the few terms used throughout this document.
3. [Recipes](#recipes) — copy-paste configs for common tasks.
4. [Configuration reference](#configuration-reference) — every option, grouped by section.
   * [`general`](#general-section) · [Pipeline steps (`phases`)](#pipeline-steps-phases) · [Sanity Gate](#sanity-gate-robust-winner-selection) · [`algorithms`](#algorithms-section) · [`oversampling`](#oversampling-section)
   * Advanced: [early stopping](#early-stopping-pruning) · [additional metrics](#additional-metrics-additional_metrics) · [custom metrics](#custom-metrics-custom_metrics) · [feature selection](#feature-selection-feature_selection) · [complexity guard](#complexity-guard-configuration-complexity_guard) · [preprocessing presets](#adaptive-feature-preprocessing-preprocessing-presets) · [categorical encoding](#categorical-encoding)
5. [Training results](#training-results) — what `train_best_model` returns.
6. [Contracts package (`configurable-automl-contracts`)](#contracts-package-configurable-automl-contracts) — the standalone public contract, its install, JSON Schema and import migration.
7. [Python API](#python-api) — functions and classes.
8. [Migrating older configs](#migrating-older-configs).

The machine-readable schema of the config is [config.schema.json](config.schema.json).
The canonical schema ships with the contract as
`automl_contracts/schemas/config.schema.json`; the root file is its generated
compatibility mirror.
A few cross-field rules cannot be expressed in JSON Schema; they live in
the config modules — the `general` section's in
[config/general_rules.py](src/configurable_automl_engine/training_engine/config/general_rules.py),
the others next to their section
([phases](src/configurable_automl_engine/training_engine/config/phases.py),
[sanity_gate](src/configurable_automl_engine/training_engine/config/sanity_gate.py),
[complexity_guard](src/configurable_automl_engine/training_engine/config/complexity_guard.py),
[algorithms](src/configurable_automl_engine/training_engine/config/algorithms.py),
[root](src/configurable_automl_engine/training_engine/config/root.py)) —
and are listed under "Validation rules" in each section below.

# Quick start

The same example as in the README and [example.py](example.py). It needs only
the basic installation (no optional extras):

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

What this config does:

* `algorithms` — try Ridge and a random forest; `{}` means "use the built-in
  search space".
* `comparison_metric: "r2"` — "best" means the highest R².
* `phases` is omitted, so the default pipeline runs: 50 tuning attempts
  (trials) per algorithm, then the algorithm with the best validation score
  (`cv_best`) is the `winner` (see [How the engine works](#how-the-engine-works)).
* The dataset has 442 rows, so the default `holdout_fraction: "auto"` reserves
  20 % of them before tuning; `holdout_score` is the winner's R² on these rows —
  the number to trust. `score` is optimistic (see [Training results](#training-results)).
* `path_to_model` — the winner is trained on all rows and saved there.

Every setting has a default, so even `general` can be dropped. The smallest
valid config lists only the algorithms:

```yaml
algorithms:
  ridge: {}
  random_forest: {}
```

To add XGBoost, install `pip install "configurable-automl-engine[xgboost]"`
and add `xgboosting: {}`; without the package a config that enables it is
rejected at validation. To tune only selected parameters, see
[Recipes](#recipes) — prefer wide ranges: a narrow one can cut off the optimum.

To use the Sanity Gate or a multi-step search, see [Recipes](#recipes).

# How the engine works

A training run is a short **pipeline** of steps, configured in
`general.phases`. There are two kinds of steps:

* **Search steps** tune hyperparameters with [Optuna](https://optuna.org/).
  Each tuning attempt is called a **trial**: the engine picks hyperparameters,
  trains the model, and measures its validation score.
  * `all_algorithms` — tune every enabled algorithm (`n_trials` attempts each).
  * `refine` — continue tuning only the algorithms that are still in the race,
    starting from their best parameters so far.
* **Select steps** (`action: "select"`) decide which algorithms stay in the race.
  * `strategy` — how candidates are ranked: `cv_best` (by validation score) or
    `sanity_gate` (validation score plus [extra checks](#sanity-gate-robust-winner-selection)
    that reject degenerate models).
  * `output` — what the step keeps: `winner` (one model — this ends the
    pipeline), `top_k` (the best `k`), or `pool` (every candidate close
    enough to the leader).

The pipeline always ends with a select step that keeps a single `winner`.
When `phases` is omitted, the engine uses:

```yaml
phases:
  - {name: "search", action: "all_algorithms", n_trials: 50}
  - {name: "final_select", action: "select", strategy: "cv_best", output: "winner"}
```

Other terms used in this document:

| Term | Meaning |
|------|---------|
| Validation score / CV score | The quality of a trial measured on rows the model was **not** trained on (cross-validation folds or a hold-out part). |
| OOF (out-of-fold) predictions | For every row, the prediction of the fold model that did not see that row. Used for honest quality estimates. |
| `RMSE_oof` | RMSE computed on the OOF predictions. |
| `RMSE_full` | RMSE of a model trained on all rows, measured on the same rows (in-sample). |
| Candidates | The algorithms still in the race at a given step. Search steps tune them, select steps narrow them down. |
| Disqualified algorithm | An algorithm removed from the race: it failed repeatedly during tuning, did not fit the target, or was rejected by the Sanity Gate. Reasons are reported in `result["disqualified_algorithms"]`. |

# Recipes

**More or fewer tuning attempts.** Write the pipeline explicitly and set
`n_trials`:

```yaml
general:
  phases:
    - {action: "all_algorithms", n_trials: 200}
    - {action: "select", strategy: "cv_best", output: "winner"}
```

**Reject degenerate models (recommended for small or noisy data).** Use the
Sanity Gate for the final choice. It double-checks the best candidates and
skips models that predict a near-constant value, ignore most features, or
overfit badly:

```yaml
general:
  phases:
    - {action: "all_algorithms", n_trials: 100}
    - {action: "select", strategy: "sanity_gate", output: "winner"}
```

**Coarse search, then fine-tune the top 3.**

```yaml
general:
  phases:
    - {name: "coarse",  action: "all_algorithms", n_trials: 100}
    - {name: "top3",    action: "select", strategy: "sanity_gate", output: "top_k", k: 3}
    - {name: "fine",    action: "refine", n_trials: 200}
    - {name: "final",   action: "select", strategy: "sanity_gate", output: "winner"}
```

**Search only the parameters you list.** By default your ranges are merged
into the built-in search space. With `limit_hyperparameters: true` only the
listed parameters are tuned; the rest keep the estimator defaults:

```yaml
algorithms:
  random_forest:
    limit_hyperparameters: true
    hyperparameters:
      n_estimators: [50, 300]
      max_depth: [3, 12]
```

**Fixed validation scheme.**

```yaml
general:
  validation_strategy: "k_fold"   # or "train_test_split", "loo", "auto" (default)
  n_folds: 5
```

**Hard time limits.** Timeouts are only supported with process-based
parallelism:

```yaml
general:
  parallel_mode: "processes"
  max_workers: 4
  phase_timeout: 1800    # seconds for a whole search step
  task_timeout: 600      # seconds for one algorithm
```

**A script that uses `parallel_mode: "processes"` must guard its top-level
code.** The worker processes start with `forkserver` (Linux, macOS) or `spawn`
(Windows), and both import the main script again in the worker processes, so
every top-level statement of the script runs a second time. Without the
guard, a script that calls `train_best_model` at the top level makes the
workers start a nested run, which fails ("An attempt has been made to start a
new process before the current process has finished its bootstrapping
phase", see "Safe importing of main module" in the `multiprocessing`
documentation). Other top-level side effects repeat as well: for example,
`logging.basicConfig(filename=..., filemode="w")` truncates the log file in
the middle of the run. Put the code under the guard:

```python
from configurable_automl_engine import train_best_model

def main():
    result = train_best_model("config.yaml", df, target="price")

if __name__ == "__main__":
    main()
```

A script that cannot be changed can set `start_method: "fork"` (POSIX only):
`fork` does not import the script again, but it copies the multi-threaded
parent process, which can deadlock a worker. Jupyter notebooks and the
interactive interpreter need no guard. `threads` mode is not affected.

**An honest final estimate on untouched rows.** By default
(`holdout_fraction: "auto"`) 20 % of the rows are reserved before tuning when
the data has at least 100 rows, and the result contains `holdout_score`. To
reserve a hold-out on smaller data too, or a different share, set it
explicitly; `null` turns it off (the result then has `bbc_score` instead, see
[Training results](#training-results)):

```yaml
general:
  holdout_fraction: 0.3
```

**Extra metrics in the report.**

```yaml
general:
  comparison_metric: "rmse"
  additional_metrics: ["r2", "mae"]
```

**Heavy-tailed numeric features.** Heavy-tailed data (Student-t, log-normal,
financial returns) and data with measurement errors produce extreme values
that distort mean imputation and variance-based scaling. Three complementary
remedies exist; they can be combined:

* **Winsorization** (`outliers`) — clip every value outside the training
  quantiles (`method: quantile`, e.g. the 2nd/98th percentile) or outside
  `Q1 − k·IQR … Q3 + k·IQR` (`method: iqr`). The cheapest and most targeted
  option: choose it when the bulk of the distribution is fine and only a few
  values are suspect (sensor spikes, data-entry errors). The bounds are
  learned from the training data per CV fold, so there is no leakage, and the
  step applies to every algorithm class including trees and isotonic
  regression. See [Composition of a preset](#composition-of-a-preset).
  **On small data prefer `method: iqr`.** When `lower_quantile × rows < 1`
  (with the default 1%/99% — a fold under ~100 rows) the quantile bound falls
  between the minimum and the second smallest value, so every fold clips the
  minimum and the maximum of every column whether they are outliers or not
  (on 14 rows both extremes move by 13% of the gap to their neighbour). The
  `iqr` bounds only clip values that are actually far from the bulk. A
  WARNING is logged once per configuration when the quantile bounds are this
  coarse.
* **`robust` scaling** (`RobustScaler`) — center with the median and scale
  with the IQR instead of the mean and the standard deviation. Choose it for
  scale-sensitive models and GLMs when you want the features centered but do
  not want the extremes to stretch the scale; the outliers themselves are
  still passed through (combine with `outliers` to also bound them).
* **`quantile` scaling** (`QuantileTransformer`) — a non-parametric transform
  that maps the features to a uniform or normal distribution and, in effect,
  flattens the tails completely. The strongest option: choose it when the
  distribution is so heavy-tailed (or so skewed) that neither winsorization
  nor `robust` scaling makes it model-friendly, e.g. for linear or
  distance-based models. On small folds `n_quantiles` is clipped to the fold
  size, so cross-validation stays warning-free. With
  `output_distribution: normal` the training extremes are mapped to
  `±ppf(1 − 0.5/n)` (`n` — the effective number of quantiles; ±1.80 on 14
  rows) rather than to sklearn's ±5.2 clipping bound, so the transform does
  not itself create high-leverage points on small folds. The downside is that the
  transform is non-linear and loses the straightforward interpretation of
  the scaled values.

**Clip errors, not signal.** Winsorization and quantile scaling help when the
extremes are errors in the features (on a linear target with ×50 spikes in X
and 30–220 rows, ridge with `iqr` or `quantile`/`normal` gets a 2–5× lower CV
RMSE than `mean` + `standard`). When the extreme feature values are real and
the target follows them, clipping removes signal and the error grows by orders
of magnitude. Compare against the default preset on a hold-out set before
keeping the override; the engine does not choose between presets for you.

**Trees are insensitive to scaling but not to outliers.** A split-based model
(DecisionTree, RandomForest, ExtraTrees, GradientBoosting, XGBoosting) is
invariant to any monotone feature transform, so `standard`, `robust` and
`quantile` scaling change nothing for it (the engine keeps `none` for the
`trees` class). The split thresholds depend only on the order of the values,
so an extreme value affects only the split that separates that value itself;
winsorization merely prevents the tree from separating the clipped extreme
rows from each other. This is a weak regularization that can help or hurt —
check it on a hold-out set. To try it, set `outliers` in the run-level
`general.preprocessing` block and every algorithm, trees included, receives it.

```yaml
general:
  preprocessing:                 # run-level default for every algorithm
    imputation_strategy: median  # the mean is dragged by the tails
    outliers:
      method: iqr                # clip outside Q1 − 1.5·IQR … Q3 + 1.5·IQR;
      iqr_multiplier: 1.5        # on large data {method: quantile,
                                 # lower_quantile: 0.02, upper_quantile: 0.98}

algorithms:
  ridge:                         # scale-sensitive: transform away the tails;
                                 # median + iqr outliers come from general
    enable: true
    preprocessing:
      scaling:
        type: quantile
        output_distribution: normal
  random_forest:                 # inherits the general block (median +
    enable: true                 # iqr outliers, `none` scaling)
  isotonic_regression:           # univariate preset, untouched
    enable: true
```

# Configuration reference

A config has three top-level sections. Only `algorithms` is required:

* `general` — what to optimize, how to validate, the pipeline, parallelism.
* `algorithms` — which models to try and their search spaces.
* `oversampling` — optional (experimental) data augmentation.

## General section

**Main options**

| Option | Default | Description |
|--------|---------|-------------|
| `comparison_metric` | `"r2"` | Metric that defines the best model. See [allowed values](#allowed-values-for-comparison_metric). |
| `custom_metrics` | `{}` | Your own metrics and scorers, loaded by import path; `comparison_metric` and `additional_metrics` can name them. See [Custom metrics](#custom-metrics-custom_metrics). |
| `phases` | search + `cv_best` winner | The pipeline. See [Pipeline steps](#pipeline-steps-phases). |
| `path_to_model` | `"model.pkl"` | Where the winning model is saved. |
| `serialization_format` | `"pickle"` | `"pickle"` or `"joblib"`. |
| `log_to_file` | `null` | Path of a rotating log file (DEBUG level, 10 MB × 5 files); setting it also adds INFO output to the console. Without it the engine does not configure logging at all: its messages follow your application's logging setup, and with Python's defaults only WARNING and above are shown (call `logging.basicConfig(level=logging.INFO)` to see progress). Optuna prints its own per-trial lines either way. |
| `additional_metrics` | `[]` | Extra metrics reported for the final model; they do not affect the choice. See [Additional metrics](#additional-metrics-additional_metrics). |

**Validation**

| Option | Default | Description |
|--------|---------|-------------|
| `validation_strategy` | `"auto"` | `"train_test_split"`, `"k_fold"`, `"loo"` (leave-one-out) or `"auto"`. `"auto"` picks from the number of rows `N` and features `P`: LOO for `N ≤ 15` (when `N ≥ 2P`), 3–4-fold CV for `16 ≤ N ≤ 50`, 5-fold CV for `200 ≤ N < 50 000` (when `N ≥ 10P`), a single hold-out split for `N ≥ 50 000` (when `N ≥ 5P`), and a k-fold heuristic otherwise. |
| `n_folds` | `5` | Number of folds; used only with `"k_fold"` (ignored with `"auto"`), where it must be ≥ 2. With fewer than `max(4, 2 × n_folds)` rows `k_fold` falls back to a hold-out split. |
| `n_repeats` | `1` | Number of repeats of the validation strategy in the multi-split (repeated) validation mode (≥ 1). `1` — a single split. `R > 1` — the base strategy is re-drawn `R` times with the deterministic seeds `random_state + r` (r = 0..R−1), so the same `random_state` gives identical sets of repeated splits; the per-repeat scores are combined by `split_aggregation`. With `"loo"` (explicit or resolved from `"auto"`) any `R > 1` is ignored with a WARNING (LOO folds are deterministic — repeating them only multiplies the cost). Every repeat multiplies the validation cost of every trial; the budget guard (`sum(n_trials) × n_folds × n_repeats`, WARN above 2000, a config error above 10000) rejects a prohibitive combination at config validation. With `"train_test_split"` and `n_repeats > 1` the repeats draw different hold-out rows, so BBC-CV is skipped for this mode. |
| `split_aggregation` | `"median"` | How the per-repeat scores of the multi-split validation are combined into a single estimate: `"median"` (robust to a "lucky" split on a micro-sample) or `"mean"` (the arithmetic average). Used only when `n_repeats > 1`; in HPO a non-finite (NaN/±inf) repeat score is replaced by the worst-score sentinel with a WARNING and stays in the aggregate — one failed repeat does not fail the whole trial, only when every repeat fails. |
| `holdout_fraction` | `"auto"` | Rows reserved **before** tuning for an honest final estimate (`result["holdout_score"]`): a fraction strictly in `(0, 1)`, `"auto"` or `null`. `"auto"` reserves 20 % when the data has at least 100 rows and nothing on smaller data (a WARNING then says that `score`/`oof_score` are optimistic, and `result["bbc_score"]` is the honest estimate). `null` disables the hold-out. The final model is still trained on all rows. |
| `bbc_n_bootstrap` | `500` | Number of bootstrap resamples of the BBC-CV estimate (≥ 1). More resamples reduce its Monte-Carlo noise at a linear CPU cost. |
| `bbc_time_budget_seconds` | `60` | Wall-clock budget of the BBC-CV bootstrap loop, seconds (≥ 0; `0` — no limit). The deadline is checked between resamples, so the loop can overrun the budget by at most one resample plus the attempts needed to collect the first finite out-of-bag score, and a single scorer call is not interrupted. When the budget is exhausted the estimate uses the resamples completed so far (at least one) and a WARNING is logged. Because the cutoff is wall-clock based, the completed resample count — and therefore `bbc_score` — can differ between runs with the same `random_state` on different hardware or under different load; set `0` when exact repeatability of `bbc_score` matters. |
| `random_state` | `42` | Seed of the data splits, the models and the tuner — the same seed gives the same result. `null` makes the run non-reproducible (a WARNING is logged). Recorded as `result["random_state"]`. Exception: with a non-zero `bbc_time_budget_seconds` the BBC-CV resample count is wall-clock dependent, so `bbc_score` may vary between machines or under different load; set the budget to `0` for an exactly repeatable estimate. |

**Parallelism and time limits**

| Option | Default | Description |
|--------|---------|-------------|
| `max_workers` | CPU count | Maximum number of threads/processes. |
| `parallel_mode` | `"threads"` | `"threads"` or `"processes"`. |
| `parallel_strategy` | `"algorithms"` | What runs in parallel. Currently only `"algorithms"`: different algorithms are tuned at the same time, and the finalists of a `sanity_gate` select step are trained on 100% of the data at the same time through the same thread/process pool. |
| `phase_timeout` | `null` (3600 s) | Time limit of one search step, seconds (≥ 1). **Only with `parallel_mode: "processes"`**, where hung workers are terminated. In `"threads"` mode setting it is a config error: a running Python thread cannot be stopped, so the limit would only throw away finished results. |
| `task_timeout` | `null` (= `phase_timeout`) | Time limit of one algorithm, seconds (≥ 1). Only with `"processes"`, same reason. |
| `start_method` | `null` | How the worker processes start with `"processes"`: `"forkserver"`, `"spawn"` or `"fork"`. `null` — `"forkserver"` where the platform has it (Linux, macOS), otherwise `"spawn"`. With `"forkserver"` and `"spawn"` the main script must guard its top-level code with `if __name__ == "__main__":` (see "A script that uses `parallel_mode: \"processes\"`" above); `"fork"` (POSIX only) does not need the guard but can deadlock a worker of a multi-threaded process. Setting it with `"threads"` is a config error, and so is a method the platform does not have. |

**Data handling**

| Option | Default | Description |
|--------|---------|-------------|
| `categorical_encoding` | `"one_hot"` | `"one_hot"`, `"ordinal"`, `"target"`, `"frequency"` or `"hashing"`. See [Categorical encoding](#categorical-encoding). |
| `high_cardinality_threshold` | `50` | Columns with more distinct values than this use `high_cardinality_encoding` instead. Set both options to `null` to turn this off; they must be set together. |
| `high_cardinality_encoding` | `"frequency"` | Encoding of high-cardinality columns (same values as `categorical_encoding`). |
| `hashing_n_components` | `16` | Columns per categorical feature for `"hashing"` (≥ 1). |
| `target_encoding_smoothing` | `20.0` | Smoothing `m` of `"target"` encoding (≥ 0). |
| `target_encoding_fallback` | `null` | `"target"` encoding value for unseen categories; `null` = mean of the target. |
| `inf_policy` | `"as_missing"` | Infinite values in numeric features: `"as_missing"` turns them into missing values (imputed later) with a WARNING; `"error"` rejects the data. Applied at training and prediction time. |
| `datetime_policy` | `"expand"` | Date/time columns: `"expand"` replaces each column with `year`, `month`, `day`, `dayofweek` (and `hour` when it is not always zero); `"drop"` removes them; `"error"` rejects the data. A WARNING lists the affected columns. |
| `drop_id_like_columns` | `false` | ID-like columns (text columns where ≥ 95 % of values are unique, or unique monotonic integers) are only reported with a WARNING by default; `true` removes them. This is a heuristic: a monotonic counter such as a timestamp may be a useful feature. |
| `target_transform` | `"none"` | Transformation of the target `y` inside the `model` step of the pipeline: `"none"` — no transformation; `"log1p"` — `log(1 + y)` (requires `min(y) > -1`); `"boxcox"` — the Box-Cox power transformation (requires `min(y) > 0`); `"yeo-johnson"` — the Yeo-Johnson power transformation (any real `y`); `"auto"` — the engine decides from the target skewness (see [The `auto` mode](#target-transformation)). Applied identically in the HPO trials, the final trainer and the hold-out trainer, so the hyperparameters are optimized for the model that is actually returned. With a concrete method a domain violation (`min(y)` outside the method's domain) fails ONCE before the first HPO trial, not in every fold. GLM algorithms with a restricted loss domain (`gammaregressor`, `poissonregressor`, `tweedieregressor`/`glm`) are validated by the target-domain guard before HPO — against the TRANSFORMED target with a concrete method, and against the UNTRANSFORMED `y` with `"auto"`: e.g. `gammaregressor` with `"boxcox"` / `"yeo-johnson"` (which can produce non-positive transformed values) may be disqualified with a reason naming the transformation. `predict` returns values in the original scale (the inverse transformation clips to the train range). |
| `target_transform_skew_threshold` | `1.0` | The `\|skew(y)\|` threshold of the `"auto"` mode of `target_transform`: a target whose absolute Fisher skewness exceeds the threshold receives a transformation — `"log1p"` when `min(y) > -1`, otherwise `"yeo-johnson"`; a more symmetric target keeps `"none"`. Must be > 0. |
| `preprocessing` | `null` | Run-level default override of the adaptive feature preprocessing preset, applied to every algorithm and merged per field with its own `preprocessing` block (a field the algorithm block leaves unset is taken from here). Same fields as the per-algorithm block (`imputation_strategy`, `scaling`, `outliers`); fields left unset keep the automatic selection. See [Selection and override rules](#selection-and-override-rules). |

**Advanced blocks** (each has its own section below): `pruning`
([early stopping](#early-stopping-pruning)), `feature_selection`
([feature selection](#feature-selection-feature_selection)), `sanity_gate`
([Sanity Gate settings](#sanity-gate-configuration-sanity_gate)),
`complexity_guard` ([complexity guard](#complexity-guard-configuration-complexity_guard)),
`ensemble` ([experimental ensemble](#experimental-ensemble-generalensemble)).

### Allowed values for `comparison_metric`

* `"nrmse"`
* `"rmse"`
* `"neg_root_mean_squared_error"`
* `"mae"`
* `"mse"`
* `"r2"`
* the name of a [`custom_metrics`](#custom-metrics-custom_metrics) entry.

Names are matched exactly (`"R2"` is an error). An unknown name fails config
validation; the message lists the built-in and the declared custom names.

### Additional metrics (`additional_metrics`)

The optional `general.additional_metrics` parameter is a list of extra quality metrics whose values are computed for the **final trained model** (after the winner is selected) and returned together with the training results.

Rules and behavior:

* **Optional.** If the parameter is absent or empty, no `additional_metrics` key is added to the results.
* **Allowed values** — the same set as for `comparison_metric` (see above), custom metrics included. An unknown metric name fails config validation before training starts (`ValidationError` with the list of supported values).
* **Informational only.** Additional metrics do **not** participate in hyperparameter optimization, model comparison, or winner selection. The winner is determined solely by the main `comparison_metric`.
* **Duplicates.** If the same metric is listed several times, it is computed and returned exactly once (first-occurrence order is kept). Duplicates are removed at config validation time.
* **Overlap with the main metric.** If an additional metric coincides with the main comparison metric (including aliases of the same metric, e.g. `"rmse"` and `"neg_root_mean_squared_error"`), it is excluded from the list — its value is already returned once as `score`. A warning is logged.
* **Post-validation list.** Both rules above are applied at config validation time, so the resulting `general.additional_metrics` (as exposed on the validated config object and forwarded to the final `ModelTrainer`) may differ from the list the user provided: duplicates are removed and the comparison metric (with its aliases) is dropped. Only the metrics present in the final list are computed and returned.
* **Computation.** Each additional metric is evaluated for the final model with the **same validation method as the comparison metric**: on a hold-out split (`train_test_split`) or as the CV estimate (`k_fold`/`loo`) — never on the full training set. The CV estimate is the mean over folds for additive metrics (MAE and similar per-sample means) and the pooled value over the out-of-fold vector for non-additive metrics (RMSE, MSE, R², nRMSE and their `neg_` aliases), matching the `val_score` semantics. Error-type metrics (RMSE, MAE, MSE, NRMSE) are returned as positive natural values, score-type metrics (R²) as-is. Non-finite values (e.g., `inf` from NRMSE on a constant target) are returned as-is and do not affect training completion or artifact saving.
* **Not an honest estimate.** The values come from the same validation folds that were used to choose the winner, not from the reserved hold-out, so they are optimistic in the same way as `score` (see [Training results](#training-results)).
* **Failure tolerance.** If a single additional metric cannot be computed (scorer error), it is skipped with a warning and does not abort training, model selection, or artifact saving.

Example:

```yaml
general:
  comparison_metric: "rmse"
  additional_metrics: ["r2", "mae", "mse"]
```

### Custom metrics (`custom_metrics`)

`general.custom_metrics` declares your own metrics and scorers. Each entry is
keyed by the name that `comparison_metric` and `additional_metrics` use, and
names a Python callable by its **import path**:

```yaml
general:
  custom_metrics:
    mape:
      path: "my_project.metrics:mape"   # required
      greater_is_better: false          # required for kind: metric
      additive: true                    # default false
      kwargs: {eps: 1.0e-6}             # optional
    business_score:
      path: "my_project.metrics:business_scorer"
      kind: "scorer"
  comparison_metric: "mape"
  additional_metrics: ["r2", "business_score"]
```

```python
# my_project/metrics.py
import numpy as np

def mape(y_true, y_pred, eps=1e-6):
    return float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), eps)))

def business_scorer(estimator, X, y):
    return float(...)  # higher is better
```

| Field | Default | Description |
|-------|---------|-------------|
| `path` | required | Import path of the callable: `"package.module:attribute"` (preferred; the part after `:` may be nested, e.g. `"pkg.mod:Class.method"`) or `"package.module.attribute"`. |
| `kind` | `"metric"` | `"metric"` — `fn(y_true, y_pred, **kwargs) -> float`; `"scorer"` — an sklearn scorer `scorer(estimator, X, y) -> float` (a `make_scorer` object or a plain callable). |
| `greater_is_better` | `null` | The natural direction of the returned value: `true` for scores, `false` for errors. **Required** for `kind: "metric"`. A `make_scorer` scorer carries its own direction (an explicit value must agree with it); a plain callable scorer defaults to `true` (the sklearn convention). |
| `additive` | `false` | How the cross-validation estimate is formed. `false` — the metric is computed once over the pooled out-of-fold predictions (always correct; required for RMSE-, R²- or median-like metrics). `true` — the mean of the per-fold values (correct only for per-sample means such as MAE or MAPE). |
| `kwargs` | `{}` | Static keyword arguments passed to the function on every call. Only for `kind: "metric"` and for `make_scorer` scorers (merged into the scorer's own arguments). |

Rules and behavior:

* **Checked before training.** Config validation imports every callable and
  checks it: the path must import, the object must be callable, its signature
  must accept `(y_true, y_pred)` plus `kwargs` (`kind: "metric"`) or
  `(estimator, X, y)` (`kind: "scorer"`), and the direction must be known. A
  failure names the entry (`general.custom_metrics.<name>`) and has one of the
  error types `custom_metric_import_error`, `custom_metric_not_callable`,
  `custom_metric_bad_signature`, `custom_metric_direction_required`,
  `custom_metric_direction_conflict`, `custom_metric_kwargs_unsupported`.
* **Names.** A name must match `^[a-z][a-z0-9_]*$` and must not be a built-in
  metric, an alias (`neg_root_mean_squared_error`), `global_nrmse` or any
  scorer name of `sklearn.metrics.get_scorer` (`custom_metric_invalid_name`,
  `custom_metric_name_collision`). A declared metric that no metric field
  uses is reported with a WARNING.
* **Values.** A `kind: "metric"` function returns the natural value (a
  positive MAPE with `greater_is_better: false`); the report shows it as is.
  For a scorer the value is shown in its natural form as well: a
  `make_scorer(..., greater_is_better=False)` scorer is inverted back to the
  positive error, like the built-in error metrics.
* **Same treatment as the built-in metrics** everywhere: the HPO objective,
  early stopping, the final `val_score` / `oof_score`, `holdout_score`,
  `bbc_score`, the Sanity Gate corridor (`"auto"` follows the declared
  direction), `additional_metrics` and the log lines ("min better" /
  "max better").
* **Plain callable scorers** expose no raw metric function, so the value over
  the pooled out-of-fold vector — and `bbc_score` — cannot be computed for
  them: the per-fold mean is used (a WARNING at config load unless
  `additive: true`), and the report has no `bbc_score` when such a scorer is
  the comparison metric. Use `kind: "metric"` or a `make_scorer` scorer to
  keep the pooled estimate.
* **Errors at run time.** An exception raised by the callable (or a value
  that is not a number) is handled like a failing built-in scorer: the HPO
  fold or trial gets the failure penalty, and an additional metric is skipped
  with a WARNING.
* **`parallel_mode: "processes"`.** Only the declaration crosses the process
  boundary; every worker imports the callable again from `path`. The module
  must therefore be importable in the workers — an installed package or a
  module on `PYTHONPATH`, not a function defined in the main script or in a
  notebook cell.
* **Saved models.** The artifact stores the declarations (see
  `artifact_metadata_["custom_metrics"]`), never the callables: loading a
  model and calling `predict` work where the metric module is not installed.
* **Security.** `path` imports and runs arbitrary code. Do not load configs
  from untrusted sources.

The direct APIs take the same declarations: `HpoRequest(metric="mape",
custom_metrics={...})` (passed to `optimize`) and
`TrainerConfig(metric="mape", custom_metrics={...})` (validated by
`build_trainer_settings` into the `ModelTrainer` settings) accept a mapping
from name to a dict with the fields above or to a `CustomMetricSpec`
(`configurable_automl_engine.CustomMetricSpec`).

### Early stopping (`pruning`)

The optional `pruning` block enables Optuna-based early stopping of unpromising trials during the HPO phase. When enabled, the tuner publishes an intermediate quality score after each natural validation step (e.g., after each cross-validation fold — the cumulative running mean), and the configured pruner may prune a hopeless trial before its full evaluation finishes. Pruned trials are **not** errors: they do not count as fatal failures, do not disqualify the algorithm, and do not stop the optimization. The best model is selected only from fully completed trials using the same metric-maximization rule as without pruning. If all trials are pruned, the standard "no successful trials" scenario applies (no new exceptions).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enable` | `bool` | `false` | Master switch for early stopping. When `false` (default), every trial runs to completion — identical behavior to configurations without this block. |
| `strategy` | `string` | `"median"` | Pruning strategy: `"median"` (Optuna `MedianPruner`) or `"hyperband"` (Optuna `HyperbandPruner`). |
| `min_steps` | `int` | `1` | Minimum number of intermediate steps (e.g., CV folds) before the first pruning decision. For `"median"` it maps to `n_warmup_steps`; for `"hyperband"` it maps to `min_resource`. Must be ≥ 1. |
| `n_startup_trials` | `int` | `5` | Number of completed trials before pruning is enabled (`"median"` only; Optuna `n_startup_trials`). Must be ≥ 1. |
| `reduction_factor` | `int` | `3` | Budget reduction factor between Hyperband rounds (`"hyperband"` only; controls aggressiveness). Must be ≥ 2. |

Example:

```yaml
general:
  validation_strategy: "k_fold"
  n_folds: 5
  pruning:
    enable: true
    strategy: "median"
    min_steps: 2
    n_startup_trials: 5
  phases:
    - name: "search"
      n_trials: 50
      action: "all_algorithms"
    - name: "final_select"
      n_trials: 1
      action: "select"
      strategy: "cv_best"
      output: "winner"
```

Validation rules (rejected at config load with a clear message):

* Unknown `strategy` (anything other than `"median"` / `"hyperband"`).
* Non-positive `min_steps`, `n_startup_trials`, or `reduction_factor < 2`.
* Conflict with validation settings: `pruning.enable: true` + `validation_strategy: "k_fold"` + `min_steps > n_folds` (the pruner would never get enough intermediate steps).

Behavior by validation strategy:

* `k_fold` / `loo` — pruning works on natural per-fold (per-sample) steps.
* `auto` — pruning is applied when `auto` resolves to `k_fold` or `loo`; if it resolves to `train_test_split`, pruning is not applied (see below).
* `train_test_split` (hold-out) — there are no intermediate steps, so the pruner is **not** applied; the configuration is accepted with a warning, and every trial runs to completion. This behavior is safe and documented.

### Feature selection (`feature_selection`)

The optional `general.feature_selection` block adds a feature-selection step
in front of the model. It is off by default.

| Field | Default | Description |
|-------|---------|-------------|
| `mode` | `"disabled"` | `"disabled"` — no selection; `"always"` — every trial and the final model use it; `"auto"` — the tuner decides per trial whether selection helps (the decision is kept in the winner's `params` as `use_feature_selection`). Always off for `isotonic_regression`. |
| `method` | `"importance"` | `"importance"` (tree-based importance), `"percentile"` (F-test), `"mutual_info"` (mutual information) or `"variance"` (drops near-constant features). |
| `percentile` | `50.0` | Percentage of features kept by `"percentile"` / `"mutual_info"`, in `(0, 100]`. |
| `min_features` | `2` | Never keep fewer features than this (≥ 1). |
| `variance_threshold` | `0.0` | Minimum variance for `"variance"` (≥ 0). |
| `n_estimators` | `50` | Trees used by `"importance"` (≥ 10). |

```yaml
general:
  feature_selection:
    mode: "auto"
    method: "mutual_info"
    percentile: 30
```

### Complexity Guard configuration (`complexity_guard`)

The optional `general.complexity_guard` block is an **adaptive complexity
guard** for the search spaces of trees and boosting on small data. It extends
the existing data-dependent clipping layer (`clip_search_space` in
`hpo/default_spaces.py`): on small data the default ranges of
tree/boosting hyperparameters are too wide (e.g. `max_depth` 2–32 on
a 15-row training fold), trials are spent on values that do not change the
model, the TPE surface has flat regions and the search drifts toward overfit
models. The guard tightens the ranges depending on the number of rows (`n` —
the effective training-fold rows) and the feature count.

Two feature counts are used deliberately:

* The size-mode ratio `n / p` uses the **original column count** (a
  categorical column counts as 1, before the one-hot expansion): the
  one-hot expansion must not push large-but-wide data into a smaller size
  mode.
* The rules that depend on the feature count — `max_features` and
  `colsample_bytree` — use **`p` after preprocessing** (what the model
  sees, including one-hot columns and missing-value indicators).

Two independent levels of restrictions (each toggled separately):

* **Level A — lossless clipping** (`lossless: true`): removes values that
  cannot change the model on data of the given size. For example,
  `max_depth=25` on 15 rows is equivalent to `max_depth=6`. Safe. Note: for
  `min_samples_leaf` the level A cap (`≤ floor(n / 2)`) is a *physical*
  bound — larger leaves are unreachable on that sample size — but the
  remaining values below the cap still change the model, so the level is
  "lossless" only in the sense that no reachable leaf size is removed.
* **Level B — regularization** (`regularize: true`): deliberately shifts the
  space toward simpler models on small data. A heuristic. For boosting this
  includes the `n_estimators` budget (see below) — the tree count together
  with `learning_rate` is the main complexity regulator of a boosting
  ensemble.
* **Time-only caps** (`n_estimators` ≤ 300 in the small mode) apply to the
  **bagging** ensembles only (random forest, extra trees) and are marked
  explicitly as "for time", not "for regularization": bagging averages
  independent trees, so more trees only reduce the variance of the ensemble.

The size mode is determined by `n` and the ratio `n / p`, where `p` is the
**original column count** (a categorical column counts as 1, before the
one-hot expansion):

* `"small"`: `n < small_n_threshold` or `n / p < small_np_ratio_threshold`;
* `"medium"`: `n < medium_n_threshold` or `n / p < medium_np_ratio_threshold`
  (and not small);
* `"ordinary"`: everything else — the spaces are not changed.

For example, `n = 4000` rows and 50 original columns (250 one-hot expanded)
give `n / p = 80 >= 20` — the `"ordinary"` mode and unchanged spaces
(with the one-hot expanded column count the ratio would have been
`16 < 20` and the `"medium"` restrictions).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `mode` | `string` | `"apply"` | Operation mode: `"apply"` (default) — restrictions are computed and applied; `"warn"` — computed and logged but NOT applied (the spaces stay unchanged); `"off"` — the guard is disabled. |
| `lossless` | `bool` | `true` | Enable level A (lossless clipping). |
| `regularize` | `bool` | `true` | Enable level B (regularization heuristic). |
| `user_range_policy` | `string` | `"user_wins"` | Policy for an **empty** intersection of a user range (`algo.hyperparameters`) with the guard range: `"user_wins"` (default) — the explicit user range stays and a warning is logged (an explicit setting beats the heuristic); `"engine_wins"` — the guard restriction is applied. |
| `small_n_threshold` | `int` | `50` | Row threshold of the `"small"` mode (≥ 1). |
| `small_np_ratio_threshold` | `float` | `5.0` | Ratio threshold of the `"small"` mode (> 0). `p` is the original column count (a categorical column counts as 1, before one-hot). |
| `medium_n_threshold` | `int` | `300` | Row threshold of the `"medium"` mode (≥ 1). |
| `medium_np_ratio_threshold` | `float` | `20.0` | Ratio threshold of the `"medium"` mode (> 0). `p` is the original column count (a categorical column counts as 1, before one-hot). |
| `size_basis` | `string` | `"rows"` | Basis of `n`: `"rows"` (default) — independent rows; `"groups"` — reserved for group validation (repeats of one group carry less information than independent rows); only `"rows"` is used today. |

Rules of the `"small"` mode (with `n = 15`, `p = 5` as the example):

* **Decision tree / Random forest / Extra trees**
  * `min_samples_leaf`: level A — upper bound ≤ `floor(n / 2)`; level B —
    lower bound 2, upper bound ≤ `floor(n / 4)` (example: 2–3). On `n < 8`
    the range `[2, floor(n / 4)]` is empty and collapses to the lower bound
    2, capped by the physical limit `floor(n / 2)` — the leaf regularization
    does not vanish (it never collapses to `min_samples_leaf = 1`);
  * `max_depth`: level A — ≤ `floor(n / leaf_min) − 1`; level B —
    ≤ `ceil(log2(n / leaf_min))` (example: A gives ≤ 6, B gives 2–3);
  * `max_features` (a fraction): level A — lower bound ≥ `1 / p` (at least one
    feature);
  * `n_estimators` (RF / Extra trees): capped only for time (e.g. the default 50–500 becomes 50–300) —
    bagging averages independent trees, so more trees only reduce variance,
    not a regularization.
* **Gradient boosting / XGBoost**
  * `max_depth`: level A — as for trees; level B — 1–3;
  * `min_samples_leaf` (Gradient boosting): as for trees;
  * `min_child_weight` (XGBoost): level B — lower bound 2–3;
  * `subsample`: level B — lower bound ≥ 0.7;
  * `colsample_bytree`: level A — lower bound ≥ `1 / p`;
  * `reg_lambda` (XGBoost): level B — `[1, 100]` on the log scale;
  * `n_estimators`: level B — the upper bound is derived from the space's
    `learning_rate` upper bound: `cap = 60 / lr_high`. For a boosting ensemble
    the number of trees together with `learning_rate` is the main complexity
    regulator (every tree is fitted on the residual of the previous ones), so
    this is a *regularization* restriction: it is disabled together with
    `regularize`, unlike the RF/Extra trees time-only cap. The cap depends on
    the `learning_rate` upper bound so that the product `n_estimators ×
    learning_rate` never exceeds the budget 60 for any sampled pair — e.g. with
    the default lr range `[0.01, 0.3]` the cap is `60 / 0.3 = 200`, with
    `[0.01, 1.0]` it is `60`, with `[0.01, 0.1]` it is `600`. A strict
    per-trial budget (sampling one parameter conditionally on the other) is not
    supported by the guard's per-parameter rules; the upper-bound derivation
    above is the closest the space mechanism allows. When `learning_rate` is
    absent from the space, the default upper bound 0.3 is assumed.
    `learning_rate` itself is not restricted by the guard.

Rules of the `"medium"` mode — the same but softer:
`min_samples_leaf` lower bound 2; `max_depth` ≤ `ceil(log2(n / leaf_min)) + 2`;
XGBoost `max_depth` ≤ 5. In the `"ordinary"` mode the spaces are unchanged.

Interaction with user ranges (`limit_hyperparameters` + `hyperparameters`):

* In the default mode (`limit_hyperparameters: false`) the user ranges
  override and are merged into `DEFAULT_SPACES`, and the guard applies to the
  merged space.
* With `limit_hyperparameters: true` the search space contains ONLY the
  user-listed parameters: the guard restricts those ranges exactly as below,
  and no default-space parameter (e.g. SVR's adaptive `epsilon`) is added.
* The default spaces adapt automatically. The default XGBoost space
  (`DEFAULT_SPACES['xgboosting']`) includes `min_child_weight` (1–10, float)
  and `reg_lambda` (1e-3–100, log scale), so the level B rules of the guard
  fire on the defaults (both are tightened to `≥ 2` / `[1, 100]` on small
  data) and are reported in the log and the `complexity_guard` report — they
  are not restricted only when the user overrides them with a conflicting
  range and `user_range_policy: "user_wins"` keeps the override.
* A range the user set explicitly is intersected with the guard range; on an
  **empty** intersection the `user_range_policy` decides (by default the user
  range stays and a warning is logged). The strict "engine wins" mode is
  enabled via `user_range_policy: "engine_wins"`.
* The result is never empty: `low <= high`, the int/float type and the log
  scale are preserved; a range collapsed to one value fixes the parameter
  (logged). Integer-like parameters (leaf sizes, depths, tree counts) never
  go below their physical minimum of 1 — on extremely small `n` an empty
  range is fixed at 1, never at 0 (sklearn rejects 0 with
  `InvalidParameterError`; XGBoost silently overrides `max_depth=0`).

Transparency:

* Per (algorithm, phase, parameter) one INFO log record: "was → became" with
  the reason, e.g. `max_depth 2–32 → 2–3: n=15, p=5, mode=small, leaf_min=2`.
* The same records are aggregated into the `train_best_model` report under the
  `complexity_guard` key: `{"parameters": [ ... ]}` — **one record per
  restricted parameter** (the A/B rules of the same parameter are merged, and
  identical records of repeated phases are not duplicated) with `algo`,
  `param`, `before`, `after`, `levels` (the list of applied rule levels, e.g.
  `["A", "B"]` or `["B"]`), `size_mode`, `n`, `p`, `leaf_min`, `reason`,
  `applied`, `conflict`, `fixed`.

Note on `max_features`: the parameter accepts both a float (a fraction of the
features, clamped to `(0, 1]`) and an int (a plain feature count, physical
minimum 1). The guard treats them accordingly — an int user range is never
collapsed to a fixed `1`.

Note on `min_samples_leaf`: sklearn also accepts a float in `(0, 1)` as a
fraction of the sample size. The guard's rules are expressed in absolute rows,
so a fractional range is converted to rows (`value × n`) before a rule applies
and divided by `n` afterwards — a user fraction range stays in `(0, 1]` and is
never widened to a row count (a float `>= 1` is a row count and is treated as
integer-like).

Determinism and parallelism:

* The guard is computed from the same inputs (`n`, `p`, the config) in every
  HPO phase, so the TPE history transfer between phases
  (`_transfer_previous_trials`) stays valid — no `HPOHistoryError`.
* In the subprocesses the restrictions are identical: the inputs are computed
  deterministically and travel with the phase snapshot.

Validation rules (rejected at config load with a clear message):

* Unknown keys — the block has `extra="forbid"` (a typo is a hard error).
* `small_n_threshold` must be `< medium_n_threshold`.
* `small_np_ratio_threshold` must be `< medium_np_ratio_threshold`.
* Thresholds must be positive; `mode` must be one of `off`/`warn`/`apply`;
  `user_range_policy` — one of `user_wins`/`engine_wins`; `size_basis` — one
  of `rows`/`groups`.

Example:

```yaml
general:
  phases: [...]
  complexity_guard:
    mode: "apply"
    lossless: true
    regularize: true
    user_range_policy: "user_wins"
    small_n_threshold: 50
    small_np_ratio_threshold: 5.0
    medium_n_threshold: 300
    medium_np_ratio_threshold: 20.0
    size_basis: "rows"
```

### Experimental ensemble (`general.ensemble`)

> ⚠️ **Experimental**: the section is outside the MVP pipeline and is off by
> default; verify the effect of the ensemble on your own data before relying
> on it. The winner and the winner artifact are NOT affected: the ensemble is
> an additional output next to the terminal selection.

The optional `general.ensemble` block builds a weighted-average ensemble of
the top-K leaderboard models AFTER the terminal select step: the top-K
completed algorithms are retrained on 100 % of the data and their
predictions are averaged with weights derived from the validation scores.
When `general.holdout_fraction` reserves an outer hold-out, the final member
predictors are refit on the train part plus the hold-out, while a separate
train-part fit supplies the OOF vectors of the winner-vs-ensemble comparison
(so the comparison stays aligned to the winner's OOF rows). When enabled, the
run carries the dedicated `ensemble` section in the experiment result
(members, scores, weights, the artifact path of the serialized ensemble — see
[`AutoMLExperiment.ensemble_model`](#automlexperiment-object-api)) and the
ensemble artifact file is written next to the winner model.

| Field | Default | Description |
|-------|---------|-------------|
| `enable` | `false` | Build the ensemble. Off by default. |
| `k` | `3` | The strict maximum ensemble size: the number of top leaderboard members to combine (≥ 1). When `k` exceeds the number of completed algorithms, `min(k, n)` members are used with a WARNING; `k=1` is the valid single-model boundary case. The ensemble never contains more than `k` members. |
| `weight_method` | `"score_weighted"` | How the member weights are derived from the validation scores: `"score_weighted"` — direction-aware conversion (inverse for error metrics like RMSE/MAE, proportional for score metrics like R²); `"equal"` — the uniform weights baseline. |

Selection of the members reuses the documented select-step top-K semantics:
the best `k` candidates of the run's leaderboard in user semantics, ties
broken by the configuration order. `k` is a strict maximum: the ensemble
never contains more than `k` members. The terminal winner is **always** kept
in the ensemble: by construction it is the best user-semantic score (rank 1
of the top-K); if an unexpected snapshot/winner divergence ever drops it, the
lowest-ranked selected member makes room for the winner, which keeps its
score position among the remaining members, so the member order stays the
best-first order of the user-semantic scores (with `k=1` the ensemble is the
winner's single model). The block has `extra="forbid"`: unknown keys are
rejected at config load.

Example:

```yaml
general:
  ensemble:
    enable: true
    k: 3
    weight_method: "score_weighted"
```

A failure of the ensemble step never aborts the run: the reason is logged
and the result simply carries no `ensemble` section.

**Multi-split selection and comparison.** With `general.n_repeats > 1` the
leaderboard score already consumed by the ensemble is the per-repeat
aggregate produced by the HPO scoring with `general.split_aggregation`
(median by default), so the top-K members and their weights are ranked by
the multi-split estimate without a second re-aggregation. When the OOF
prediction vectors of the members and the winner are available, the
`ensemble` section also carries a `comparison` payload: the aggregated RMSE
of the winner and of the weighted ensemble, computed on the same repeats and
the same finite OOF rows (`winner_rmse`, `ensemble_rmse`, `delta_rmse`,
`better`/`winner_better`, `n_repeats`/`n_repeats_used`,
`split_aggregation` and the per-repeat RMSE lists). The Markdown report
renders the same comparison under the members table. With
`general.n_repeats = 1` the member selection and the weights are exactly the
single-split result.

**Artifacts and export.** The serialized ensemble is written next to the
winner artifact (`<model_stem>_ensemble.<ext>`, the same serialization
format as the model); the path is recorded in the `ensemble` section
(`artifact_path`) and read by `AutoMLExperiment.ensemble_model()` — the
single source of truth. `export_experiment` copies the ensemble artifact
into the bundle as `<run_id>_ensemble.<ext>` (byte-exact, the original is
never touched) and records the source path in the metadata
(`ensemble_source_path`); the bundle-internal path lives ONLY in the
metadata — the result snapshot's `artifact_path` is never rewritten, so
after relocating the bundle the ensemble is restored by loading the copy
under the same `run_id` prefix.

**Implementation note.** The direction resolution (the enum / direction
value / metric name → `MetricDirection`) lives in the public
`experiment.ensemble.resolve_metric_direction` and is shared by the
experiment core and the training-engine step — a single implementation,
no semantics drift; the module's own usage errors (an invalid direction,
a foreign or unsupported artifact on load) raise the base
`EnsembleModelError`, the data-validation errors stay `ValueError`.

## Pipeline steps (`phases`)

`general.phases` is a list of steps executed in order (see
[How the engine works](#how-the-engine-works) for the idea). Omit it to use
the default "search all algorithms, keep the best validation score" pipeline.

### Fields of a step

| Field | Applies to | Default | Description |
|-------|-----------|---------|-------------|
| `action` | all | `"all_algorithms"` | `"all_algorithms"`, `"refine"` or `"select"`. |
| `name` | all | `"phase"` | Your label for the step. Used in logs and as the key of the step's report in `result["sanity_gate"]`. |
| `n_trials` | `all_algorithms`, `refine` | `50` | Tuning attempts per algorithm (≥ 1). Ignored by `select`. |
| `strategy` | `select` only (required) | — | `"cv_best"` or `"sanity_gate"`. |
| `output` | `select` only (required) | — | `"winner"`, `"top_k"` or `"pool"`. |
| `k` | `output: "top_k"` only (required) | — | How many candidates to keep (≥ 1). |

### Search steps

* **`all_algorithms`** — runs `n_trials` tuning attempts for every enabled
  algorithm, in parallel across algorithms. All of them become candidates
  for the next step.
* **`refine`** — runs `n_trials` more attempts for **each** current candidate,
  starting from its best parameters so far (they are tried first, so the score
  of a candidate can only stay the same or improve). Refine does not drop
  candidates — it only updates their parameters and scores. If one algorithm
  fails, only that algorithm is dropped; if all of them fail, the step raises
  `RuntimeError` instead of silently keeping the pre-refine parameters.
  `refine` may also be the first step: then it tunes all enabled algorithms
  from scratch.

All search steps evaluate models on the same data splits, so scores are
comparable between steps. Only the tuner's random seed changes from step to
step (`random_state + step number`) so that the first attempts are not repeated.

### Select steps

A select step ranks the current candidates and keeps some of them; the next
steps work only with what it kept.

| | `output: "winner"` | `output: "top_k"` | `output: "pool"` |
|---|---|---|---|
| `strategy: "cv_best"` — rank by validation score | The best candidate (ties: the order of `algorithms` in the config). Ends the pipeline. | The first `k` candidates. | Every candidate close to the leader (see [shortlist](#how-the-sanity-gate-works)), ranked by validation score, without the extra checks. |
| `strategy: "sanity_gate"` — validation score + checks | The best candidate that passes the [checks](#how-the-sanity-gate-works). Ends the pipeline; the model trained during the checks is reused as the final model (when a hold-out is reserved, the winner is retrained on all rows instead). | The first `k` of the ranking: candidates that pass the checks (by `RMSE_oof`), then — only if fewer than `k` pass — the "least bad" rejected ones. | Every candidate that passes the checks (all finalists, "least bad" first, if none pass). |

* Select steps run one after another, never in parallel.
* A select step with nothing to rank raises `RuntimeError`.
* A repeated `sanity_gate` select (for example after `refine`) re-trains its
  candidates from scratch.

### Validation rules

The config is rejected at load time, with a message saying what to change, when:

* the first step is a `select` (there is nothing to rank yet);
* the last step is not a `select` with `output: "winner"`;
* any step follows a `select` with `output: "winner"`;
* `strategy` or `output` is missing on a `select`, or set on a search step;
* `k` is missing for `output: "top_k"`, or set for any other output;
* `action: "refine_winner"` is used (removed — see [Migrating older configs](#migrating-older-configs)).

`k` is not compared with `sanity_gate.top_k_candidates` at load time: if `k`
is larger than the shortlist, you simply get fewer candidates.

### Example

```yaml
general:
  phases:
    - name: "coarse"
      action: "all_algorithms"
      n_trials: 100
    - name: "gate_select"
      action: "select"
      strategy: "sanity_gate"
      output: "top_k"
      k: 3
    - name: "refine"
      action: "refine"
      n_trials: 200
    - name: "gate_final"
      action: "select"
      strategy: "sanity_gate"
      output: "winner"
```

## Sanity Gate: robust winner selection

The best validation score is not always the best model. On small or noisy
data the leader can be a model that predicts almost the same value for every
row, a step function, a model that ignores most features, or a model that
memorized the training data. The Sanity Gate catches these cases. It is used
by select steps with `strategy: "sanity_gate"`; its thresholds are set in the
optional `general.sanity_gate` block.

### How the Sanity Gate works

1. **Shortlist.** Take the candidates whose validation score is close to the
   leader's — within the relative margin `corridor_delta` (15 % by default) —
   and keep at most `top_k_candidates` (3 by default) of them, best first.
2. **Train each finalist once on all rows.** This also produces its OOF
   predictions and `RMSE_oof`; the same trained model is reused for the
   checks and the report. A finalist that fails to train is skipped (the
   reason is logged); if none can be trained, `RuntimeError` is raised.
3. **Run four checks** on each finalist. Letters A–D are the short names used
   in log messages and reports:

   | Check | Switch | What it rejects |
   |-------|--------|-----------------|
   | **A — prediction diversity** | `check_diversity` | Models no better than predicting the mean. By default (`adaptive_diversity: true`) a model fails when its OOF predictions are constant or its `R²_oof < 0`; models with a weak but real signal pass. With `adaptive_diversity: false` it fails when `Var(OOF predictions) / Var(y) < min_prediction_diversity`. |
   | **B — distinct predictions** | `check_unique` | Step-like models that output only a few distinct values: fewer than `max(min_unique_count, min_unique_ratio × N)` distinct OOF predictions. The threshold never exceeds the number of distinct target values, so a perfect model always passes. |
   | **C — unused features** | `check_dead_features` | Models that ignore most inputs: the share of features with a zero coefficient (linear models) or no effect when shuffled (other models) is above `max_dead_feature_ratio`. By default this rejects a model only together with low prediction diversity; otherwise it is a warning. |
   | **D — overfitting** | `check_generalization_gap` | A large gap between out-of-sample and in-sample error: `RMSE_oof / RMSE_full > max_generalization_gap`. By default (`generalization_gap_mode: "warn"`) this is only a warning; `"reject"` makes it a rejection. A perfect in-sample fit (infinite gap) is treated the same way; `RMSE_oof ≈ 0` additionally logs a WARNING about possible target leakage. |

   Checks A and B use the OOF predictions, check D uses both, check C
   inspects the model itself. With `general.n_repeats > 1`, checks A, B and D
   are evaluated per repeat and the reported value is the median of the
   per-repeat values (for D — `RMSE_oof / RMSE_full`); identical repeats keep
   the same verdict at any `R`. Repeats invalidated by the scoring layer
   (non-finite per-repeat `RMSE_oof`) are excluded from the gate, matching the
   ranking aggregate.
4. **Pick the winner**: among the finalists that pass, the one with the lowest
   aggregated `RMSE_oof` (the median or mean per-repeat value, according to
   `general.split_aggregation`). The validation score and `RMSE_full` are not
   used for this ranking.

If **every** finalist is rejected, the run does not fail. The "least bad"
finalist wins — a finalist without any valid OOF repeat ranks after every
finalist that has one, then fewest failed checks, then the least severe ones
(D is the most severe, then A, B, C), then the lowest `RMSE_oof` — and
a WARNING lists all reasons.

Rejected algorithms are also added to `result["disqualified_algorithms"]`,
the same as algorithms that failed during tuning. Warnings never disqualify.

**How "close to the leader" is measured** (`corridor_mode`):

* `"multiplicative"` — within `δ` of the leader's value: for errors
  `score ≤ best × (1 + δ)`, for R²-like metrics `score ≥ best × (1 − δ)`.
* `"additive"` — within `δ` of the score range:
  `|score − best| ≤ δ × (max − min)` over all candidates. Works when scores can
  be zero or negative.
* `"auto"` (default) — multiplicative for error metrics, additive for R²-like
  metrics; also switches to additive when the multiplicative margin would not
  work (error ≈ 0, or a negative best R²). An unknown metric uses the additive
  form with a warning.

Candidates exactly on the boundary are included. Ties keep the order of the
`algorithms` section. The shortlist is never topped up beyond the margin,
except by the optional family rule: with `enforce_family_diversity: true`,
when all finalists belong to one algorithm family (linear, ensembles,
kernel/GPR), the best member of each missing family within a wider margin
(`family_diversity_multiplier × δ`) is added, up to `top_k_candidates`. Only
families from `allowed_families` take part.

### Sanity Gate configuration (`sanity_gate`)

The block only holds thresholds; it does nothing without a select step with
`strategy: "sanity_gate"`. Omitting it (or writing `{}`) uses the defaults.
Unknown keys are rejected, so a typo is an error.

**Shortlist**

| Field | Default | Description |
|-------|---------|-------------|
| `top_k_candidates` | `3` | Maximum number of finalists (≥ 1). Larger than the number of algorithms is fine. |
| `corridor_delta` | `0.15` | Margin `δ` from the leader, strictly between 0 and 1. To keep only the leader, use a tiny value such as `1e-9`. |
| `corridor_mode` | `"auto"` | `"multiplicative"`, `"additive"` or `"auto"`. |
| `enforce_family_diversity` | `false` | Add the best model of each missing algorithm family. |
| `algorithm_families` | `null` | Custom `{algorithm: family}` map for the family rule. |
| `allowed_families` | `null` | Families that may be added (`null` — all). |
| `family_diversity_multiplier` | `1.5` | Wider margin for the family rule (> 0). |

**Check A — prediction diversity**

| Field | Default | Description |
|-------|---------|-------------|
| `check_diversity` | `true` | Enable the check. |
| `adaptive_diversity` | `true` | Compare with the "predict the mean" baseline (see the table above). `false` uses the fixed threshold below. |
| `min_prediction_diversity` | `0.15` | Fixed threshold for `Var(OOF predictions) / Var(y)`, in `(0, 1]`; used only with `adaptive_diversity: false`. High values (such as `1.0` on noisy data) are accepted but reject good models. |

**Check B — distinct predictions**

| Field | Default | Description |
|-------|---------|-------------|
| `check_unique` | `true` | Enable the check. |
| `min_unique_count` | `5` | Minimum number of distinct predictions (≥ 1). |
| `min_unique_ratio` | `0.05` | Minimum share of distinct predictions, in `(0, 1]`. |

**Check C — unused features**

| Field | Default | Description |
|-------|---------|-------------|
| `check_dead_features` | `true` | Enable the check. |
| `max_dead_feature_ratio` | `0.4` | Maximum share of unused features, in `[0, 1]`. |
| `dead_features_require_low_diversity` | `true` | Reject only when there are many unused features **and** prediction diversity is low. |
| `zero_coef_tolerance` | `1e-12` | A linear coefficient with `abs(coef) <=` this value counts as zero (≥ 0). |
| `check_permutation_sensitivity` | `true` | Use the shuffle test for non-linear models. `false` skips it (the coefficient test for linear models remains). |
| `permutation_max_rows` | `5000` | Rows sampled for the shuffle test (≥ 1). |
| `permutation_max_features` | `100` | Maximum number of features shuffled (≥ 1). |
| `permutation_repeats` | `3` | Shuffles per feature (≥ 1). |
| `permutation_seed` | `42` | Seed of the shuffles. |
| `permutation_tolerance` | `1e-3` | Relative change below which a feature counts as unused (≥ 0). |

**Check D — overfitting**

| Field | Default | Description |
|-------|---------|-------------|
| `check_generalization_gap` | `true` | Enable the check. |
| `max_generalization_gap` | `1.5` | Maximum `RMSE_oof / RMSE_full` (≥ 1). A gap exactly equal to the threshold passes. |
| `generalization_gap_mode` | `"warn"` | `"warn"` — a large gap is reported in `soft_warnings` only; `"reject"` — it disqualifies the model. Missing predictions are always a rejection. |

**Time limit**

| Field | Default | Description |
|-------|---------|-------------|
| `audit_time_budget_seconds` | `0` | Total time for the checks, seconds; `0` — no limit. Finalists not checked in time get the reason "audit skipped: budget exceeded" and cannot win. |

**Validation rules** — rejected at load time: unknown keys; the removed
`mode` key (see [Migrating older configs](#migrating-older-configs));
unknown `corridor_mode` or `generalization_gap_mode`; values outside the
ranges listed above.

Example:

```yaml
general:
  phases:
    - {name: "search", action: "all_algorithms", n_trials: 50}
    - {name: "gate_select", action: "select", strategy: "sanity_gate", output: "winner"}
  sanity_gate:
    top_k_candidates: 3
    corridor_delta: 0.15
    max_generalization_gap: 1.5
    generalization_gap_mode: "reject"   # treat strong overfitting as a rejection
algorithms:
  ridge: {}
  random_forest:
    hyperparameters:
      n_estimators: [50, 300]
```

### Low-level `ModelSanityGate` constructor

`from configurable_automl_engine.training_engine.sanity_gate import ModelSanityGate`

The engine builds the gate from the `general.sanity_gate` config block; the
class is also usable directly. Its thresholds are grouped by circuit into four
frozen dataclasses, each validating its own fields on construction:

| Argument | Type | Default | Holds |
|----------|------|---------|-------|
| `diversity` | `DiversityThresholds` | `DiversityThresholds()` | `min_prediction_diversity`, `adaptive_diversity`, `min_unique_count`, `min_unique_ratio` (checks A/B). |
| `dead_features` | `DeadFeatureThresholds` | `DeadFeatureThresholds()` | `max_dead_feature_ratio`, `dead_features_require_low_diversity`, `zero_coef_tolerance` (check C). |
| `generalization_gap` | `GeneralizationGapSettings` | `GeneralizationGapSettings()` | `max_generalization_gap`, `generalization_gap_mode` (check D). |
| `permutation` | `PermutationSettings` | `PermutationSettings()` | `check_permutation_sensitivity`, `permutation_max_rows`, `permutation_max_features`, `permutation_repeats`, `permutation_seed`, `permutation_tolerance` (check C shuffle path). |

The circuit enable flags (`check_diversity`, `check_unique`,
`check_dead_features`, `check_generalization_gap`) and `warn_only` stay flat
keyword arguments. An invalid threshold raises `ValueError` from the dataclass
that owns it.

### Sanity Gate report

Every select step with `strategy: "sanity_gate"` adds a section to
`result["sanity_gate"]`, keyed by the step `name`. Steps with
`strategy: "cv_best"` add nothing, and without any Sanity Gate step the key
is absent.

| Key of `result["sanity_gate"][<step name>]` | Type | Description |
|-----|------|-------------|
| `strategy` | `str` | Always `"sanity_gate"`. |
| `generalization_gap_mode` | `str` | The check D mode used: `"warn"` or `"reject"`. |
| `n_repeats` | `int` | Number of repeats recorded by the trainer; repeats invalidated by the scoring layer stay counted here but are excluded from the metrics. More than one valid repeat is aggregated by the median; exactly one valid repeat uses the single-split path. |
| `split_aggregation` | `str` | How the per-repeat `RMSE_oof` values were combined for the ranking: `"median"` or `"mean"`. |
| `pool` | `list[str]` | Finalists, best first. |
| `audit` | `dict[str, dict]` | Per finalist: `is_valid`, `reasons` (rejections), `soft_warnings`, `diversity_ratio`, `unique_ratio`, `dead_features_count`, `generalization_gap` (`null` when disabled or not computable), `generalization_gap_infinite`, `generalization_gap_mode`, `severity`, `n_repeats`, `n_valid_repeats`. `n_repeats` is the trainer total, while `n_valid_repeats` is the number of valid repeat vectors actually audited (`0` when the audit was skipped or failed). Circuit values are medians only when `n_valid_repeats > 1`; exactly one valid repeat uses the single-split path. |
| `rmse_oof_std` | `dict[str, float]` | Per-finalist standard deviation of the per-repeat `RMSE_oof` values; present only when at least one finalist has a recorded spread (`n_repeats > 1`). |
| `winner_rmse_oof_std` | `float` | Standard deviation of the winner's per-repeat `RMSE_oof`; present only when available. |
| `disqualified` | `dict[str, list[str]]` | Rejected finalists and their reasons (also copied to `result["disqualified_algorithms"]`). Warnings are not listed here. |
| `fallback_used` | `bool` | `true` when every finalist was rejected and the "least bad" one won. |
| `winner_rmse_oof` | `float \| null` | `RMSE_oof` of the winner. |
| `overhead_seconds` | `float` | Time spent on training the finalists and running the checks. |

### Things to know

* **Hold-out validation gives partial OOF predictions.** With
  `train_test_split` only the hold-out rows have OOF predictions, so checks A,
  B and `RMSE_oof` use those rows only. Prefer `k_fold` or `loo` for the most
  reliable checks.
* **Small data.** Check B relies on `min_unique_count` when `N` is small. A
  constant target skips check A (with a warning); check B still applies.
* **Weak signal.** With the default adaptive check A, an honest model with a
  low R² (for example 0.1) is not rejected; a model worse than predicting the
  mean (`R²_oof < 0`) is.
* **Correlated features.** The shuffle test can mark one of two correlated
  features as unused (the model gets the same information from the other).
  That is why check C only warns by default.
* **Cost.** `permutation_max_rows` / `permutation_max_features` bound the
  shuffle test; `check_permutation_sensitivity: false` turns it off.

## Algorithms section

The `algorithms` section is a dictionary where the key is the algorithm name, and the value is a set of configurations for that algorithm.

Supported algorithms:

* `"elasticnet"`
* `"sgdregressor"`
* `"decision_tree"`
* `"random_forest"`
* `"extra_trees"`
* `"gradient_boosting"`
* `"adaboost"`
* `"poissonregressor"`
* `"gammaregressor"`
* `"tweedieregressor"`
* `"gaussian_process_regression"`
* `"isotonic_regression"`
* `"nearest_neighbors_regression"`
* `"svr"`
* `"ardregression"`
* `"glm"` (the same `TweedieRegressor` as `"tweedieregressor"`)
* `"ridge"`
* `"lasso"`
* `"xgboosting"`

Algorithms are referred to only by these exact names, both in the config and in the Python API (`create_model`, `optimize`, `ModelTrainer`, where names are case-insensitive). Short aliases such as `rf`, `knn` or `xgboost` are not supported: in the config they are rejected as unknown keys, in the Python API with `ValueError`.

`xgboosting` needs the optional package: `pip install "configurable-automl-engine[xgboost]"`. A config that enables it without the package is rejected at validation.

At least one algorithm must be enabled; otherwise the config is rejected.

**Target-domain guard for GLMs.** Before the first HPO phase the engine checks that the target fits the loss domain of the GLMs: `gammaregressor` requires `y > 0`, `poissonregressor` requires `y >= 0`, and `tweedieregressor` / `glm` follow their `power` (`power <= 0` — any `y`; `0 < power < 2` — `y >= 0`; `power >= 2` — `y > 0`; without `power` in the search space the estimator default `power=0` accepts any target). An algorithm whose domain does not fit the target is excluded **before any trial runs**: its reason lands in `result["disqualified_algorithms"]` and a single `WARNING` is logged. A Tweedie `power` search range that is only partly valid is clipped to its valid part instead (e.g. `[0, 3]` on a target with negative values becomes `[0, 0]`; on a target with zeros the upper bound is kept just below `2`; categorical options are filtered), with a `WARNING` describing the change.

Algorithm configuration consists of:

* `enable` — (optional) boolean flag, default `true`. `false` keeps the entry in the config but excludes the algorithm from the run.
* `limit_hyperparameters` — (optional) boolean flag (default `false`). `true` — the search is restricted to ONLY the parameters listed in `hyperparameters`; every other parameter stays at the estimator default (no `DEFAULT_SPACES` entries are added). `false` — the user ranges override and are merged into the algorithm's default search space. `true` requires a non-empty `hyperparameters` block (rejected at config load otherwise).
* `hyperparameters` — (optional) hyperparameter value constraints, unique to each algorithm. Keys must match hyperparameters accepted by the estimator constructor. The allowed set is derived from the estimator signature via [`get_allowed_hyperparameters`](src/configurable_automl_engine/models.py), not from the default search space — so parameters outside `DEFAULT_SPACES` (e.g. `min_samples_split`, `max_leaf_nodes`) are valid as long as the estimator accepts them. Unknown names (typos) are rejected at configuration validation. The check is skipped only when the parameter names cannot be determined: a bare `**kwargs` constructor without declared names, or a constructor with neither an introspectable signature nor a usable overridden `get_params`. When a `**kwargs` constructor declares named parameters, as `xgboosting` (`XGBRegressor`) does, those names are validated and a typo is rejected; if a C-extension constructor has no signature, an overridden `get_params(deep=False)` that exposes additional names is used, while the inherited `BaseEstimator.get_params` is not relied on because it does not see parent declarations. Two documented exceptions for `isotonic_regression`: `feature_index` — an integer data-adapter hint (not an estimator constructor parameter) consumed by `IsotonicDataTransformer`; it selects the column fed to the strictly univariate isotonic model **relative to the numerical block** of the preprocessed matrix (one-hot dummies of categorical columns are not meaningful inputs, so searchable/selectable indices cover only the numerical features, `0..n_numeric−1`). When the engine path omits `feature_index`, the tuner merges a data-driven numeric range into the search space; an explicit user value is kept as is. `isotonic_feature` — an informational read-only key reported in the HPO result: the name (from the preprocessor's `get_feature_names_out`) of the numerical feature actually chosen. It is consumed by the engine (not passed to the estimator). The `IsotonicRegression` model itself defaults to `out_of_bounds='clip'` (unless set explicitly) so that training works out of the box; note that under the non-finite prediction policy a NaN/Inf prediction on a row the validation split required the model to predict is not masked out of the metric — the hold-out path raises `InvalidPredictionError` and a CV fold with such predictions is penalized with the worst score.

Forms of a `hyperparameters` entry:

| Form | Meaning |
|------|---------|
| `[low, high]` | Numeric range; the type is taken from the parameter (see below). |
| `[low, high, "int"]`, `[low, high, "float"]`, `[low, high, "float_log"]` | Numeric range with an explicit type. |
| `[low, high, "int", step]` (also for `"float"`) | Range on a grid with the given step, e.g. `n_estimators: [50, 500, "int", 50]`. Only grid points `low, low + step, …` not above `high` are tried. |
| `[value]` | A fixed value (not tuned). |
| `[[a, b, c], "categorical"]` | One of the listed values, e.g. `kernel: [["rbf", "linear"], "categorical"]`. |

A numeric range is written as `[low, high]` or with an explicit type: `[low, high, "float"]`, `[low, high, "float_log"]` or `[low, high, "int"]`. When the type is **not** written explicitly, it is taken from the **parameter's type** (the default search space or the estimator signature), not from how the boundary numbers look — so `[1, 50]` for a real-valued parameter (e.g. `C` of an SVR or `alpha` of a Tweedie) stays a real range instead of silently becoming an integer one. The **logarithmic scale** (`float_log`) is used by default when the parameter is searched on a log scale by default — a scale parameter (`alpha`, `C`, `epsilon`, `gamma`, `learning_rate`) or a parameter whose default search space entry is `float_log` (e.g. `alpha_1`, `alpha_2`, `lambda_1`, `lambda_2` of an ARD regression or `eta0` of an SGD regressor) — and both bounds are positive; an explicit type (`[1, 50, "int"]`) is always honored. An explicit `[low, high, "float_log"]` requires `low > 0` (the log scale needs strictly positive bounds).

When the best trial of an HPO phase lies at the boundary of a numeric search range, the tuner logs a warning — "the true optimum may lie beyond the range, widen it" — signalling that the search was cut off. The check covers dict-based numeric search spaces (YAML/`SearchSpaceEntry`, including the `space_overrides` dict form of a direct `optimize()` call); function-based spaces (custom `space_fn`) and categorical parameters are not checked.
* `preprocessing` — (optional) explicit override of the feature preprocessing preset for this algorithm. Takes priority over the automatic class-based selection. May override the whole preset or only some fields:

```yaml
algorithms:
  ridge:
    enable: true
    preprocessing:
      imputation_strategy: median   # optional: "mean" | "median"
      scaling: standard             # optional: string shorthand "standard" | "robust" | "quantile" | "none"
                                    # or an object form (see "Composition of a preset")
      outliers:                      # optional: outlier handling (Winsorizer)
        method: quantile             # "none" | "quantile" | "iqr"
        lower_quantile: 0.02         # only for "quantile": 0 <= lower < upper <= 1
        upper_quantile: 0.98
        # iqr_multiplier: 1.5        # only for "iqr": > 0
```

The `outliers` field enables the winsorization (clipping) of numeric features — see [Composition of a preset](#composition-of-a-preset). The `scaling` field additionally accepts an **object form** with the scaler's parameters:

```yaml
algorithms:
  poissonregressor:
    enable: true
    preprocessing:
      scaling:
        type: robust
        quantile_range: [10, 90]   # 0 <= low < high <= 100
        with_centering: true       # optional, default true
```

The string shorthand (`outliers: quantile`) is also accepted. Invalid values in the `preprocessing` block are rejected at configuration validation with a clear message: a parameter that belongs to another scaling type (e.g. `quantile_range` with `type: standard`), an invalid `quantile_range` (`low >= high` or a value outside `[0, 100]`), cross-method outlier parameters (e.g. `iqr_multiplier` together with `method: quantile`), out-of-range outlier values and unknown types are all rejected.

## Adaptive Feature Preprocessing (preprocessing presets)

The engine automatically chooses the feature preprocessing strategy based on the selected regression algorithm. A **preprocessing preset** declaratively describes the numeric-feature handling rules: the missing-value imputation strategy and the scaling configuration (whether scaling is applied, its type and the scaler's parameters — see "Composition of a preset"). Each supported algorithm is assigned to an **algorithm class** with common preprocessing requirements; membership is fixed in the default mapping table (see [`preprocessing_presets.py`](src/configurable_automl_engine/preprocessing_presets.py)) — adding a new algorithm only requires registering it there.

### Algorithm classes

| Class | Algorithms | Imputation | Scaling |
|-------|-----------|------------|---------|
| `scale_sensitive` — scale-sensitive models (linear, kernel, distance-based) | `elasticnet`, `sgdregressor`, `ridge`, `lasso`, `ardregression`, `svr`, `nearest_neighbors_regression`, `gaussian_process_regression` | `mean` (standard) | `standard` (always applied) |
| `trees` — trees and tree ensembles | `decision_tree`, `random_forest`, `extra_trees`, `gradient_boosting`, `adaboost`, `xgboosting` | `median` (robust to outliers) | `none` (never applied) |
| `glm_skewed` — GLMs with skewed distributions | `poissonregressor`, `gammaregressor`, `tweedieregressor`, `glm` | `median` (skewness-aware, robust to outliers) | `robust` (RobustScaler) |
| `univariate` — specialized univariate algorithms | `isotonic_regression` | `median` | `none` |
| `default` — fallback for supported algorithms without an explicit registration | any supported algorithm missing from the mapping | `mean` | `standard` |

Unknown algorithm names (typos) are rejected with a `ValueError` listing the available algorithms, instead of silently falling back to the default preset.

### Composition of a preset

Each preset defines:

* `imputation_strategy` — missing-value imputation strategy for numeric features: `mean` (standard) or `median` (robust to outliers / skewed distributions).
* `scaling` — the scaling configuration of numeric features. It accepts a **string shorthand** (`standard` — `StandardScaler`, `robust` — `RobustScaler` (robust to outliers), `quantile` — `QuantileTransformer` (non-parametric transform to a uniform or normal distribution), `none` — numeric features are passed to the model without scaling) or an **object form** with the scaler's parameters. The shorthand is normalized to its object form, so both forms produce identical pipelines:

```yaml
scaling: standard                    # shorthand of {"type": "standard"}
scaling: none                        # shorthand of {"type": "none"}
scaling:
  type: robust                       # RobustScaler parameters
  quantile_range: [25.0, 75.0]       # optional; 0 <= low < high <= 100
  with_centering: true               # optional; center the data with the median
scaling:
  type: quantile                     # QuantileTransformer parameters
  output_distribution: uniform       # optional: "uniform" | "normal"
  n_quantiles: 1000                  # optional; >= 10; clipped to the fold size
  subsample: 100000                  # optional; >= n_quantiles; always forwarded
                                     # to sklearn (the sklearn default is 10000)
```

For `type: quantile` the transformer is fold-size-aware: on a cross-validation fold with fewer rows than `n_quantiles` the value is clipped to the fold size (logged at DEBUG level), so no sklearn warning is emitted and every validation strategy (including leave-one-out) works out of the box. Missing-value indicator columns are scaled together with the numeric features (they are part of the same imputation → scaling pipeline), which matches the behaviour of the other scaling types.

The resolved preset is always stored in the object form (`StandardScaling` / `RobustScaling` / `QuantileScaling` / `NoScaling`); the resolved-preset log line shows the parameters, e.g. `scaling=robust(q=(10.0, 90.0))` or `scaling=quantile(dist=normal, n=1000)`.

For tree-class algorithms (the `trees` class) any non-`none` scaling has no effect on split-based models and is reported with an INFO log line.
* `outliers` — optional winsorization (clipping) of numeric features, applied identically in HPO and in the final model. The clipping bounds are learned from the training data (per CV fold, so there is no leakage). Forms:
  * `none` (default) — no outlier handling; the step is absent from the pipeline (not added as a no-op).
  * `quantile` — clips every value outside the training quantiles `[lower_quantile, upper_quantile]` (both in `[0, 1]`, `lower < upper`; defaults `0.01`/`0.99`). Example: `{method: quantile, lower_quantile: 0.02, upper_quantile: 0.98}`. When `lower_quantile × rows < 1` (or `(1 − upper_quantile) × rows < 1`) the bound falls between the extreme value and its neighbour, so the extremes of every column are clipped on every fit; a WARNING is logged once per (algorithm, quantiles) and `iqr` is recommended for such small data.
  * `iqr` — clips values outside `Q1 − k·IQR … Q3 + k·IQR` (`iqr_multiplier: k > 0`, default `1.5`).
  * A degenerate column (constant or all-NaN on train) is never clipped; a WARNING naming the columns (prefixed with the algorithm name) is logged once per fit.

  **Pipeline order:** the numeric pipeline is `[Winsorizer] -> SimpleImputer(add_indicator=...) -> [scaler]` — the winsorization step comes strictly **before** the imputer. Otherwise the mean/median imputation would see the extreme values (biasing the imputed value), and the 0/1 missing-value indicator columns would get clipped. With `method: none` the step is absent from the pipeline. The step is one-to-one, so it may be used by all algorithm classes including `univariate`/`isotonic_regression` (the `feature_index` semantics are preserved).

  **Datetime exclusion:** datetime-derived component columns (produced by `general.datetime_policy: 'expand'`, e.g. `<ts>_year`, `<ts>_month`) are excluded from winsorization — they are bounded by construction, so clipping them could only lose information (e.g. by clipping the first and the last month of the data range); the excluded columns are named in an INFO log line.

### Selection and override rules

* The preset is resolved automatically from the algorithm name before training starts; the decision is made once, so there is no measurable overhead. Algorithm names are validated against the supported registry — unknown names raise `ValueError`.
* The same preset is applied at every lifecycle stage — hyperparameter optimization (HPO), final training, and prediction — through the single resolution point used by both `tuner.optimize` and `ModelTrainer`.
* Every preset field is resolved with the precedence order (later items win): **class preset < `general.preprocessing` < `algorithms.<name>.preprocessing`**. A field set at a higher level replaces the whole field from the lower level; a field left unset falls through to the lower level. Nested values are never merged (the override model only has flat scalar fields).
* The run-level `general.preprocessing` block is the default override for every algorithm; it is merged per field with the algorithm's own `preprocessing` block, which wins for every field it sets (fields it leaves unset come from the general block). The engine merges the two blocks (helper `merge_preprocessing_overrides`) and passes the result through the existing single `preprocessing_override` argument of `ModelTrainer`/`tuner.optimize` — no new public argument is added.
* Explicit user override (the `preprocessing` block in the algorithm config, or the `preprocessing_override` argument of `ModelTrainer`/`tuner.optimize`) takes priority over the automatic selection. Fields left unset keep the automatically chosen values.
* The resolved preset is logged (INFO level) and stored on the trainer as `preprocessing_preset`, so the applied preprocessing can always be determined from logs.

## Oversampling section

The optional `oversampling` section may include:

| Field | Flat alias | Default | Description |
|-------|-----------|---------|-------------|
| `enable` | `data_oversampling` | `false` | Enable oversampling. |
| `multiplier` | `data_oversampling_multiplier` | `1.0` | Factor to increase the size of the training data (≥ 1.0; `1.0` with `enable: true` changes nothing and logs a WARNING). |
| `algorithm` | `data_oversampling_algorithm` | `"random"` | Oversampling algorithm, see below. |
| `target_bins` | `data_oversampling_target_bins` | `8` | Number of quantile bins of the target (≥ 2). |
| `add_noise` | `data_oversampling_add_noise` | `false` | Add Gaussian noise to the numeric features of the oversampled training set, see below. Has no effect unless `enable` is `true` (a WARNING is logged). |
| `noise_level` | `data_oversampling_noise_level` | `0.01` | Noise standard deviation as a fraction of each column's standard deviation (> 0). |

Oversampling is a step of the model pipeline, so it is applied only to the training part of every fold (and to the data of the final fit); validation and hold-out rows are never oversampled.

### Supported oversampling algorithms

* `"random"`
* `"smote"`
* `"adasyn"`

The engine is regression-only: any numeric target (float or integer — counts, whole-unit prices) is oversampled through the regression path regardless of integrality. The target is discretized into `target_bins` quantile bins, the bins are resampled as pseudo-classes, and the real target values are restored afterwards:

* `random` — every duplicated row keeps its source row's real target (`RandomOverSampler.sample_indices_`), never a bin midpoint;
* `smote` / `adasyn` — synthetic rows are generated SMOTER-style: for a synthetic sample between row `i` and a same-bin neighbor `n` with gap `u`, both the features (`x = x_i + u·(x_n − x_i)`) and the target (`y = y_i + u·(y_n − y_i)`) are interpolated, so synthetic `y` values lie between the two parents' values. `adasyn` uses density-weighted parent selection (rows whose feature-space neighborhoods are dominated by other bins are replicated more often), following the original ADASYN idea. Categorical columns follow the SMOTENC rule — a category that differs between the two parents keeps the first parent's value.

Because the oversampler runs after the preprocessor, SMOTE/ADASYN work with an already-encoded numeric feature space (one-hot, target/frequency/hashing output). The numeric interpolation of continuous features is therefore complemented by the same copy-from-first-parent rule for **binary indicator columns** (at most two distinct values: one-hot and hashing dummies, missing-value indicators, raw 0/1 flags, including their scaled two-level forms). Interpolating such a column would produce fractional levels (e.g. `0.5` in two mutually exclusive one-hot dummies of the same block — a category that does not exist in the data), so a synthetic row always keeps one of its parents' real values: the one-hot block of every synthetic row encodes exactly one real observed category, mutually exclusive categories are never combined, and rare segments (rare categories) grow only within their own segment. A genuinely two-valued numeric feature is also kept un-interpolated by the same rule.

The classification path is kept only for standalone `DataOversampler` calls with an explicit `task="classification"` argument (the default is `"regression"`).

> ⚠️ **Experimental**: the evidence benchmark (`benchmarks/run_oversampling_benchmark.py`, run locally with `python benchmarks/run_oversampling_benchmark.py`) observed a median held-out R² degradation of `smote` and `adasyn` on the count dataset of about 0.013–0.014 (> 0.01) relative to the no-oversampling baseline. The feature is therefore marked experimental: a WARNING is logged whenever the oversampler actually runs, and you should verify the effect of oversampling on your own data before relying on it. When the gate passes again, the experimental mark is removed.

Gaussian noise injection is **not a separate algorithm** — it is enabled with the `add_noise` flag of the `oversampling` section (or of `DataOversampler` directly) (intensity is controlled by `noise_level`, default `0.01`) and applies to numeric features **after** resampling, for any of the three algorithms. Integer columns are cast to float when `add_noise=True`. Categorical columns and binary indicator columns (at most two distinct non-missing values: one-hot and hashing output, missing-value indicators, raw 0/1 flags) are excluded from the noise. The values are not required to be exactly `0`/`1`: for scale-sensitive and GLM algorithms the oversampler receives the output of `StandardScaler` / `RobustScaler`, which maps a 0/1 flag or a missing-value indicator to two other values (e.g. `-1.02`/`0.98`), and such columns are recognized as indicators too. A numeric feature that takes only two values is therefore also left un-noised. On the SMOTE/ADASYN regression path the indicators are additionally never interpolated (see above), so the "even when SMOTE/ADASYN later interpolate them" concern applies only to the noise exclusion and not to the synthetic values themselves. On sparse input (e.g., the output of the `hashing` encoder or a high-cardinality one-hot encoding) only the stored non-zero elements are noised: zeros stay exact zeros, the matrix stays sparse for `random` and memory grows only with the number of non-zero elements. The per-column noise scale is `noise_level` times the column's standard deviation over all rows (zeros included). For `smote` / `adasyn` the sparse input is densified, and the same rule applies — zero cells are not noised.

# Training results

`train_best_model` returns `TrainResult` — a `TypedDict` exported from
`configurable_automl_engine`; at run time the value is a plain `dict`:

```python
{
    "algorithm": "ridge",          # the winner
    "score": 0.123,                # its validation score (comparison_metric)
    "metric": "rmse",              # general.comparison_metric
    "params": {...},               # the winner's hyperparameters
    "model_path": "model.pkl",     # where the trained model was saved
    "random_state": 42,            # seed of the run (None = not reproducible)
    "oof_score": 0.123,            # diagnostic, optimistic like "score" (see below)
    "n_trials_evaluated": 47,      # trials behind "score"
    # with n_repeats > 1 (multi-split validation):
    "n_repeats": 3,                # effective number of repeated splits
    "score_std": 0.0067,           # spread of the winner's per-repeat scores
    "oof_score_std": 0.0102,       # spread of the per-repeat OOF comparison metric
    # present only in some runs:
    "additional_metrics": {"r2": 0.98, "mae": 0.07},   # general.additional_metrics
    "holdout_score": 0.141,        # HONEST estimate on the reserved rows (>= 100 rows by default)
    "bbc_score": 0.146,            # HONEST estimate when no hold-out is reserved
    "sanity_gate": {...},          # Sanity Gate select steps, by step name
    "disqualified_algorithms": {"svr": "reason ..."},
    "complexity_guard": {"parameters": [...]},
    "ensemble": {...},             # experimental top-K ensemble report
}
```

| Key | When present | Meaning |
|-----|--------------|---------|
| `algorithm`, `params` | always | The winning algorithm and its hyperparameters. |
| `score` | always | Validation score of the best trial, in the metric's natural form: RMSE/MAE/MSE/NRMSE are positive, R² is as is. |
| `metric` | always | The metric name from `general.comparison_metric`. |
| `model_path` | always | Path of the saved model. |
| `random_state` | always | Seed of the run; `None` for a non-reproducible run. |
| `oof_score` | when OOF predictions exist | The same metric on the final pipeline's out-of-fold predictions. A diagnostic, **not** an honest estimate — see below. With `n_repeats > 1` it is the aggregate (median/mean) over the per-repeat OOF estimates. |
| `score_std` | `n_repeats > 1` | Population standard deviation of the winner's per-repeat validation scores. |
| `oof_score_std` | `n_repeats > 1` | Population standard deviation of the per-repeat `oof_score` values (the configured comparison metric, not the trainer-internal `RMSE_oof`). |
| `n_repeats` | `n_repeats > 1` | The effective number of repeated validation splits (a single-split result omits the key). |
| `n_trials_evaluated` | when known | Completed trials of the winner in the step that produced `score`. |
| `additional_metrics` | `general.additional_metrics` is non-empty | `{metric: value}` for the final model, same form as `score`; with repeated validation the values are aggregated by the same policy as `score`. |
| `holdout_score` | a hold-out is reserved (by default — data with ≥ 100 rows) | **Honest estimate**: the winner's metric on the rows reserved before tuning. |
| `bbc_score` | no hold-out is reserved (by default — data with < 100 rows, or `holdout_fraction: null`) | **Honest estimate** without a hold-out: BBC-CV over all evaluated trials, see below. Absent only when keeping the out-of-fold predictions would exceed the memory budget (a WARNING is logged). |
| `sanity_gate` | at least one Sanity Gate select step | Per-step report, see [Sanity Gate report](#sanity-gate-report). |
| `disqualified_algorithms` | something was disqualified | `{algorithm: reason}` — failures during tuning, a target that does not fit a GLM, or a Sanity Gate rejection. |
| `complexity_guard` | the guard changed a search range | One "before → after" record per changed parameter, see [Complexity guard](#complexity-guard-configuration-complexity_guard). |
| `ensemble` | the experimental ensemble step ran | Report section of the top-K ensemble, see [Experimental ensemble](#experimental-ensemble-generalensemble). |

**Which number to trust.** `score` is the best of many trials measured on the
validation folds, so it is optimistic ("best of N"; `n_trials_evaluated` is
the N), and on small data the bias can be large. `oof_score` is computed on
the **same** folds that were used to choose the algorithm and its parameters,
so it carries the same bias: on `k_fold`/`loo` without a hold-out it equals
`score` for pooled metrics (RMSE, R², …) and differs only slightly for
additive ones (MAE). With `n_repeats > 1` it uses the configured
`split_aggregation` over the per-repeat OOF values. Use it as a diagnostic
(for example residual analysis on `oof_predictions_`), not as a quality
estimate. With `train_test_split` only
the validation rows have OOF predictions. The honest estimate is
`holdout_score` or, without a hold-out, `bbc_score`.

**`holdout_score`.** The rows reserved by `general.holdout_fraction` never
take part in tuning or selection. `holdout_score` is the winner (trained on
the remaining rows with its best parameters) measured on them. The saved
model is then trained on **all** rows, including the reserved ones. With the
default `"auto"` a hold-out is reserved only on data with at least 100 rows;
an explicit fraction reserves one on smaller data too, at the cost of a noisy
estimate and fewer rows for tuning.

**`bbc_score`.** Without a hold-out the engine reports the Bootstrap Bias
Corrected CV estimate (Tsamardinos et al., 2018), in the same form as
`score`. During tuning it keeps the out-of-fold predictions of every
completed trial of every algorithm in every search step — all the
configurations the selection chose from. In each of
`general.bbc_n_bootstrap` (500 by default) bootstrap resamples
of the rows, the best configuration is picked on the in-bag rows and scored on
the out-of-bag rows; `bbc_score` is the mean out-of-bag score. No model is
retrained. The bootstrap loop is bounded by
`general.bbc_time_budget_seconds` (60 s by default; `0` — no limit): when the
budget expires the estimate uses the resamples completed so far and a WARNING
is logged. For R² and NRMSE the bootstrap runs on MSE / RMSE and is normalized
by the variance / range of the whole target. The estimate is slightly
conservative (fold models see fewer rows than the final model) and models the
selection as "best comparison metric over all trials" — the Sanity Gate is not
replayed. Storing the predictions costs `n_trials × n_rows` values; when the
planned total (sum of `n_trials` of the search steps × enabled algorithms ×
rows) exceeds 4,000,000, the estimate is skipped with a WARNING.

# Contracts package (`configurable-automl-contracts`)

The public data contract is a separate distribution, `configurable-automl-contracts`, with
the importable module `automl_contracts`. It contains the configuration models,
result DTOs, enumerations, value sets, stable error codes, public exceptions,
constants, structural `Protocol` interfaces and the JSON Schema. It depends only
on the Python standard library, Pydantic v2 and `pydantic-core`: installing it
does not install the engine, scikit-learn, pandas, NumPy, Optuna or PyYAML.

The engine keeps its public import paths as re-exports of the same objects, so
existing code continues to work. New code should import contract symbols from
`automl_contracts`; full consumer documentation, installation from public
PyPI, versioning rules and the contract-change process are in the
[contract package guide](configurable-automl-contracts/README.md).

## What belongs to the contract

| Level | Contents |
|---|---|
| Public library contract | Configuration models and value sets, result DTOs, run and step statuses, public exceptions, stable `ERR_*` codes, `AVAILABLE_ALGORITHMS`, `AVAILABLE_METRICS`, `WORST_SCORE_THRESHOLD`, `MetricFunction`, `ScorerCallable` and JSON Schema |
| Configuration contract | Structure of `Config`, field types, defaults, required fields, structural cross-field rules and stable migration error codes |
| Engine implementation | Training, preprocessing, HPO, selection, artifacts, reports, experiment store, export, explainability, parallel execution, installed-package checks, estimator signature checks, callable imports and environment inspection |

Only definitions and pure Pydantic rules live in the contract. `ModelTrainer`,
`train_model`, `optimize`, `create_model`, `FeatureSelector`,
`DataOversampler`, `build_preprocessor`, `DEFAULT_SPACES`, `read_config`,
reporters, `ExperimentStore`, `export_experiment`, `explain` and the HPO
runners are engine APIs, not contract APIs. `RunSummary`,
`LeaderboardEntry`, `FeatureImportance`, `EnsembleMember` and
`ReporterArtifact` are engine-only while the contract is in the `0.x` series.

The inclusion rules are summarized in the table above; the migration matrix
below lists every documented engine path and its contract replacement.

## Public imports

The supported top-level facade is `automl_contracts`; its authoritative symbol
list is `automl_contracts.__all__`.

```python
from automl_contracts import (
    # configuration
    AlgoCfg,
    AlgorithmsConfig,
    Config,
    GeneralCfg,
    HPOPhaseCfg,
    SanityGateCfg,
    ComplexityGuardCfg,
    EnsembleCfg,
    OversamplingCfg,
    # enums, literals and constants
    AVAILABLE_ALGORITHMS,
    AVAILABLE_METRICS,
    EncodingStrategy,
    MetricDirection,
    ParallelStrategy,
    RunPhaseAction,
    RunStatus,
    RunStepStatus,
    SerializationFormat,
    TargetTransform,
    ValidationStrategy,
    WORST_SCORE_THRESHOLD,
    # results and errors
    AlgorithmRun,
    ExperimentResult,
    InvalidPredictionError,
    TrainingError,
    # custom metrics and protocols
    CustomMetricKind,
    CustomMetricSpec,
    MetricFunction,
    ScorerCallable,
    # search space and preprocessing
    CategoricalSpace,
    FloatSpace,
    IntSpace,
    SearchSpaceEntry,
    PreprocessingPreset,
    PreprocessingOverride,
)
```

The stable public submodules are:

| Module | Public symbols |
|---|---|
| `automl_contracts.definitions` | `ValidationStrategy`, `EncodingStrategy`, `SerializationFormat`, `TargetTransform`, `ParallelStrategy`, `RunStatus`, `RunStepStatus`, `RunPhaseAction`, `MetricDirection`, `AVAILABLE_ALGORITHMS`, `WORST_SCORE_THRESHOLD` |
| `automl_contracts.errors` | `TrainingError`, `InvalidPredictionError` |
| `automl_contracts.metrics` | `AVAILABLE_METRICS`, `ALIAS_TO_SKLEARN`, `BUILTIN_METRIC_DIRECTIONS`; `to_sklearn_name` is a compatibility helper |
| `automl_contracts.custom_metrics` | `CustomMetricKind`, `CustomMetricSpec`, `ERR_CUSTOM_NAME_INVALID` |
| `automl_contracts.protocols` | `MetricFunction`, `ScorerCallable` |
| `automl_contracts.search_space` | `SearchSpaceEntry`, `BaseDistribution`, `CategoricalSpace`, `NumericSpace`, `FloatSpace`, `IntSpace` |
| `automl_contracts.feature_selection` | `FeatureSelectionMode`, `FeatureSelectionMethod`, `FeatureSelectionCfg` |
| `automl_contracts.preprocessing` | `ImputationStrategy`, `ObjectScalingSpec`, `StringScaling`, `StandardScaling`, `RobustScaling`, `QuantileScaling`, `NoScaling`, `ScalingSpec`, `OutlierSpec`, `ObjectOutlierSpec`, `StringOutlierSpec`, `NoOutliers`, `QuantileOutliers`, `IqrOutliers`, `AlgorithmClass`, `PreprocessingPreset`, `PreprocessingOverride`, `coerce_scaling`, `scaling_type`, `coerce_outliers`, `format_outliers`, `merge_preprocessing_overrides`, `NO_OUTLIERS`, the deprecated `ScalingType` alias |
| `automl_contracts.result` | `AlgorithmRun`, `ExperimentResult`, `MetricDirection`, `RunPhaseAction`, `RunStatus`, `RunStepStatus` |
| `automl_contracts.config` | `Config`, `GeneralCfg`, `HPOPhaseCfg`, `SanityGateCfg`, `ComplexityGuardCfg`, `EnsembleCfg`, `AlgoCfg`, `OversamplingCfg`, `AlgorithmsConfig` |
| `automl_contracts.config.general` | `GeneralCfg`, `ComparisonMetric`, `InfPolicy`, `DatetimePolicy`, `SplitAggregation`, `AUTO_HOLDOUT_FRACTION`, `AUTO_HOLDOUT_MIN_ROWS` |
| `automl_contracts.config.phases` | `HPOPhaseAction`, `SelectStrategy`, `SelectOutput`, `PruningCfg`, `PruningStrategy`, `HPOPhaseCfg`, `DEFAULT_PHASE_N_TRIALS` |
| `automl_contracts.config.sanity_gate` | `SanityGateCfg`, `CorridorMode`, `GeneralizationGapMode` |
| `automl_contracts.config.complexity_guard` | `ComplexityGuardCfg`, `ComplexityGuardMode`, `ComplexityGuardUserRangePolicy`, `ComplexityGuardSizeBasis` |
| `automl_contracts.config.ensemble` | `EnsembleCfg`, `EnsembleWeightMethod` |
| `automl_contracts.config.algorithms` | `AlgoCfg`, `OversamplingCfg`, `OversamplingAlgorithm`, `AlgorithmsConfig`, `AlgorithmsConfigType` |

`automl_contracts.config.root` and `automl_contracts.config.general_rules`
are internal modules. `ScalingType` is a deprecated alias in
`automl_contracts.preprocessing` and is not in the top-level `__all__`.

## Installing the contract

`configurable-automl-contracts` is published on public PyPI. The contract and its runtime
dependencies install in one step:

```bash
python -m pip install configurable-automl-contracts
```

The engine declares `configurable-automl-contracts>=0.3.0,<0.4.0`, so
`pip install configurable-automl-engine` installs a compatible contract
automatically. A clean environment needs no credentials, private index or
`--no-deps` workaround. Run `python -m pip check` after installation to confirm
that the requirements resolve.

The distribution was previously published as `automl-contracts`. Replace that
requirement with `configurable-automl-contracts` in pins, constraints and lock
files. The import package remains `automl_contracts`, so application imports do
not change.

The project publishes and owns the `configurable-automl-contracts` name on PyPI. Prefer a
single trusted index. If an additional index is unavoidable, pip gives it no
priority, so a same-named package can win the resolution: mirror the PyPI
artifacts with their hashes and pin exact versions in requirements or
constraints. See
[Index configuration and dependency-confusion risk](configurable-automl-contracts/README.md#index-configuration-and-dependency-confusion-risk).

## Validating a configuration without the engine

The contract models perform structural validation: field types, required
fields, unknown keys, value sets and structural cross-field rules.

```python
from automl_contracts import Config, GeneralCfg, TargetTransform

config = Config.model_validate(
    {
        "general": {
            "comparison_metric": "r2",
            "target_transform": "log1p",
        },
        "algorithms": {
            "ridge": {},
            "random_forest": {"enable": True},
        },
    }
)

assert isinstance(config.general, GeneralCfg)
assert config.general.target_transform is TargetTransform.log1p
```

Runtime checks that need the engine environment run at the engine entry points:
installed algorithm packages, valid hyperparameter names for the estimator,
callable imports and signatures for custom metrics, `start_method`,
thread/timeout limits and the joblib part of `check_validation_settings`
(the contract rule itself remains `check_n_folds`). An engine
consumer still calls `read_config`, `train_best_model` or `AutoMLExperiment`
for the complete validation. Direct construction of
`Config`, `GeneralCfg` or the re-exported engine aliases does **not** run those
checks.

## Custom metrics, protocols and exceptions

```python
from automl_contracts import CustomMetricSpec, MetricFunction, TrainingError


def mape(y_true, y_pred, **kwargs) -> float:
    ...


metric: MetricFunction = mape
spec = CustomMetricSpec(
    path="my_project.metrics:mape",
    kind="metric",
    greater_is_better=False,
)

try:
    ...
except TrainingError as exc:
    print(exc)
```

`CustomMetricSpec` is a data declaration: its constructor does not import the
callable, check the signature or resolve the direction of an sklearn scorer.
The engine performs those checks at its public entry points.
`InvalidPredictionError` is both a `TrainingError` and a `ValueError`.
`MetricFunction` and `ScorerCallable` are structural protocols for static
typing; they are not runtime registries and are not `runtime_checkable`.

### Exception contracts

The engine raises a small, typed set of exceptions; the type identifies the
failure domain, so callers can handle a class of failures without parsing the
message.

| Exception | Raised by | Raised when |
|---|---|---|
| `TrainingError` (`automl_contracts.errors`, re-exported by `configurable_automl_engine.trainer`) | `ModelTrainer.fit` / `save` / `load` / `predict`, `load_trainer_artifact`, `check_artifact_format` | A non-numeric, non-finite or constant target; empty data; an `X`/`y` length mismatch; saving or predicting with an untrained model; a missing, corrupted or incompatible artifact (the message says to retrain) |
| `InvalidPredictionError` (a `TrainingError` and a `ValueError`) | validation scoring | A model returns a non-finite prediction on a row it was required to predict |
| `ArtifactContainerError` (`common.artifact_container`) | `write_container`, `read_container_header`, `verify_container`, `load_container` | A missing signature, a truncated or malformed header, an unsupported kind or format version, a payload size/digest mismatch, a header over the size limit, a signature mismatch, or a payload that cannot be deserialized |
| `HyperoptError` (`hpo.types`, re-exported by `configurable_automl_engine.tuner`) | `optimize` | Base class of the hyperparameter-optimisation errors |
| `InvalidAlgorithmError` (a `HyperoptError`) | `optimize` | An unknown algorithm, or the fatal-failure limit of the circuit breaker is reached |
| `InvalidDataError` (`hpo.types`, a `HyperoptError`) | `optimize` | `X`/`y` have an unsupported type, a size mismatch, or fail the input-data validation |
| `HPOHistoryError` (a `HyperoptError`) | `optimize` | Transferred trials are incompatible with the current search space |
| `ValidationError` / `InvalidDataError` (`validation`) | `iter_splits` | Empty `X`, an `X`/`y` length mismatch, or a critical cross-validator initialization error |
| `ValueError` | `read_config`, `optimize`, `run_parallel` | A runtime config check fails (missing algorithm dependency, incompatible hyperparameters, a timeout in threads mode); `algo_name` disagrees with `request.algo_name`; an unknown parallel mode or mismatched `args_seq`/`kwargs_seq` |
| `pydantic.ValidationError` | `read_config`, `Config.model_validate` | A structural configuration error |
| `yaml.YAMLError` / `FileNotFoundError` | `read_config` | A malformed YAML document / a missing configuration file |
| `OSError` | `write_container`, `setup_logging` | The artifact or log path cannot be written |

`hpo.types.InvalidDataError` and `validation.InvalidDataError` are distinct
types (each is the error of its own module). The `hpo.types` exceptions are
defined in `hpo.types` and re-exported by `configurable_automl_engine.tuner`.

## JSON Schema without the engine

The canonical schema is package data:

```python
import json
from importlib.resources import files

schema = json.loads(
    files("automl_contracts")
    .joinpath("schemas/config.schema.json")
    .read_text(encoding="utf-8")
)
```

The same object is available as `Config.model_json_schema()`. The file is
generated from the contract models and must not be edited by hand. After a
model change, regenerate the canonical file and the root compatibility mirror:

```bash
python configurable-automl-contracts/scripts/generate_schema.py
python schema_generator.py
```

The release gate requires a schema reproducibility check: regenerate the schema
in a temporary location and require a byte-for-byte match with the checked-in
canonical file. `tests/contracts/test_json_schema.py` performs this check as
part of `pytest tests/contracts` in CI.

## What the engine re-exports

The engine re-exports contract objects only at the paths listed in the
migration matrix below; the matrix is the complete list of engine import
paths. All aliases are identical objects (`is`), not duplicate definitions.
The inclusion decisions and stability statuses are reflected in that matrix
and in the
[contract package guide](configurable-automl-contracts/README.md#package-contents-and-stable-import-paths).

## Migration from engine imports

New code imports contract symbols from `automl_contracts` or a stable
submodule. The table below lists every engine import path with the contract
symbols it still re-exports and the symbols that stay engine-only. "Stays
engine-only" means the symbol has no contract replacement.

| Old engine path | Contract replacement | Symbols that stay engine-only |
|---|---|---|
| `configurable_automl_engine` | `automl_contracts` (root) | `AutoMLExperiment`, `ModelTrainer`, `TrainResult`, `train_best_model`, `__version__` |
| `configurable_automl_engine.common.definitions` | `automl_contracts.definitions` or the root | `ALGO_PACKAGE_MAPPING` |
| `configurable_automl_engine.common.errors` | `automl_contracts.errors` or the root | — |
| `configurable_automl_engine.training_engine.config_parser` | `automl_contracts`, `automl_contracts.config.*`, `automl_contracts.feature_selection`; it re-exports `Config`, `AlgoCfg`, `HPOPhaseCfg`, `SanityGateCfg`, `ComplexityGuardCfg`, `EnsembleCfg`, `FeatureSelectionCfg`, the sanity-gate and complexity-guard modes, the phase action, select strategy and output, and `ValidationStrategy` | `read_config` |
| `configurable_automl_engine.training_engine.config.general` | `automl_contracts.config.general`; the direct `config.*` module is an internal/deprecated shim | — |
| `configurable_automl_engine.training_engine.config.algorithms` | `automl_contracts.config.algorithms` for `AlgoCfg`, `AlgorithmsConfig`, `AlgorithmsConfigType`, `OversamplingCfg`, `OversamplingAlgorithm`; the direct `config.*` module is an internal/deprecated shim | `ALGO_PACKAGE_MAPPING`; `REMOVED_ALGORITHM_KEYS` is an internal contract symbol |
| `configurable_automl_engine.training_engine.config.phases` | `automl_contracts.config.phases`; the direct `config.*` module is an internal/deprecated shim | — |
| `configurable_automl_engine.training_engine.config.sanity_gate` | `automl_contracts.config.sanity_gate`; the direct `config.*` module is an internal/deprecated shim | `SanityGateMode` |
| `configurable_automl_engine.training_engine.config.complexity_guard` | `automl_contracts.config.complexity_guard`; the direct `config.*` module is an internal/deprecated shim | — |
| `configurable_automl_engine.training_engine.config.ensemble` | `automl_contracts.config.ensemble`; the stable shim re-exports `EnsembleCfg` and `EnsembleWeightMethod` | — |
| `configurable_automl_engine.feature_selection` | `automl_contracts.feature_selection` for `FeatureSelectionCfg`, `FeatureSelectionMethod`, `FeatureSelectionMode` | `FeatureSelector` |
| `configurable_automl_engine.preprocessing_presets` | `automl_contracts.preprocessing` for the scaling and outlier specifications, `PreprocessingPreset`, `PreprocessingOverride`, `AlgorithmClass`, `coerce_scaling`, `scaling_type`, `merge_preprocessing_overrides`, `ScalingType` (deprecated alias) | `ALGORITHM_CLASS_MAPPING`, `PRESET_BY_CLASS`, `resolve_preprocessing_preset`, `normalize_algorithm`, `requires_missing_indicator` |
| `configurable_automl_engine.outliers_presets` | `automl_contracts.preprocessing` for `NoOutliers`, `QuantileOutliers`, `IqrOutliers`, `ObjectOutlierSpec`, `StringOutlierSpec`, `OutlierSpec`, `NO_OUTLIERS`, `coerce_outliers`, `format_outliers` | — |
| `configurable_automl_engine.hpo.default_spaces` | `automl_contracts.search_space` for `SearchSpaceEntry`, `BaseDistribution`, `CategoricalSpace`, `NumericSpace`, `FloatSpace`, `IntSpace` | `DEFAULT_SPACES`, `align_*`, `compute_svr_epsilon_bounds`, `clip_search_space`, `normalize_hyperparameter_entry`, `infer_param_numeric_type` |
| `configurable_automl_engine.experiment.result` | `automl_contracts.result` for `AlgorithmRun`, `ExperimentResult`, `MetricDirection`, `RunPhaseAction`, `RunStatus`, `RunStepStatus` | `ScoreValue`, `ScoreValueOrNone` |
| `configurable_automl_engine.experiment` | `automl_contracts.result` for the result DTOs and enums | reporters, `ExperimentStore`, `Leaderboard`, `export_experiment` |
| `configurable_automl_engine.models` | No contract replacement | `create_model` and the HPO runtime helpers |
| `configurable_automl_engine.common.metrics` | `automl_contracts.metrics` for `AVAILABLE_METRICS`, `ALIAS_TO_SKLEARN`, `BUILTIN_METRIC_DIRECTIONS` and `to_sklearn_name` (internal helper; old path kept); `automl_contracts.custom_metrics` for `ERR_CUSTOM_NAME_INVALID` | `ERR_CUSTOM_NAME_COLLISION`, `reserved_metric_names`, `user_direction`, `is_error_metric`, `is_greater_better`, `get_scorer_object`, `oof_rmse`, `to_user_value` and the other runtime metric helpers |
| `configurable_automl_engine.common.custom_metrics` | `automl_contracts.custom_metrics` for `CustomMetricSpec`, `CustomMetricKind`, `ERR_CUSTOM_NAME_INVALID` | `validate_custom_metric_spec`, `natural_greater_is_better`, `build_custom_scorer` and the runtime scorer cache |
| `configurable_automl_engine.trainer` | `automl_contracts.errors` for `TrainingError` | `ModelTrainer`, `train_model` |
| `configurable_automl_engine.trainer_params` | `automl_contracts.errors` for `TrainingError` | The trainer parameter validation helpers |
| `configurable_automl_engine.tuner` | `automl_contracts.definitions` or the root for `WORST_SCORE_THRESHOLD` | `optimize`, `OptimizeResult`, `TrialStats`, the HPO exceptions, `HPO_WORST_SCORE` |
| `configurable_automl_engine.preprocessing` | `automl_contracts.definitions` or the root for `EncodingStrategy` | Runtime transformers and preprocessing helpers |
| `configurable_automl_engine.training_engine` | No contract replacement | `train_best_model`, `run_training`, `TrainingRun` |
| `configurable_automl_engine.training_engine.thread_pool` | No contract replacement | `run_parallel`, `run_parallel_outcomes` |
| `configurable_automl_engine.training_engine.component` | No contract replacement | `train_best_model`, `run_training`, `execute_phases` |
| `configurable_automl_engine.training_engine.experiment_facade` | No contract replacement | `AutoMLExperiment`, `ExperimentNotRunError` |
| `configurable_automl_engine.explain` | No contract replacement | `explain_permutation_importance`, `explain_shap`, `aggregate_to_original_features`, `render_importance_markdown` |
| `configurable_automl_engine.experiment.store` | No contract replacement | `ExperimentStore`, `RunSummary`, `DuplicateRunError`, `ExperimentStoreError` |
| `configurable_automl_engine.oversampling` | No contract replacement | `DataOversampler`, `oversample` and the public package names |

These engine APIs keep their old paths and are not part of the contract:
`read_config`, `train_best_model`, `TrainResult`, `AutoMLExperiment`, `ModelTrainer`,
`train_model`, `optimize`, `create_model`, `FeatureSelector`,
`DataOversampler`, `DEFAULT_SPACES`, reporters, `ExperimentStore`,
`export_experiment` and `explain`. The internal `load_config` helper is used by
the engine but is not a documented public entry point.

Re-export policy:

- the engine re-exports the contract symbols named in the migration matrix;
  import every other contract symbol from `automl_contracts` or the defining
  submodule;
- classes, enums and exceptions are the same objects (`is`); aliases and
  constants have equal values and types;
- direct imports from `training_engine.config.*` are de facto test paths, not
  public API: they are kept through compatibility shims and documented as
  internal/deprecated;
- `ScalingType` is a deprecated alias; use `StringScaling`;
- removing an old path is a MAJOR engine change, preceded by a deprecation
  period and recorded in the changelog with the replacement.

## Versioning and compatibility

`configurable-automl-contracts` has its own SemVer version and its own `contracts-v*` tags,
independent of the engine's `v*` tags. The version is static in
`configurable-automl-contracts/pyproject.toml`; `automl_contracts.__version__` is read from
the installed distribution metadata.

During `0.x`, potentially incompatible changes get a MINOR version and a
`BREAKING` changelog entry with a migration note; PATCH is reserved for
strictly compatible fixes. From `1.0.0`, incompatible changes require MAJOR.

Adding a value to an `Enum` or a closed `Literal` set is classified by its real
producer/consumer impact: a consumer that rejects an unknown value turns the
addition into a MAJOR change, not a harmless MINOR one. A new optional field
with a safe default is MINOR; a new required field, a removed value or a
changed type/semantics is MAJOR. Description-only or field-order-only schema
changes are PATCH; schema changes that break producers or consumers are MAJOR.

The engine declares `configurable-automl-contracts>=0.3.0,<0.4.0`:

| `configurable-automl-contracts` | `configurable-automl-engine` | Status |
|---|---|---|
| `0.3.x` | Releases declaring `>=0.3.0,<0.4.0` | Supported; compatibility is part of the release gate |
| `<0.3.0` | Any | Not supported |
| `>=0.4.0,<1.0.0` | The current engine line | Requires a new engine release with an updated range |
| `>=1.0.0,<2.0.0` | A future engine declaring `>=1.0.0,<2.0.0` | Supported after the policy and range update |

A combination outside the declared range is unsupported even if an import
happens to work. A contract change and the engine change that consumes it are
made in one PR: both builds run, the contract version is bumped by SemVer, the
engine range is updated atomically and the schema is regenerated. The contract
tests check the documented surface and the declared version range;
`CHANGELOG.md` is release documentation maintained in review, not by a test.
The full process is in the
[contract package guide](configurable-automl-contracts/README.md#changing-the-contract); the
registry requirements are in its installation section.

# Python API

## `train_best_model(config, df, target, model_path_override)`

`import configurable_automl_engine as caml; caml.train_best_model(...)`

The main entry point for the AutoML pipeline. Validates data, runs multi-phase hyperparameter optimization, selects the best algorithm, and saves the final model.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `config` | `str`, `Path`, `Config`, or `dict` | Configuration — path to YAML/JSON file, `Config` object, or dictionary. |
| `df` | `pd.DataFrame` | Input dataset. |
| `target` | `str` or `None` | Name of the target column. Defaults to `"target"`. |
| `model_path_override` | `str`, `Path`, or `None` | Alternative path to save the model. |

**Returns:** `TrainResult` — a `TypedDict` with the winner, its scores and
diagnostic reports; the runtime value is a plain `dict`. The always-present
keys are required and the run-dependent keys are `NotRequired`. See
[Training results](#training-results) for every key.

**Raises:** `TypeError` for unsupported config types; pydantic `ValidationError` (a subclass of `ValueError`) for structural config errors; `ValueError` for runtime config checks that need the installed environment (algorithm dependencies, hyperparameter compatibility, custom-metric imports and signatures, process/thread limits) and for unusable data (for example a missing or non-numeric target column); custom-metric runtime checks may raise a `pydantic_core.PydanticCustomError`; `RuntimeError` if no algorithm succeeds. The contract models alone perform only the structural part — see [Contracts package](#contracts-package-configurable-automl-contracts).

**Experiment result.** Alongside the dict, the full run history is assembled
into the `ExperimentResult` model (per-algorithm / per-phase records with raw
and user-semantic scores, trial statistics, phase and run timings, the
resolved validation settings, the circuit-breaker map, and the report
sections). `train_best_model` returns only the dict summary; a caller that
needs the full result calls [`run_training`](#run_trainingconfig-df-target-model_path_override)
and reads it from the returned `TrainingRun.experiment`. The model is a pure
serializable Pydantic model (`ExperimentResult.to_json()` /
`ExperimentResult.from_json()`); the winner, its user-semantic score and the
params are taken from the same sources as the dict keys `algorithm` /
`score` / `params`, so the two cannot diverge.

```python
from configurable_automl_engine import train_best_model

results = train_best_model(config=config, df=df, target="target")
```

---

## `run_training(config, df, target, model_path_override)`

`import configurable_automl_engine as caml; caml.run_training(...)`

Runs the full AutoML pipeline and returns the **caller-owned** outcome as a
frozen `TrainingRun` dataclass:

| Field | Type | Description |
|-------|------|-------------|
| `summary` | `TrainResult` or `None` | The dict result of a completed run (the same value `train_best_model` returns); `None` when the orchestration failed. |
| `experiment` | `ExperimentResult` | The full instrumented run result: per-algorithm / per-phase records (`runs`), the winner and its hyperparameters (`winner`, `winner_params`, `winner_score`), the disqualified algorithms, the timings and the resolved settings. A failed run carries `status: "failed"` and the error message. |
| `error` | `BaseException` or `None` | The orchestration error of a failed run, or `None` on success. |

`train_best_model` is a thin wrapper over this function: it returns
`summary` on success and re-raises `error` (the original exception, with its
traceback) on failure.

**Parameters:** the same as [`train_best_model`](#train_best_modelconfig-df-target-model_path_override).

**Returns:** `TrainingRun` — the summary, the full `ExperimentResult` and the
orchestration error. The result belongs to the call: a concurrent or
sequential run of another experiment never changes it, so a service with
several threads can train different algorithms at once and each caller reads
its own models, hyperparameters and scores.

**Raises:** `TypeError` for unsupported config types and `ValueError` for
unusable data (raised before the pipeline produces any result). An
orchestration failure (`RuntimeError`) does **not** raise: it is reported in
`error` with the failed `ExperimentResult` in `experiment`.

```python
from configurable_automl_engine import run_training

run = run_training(config=config, df=df, target="target")
for record in run.experiment.runs:
    print(record.algorithm, record.params, record.score, record.status)
print("winner:", run.experiment.winner, run.experiment.winner_params)
```

---

## `optimize(algo_name, X, y, request)`

`from configurable_automl_engine import optimize` (also available as `from configurable_automl_engine.tuner import optimize`).

Runs one hyperparameter-optimisation phase from a prepared `HpoRequest`. This is the single entry point of the tuner: every setting of the run lives in one frozen object, so there is no flat argument wall. `HpoRequest` declares the canonical defaults; a request passed here is used as-is.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `algo_name` | `str` | Algorithm name (e.g., `"random_forest"`). Must equal `request.algo_name`; a mismatch raises `ValueError`. |
| `X` | `np.ndarray` or `pd.DataFrame` | Feature matrix. |
| `y` | `np.ndarray`, `pd.Series`, or `pd.DataFrame` | Target vector. |
| `request` | `HpoRequest` | The complete settings of the run (see below). |

**`HpoRequest` fields** (`from configurable_automl_engine import HpoRequest`). The frozen dataclass is the single source of the defaults.

| Field | Type | Default | Meaning |
|-------|------|---------|---------|
| `algo_name` | `str` | — | Algorithm name. |
| `metric` | `str` | `"r2"` | Metric to maximize; may name a custom metric. |
| `custom_metrics` | `dict[str, CustomMetricSpec]` | `{}` | Custom metric declarations. |
| `n_trials` | `int` | `50` | Number of Optuna trials. |
| `validation_strategy` | `ValidationStrategy` or `str` | `"auto"` | Validation strategy (`"auto"`, `"train_test_split"`, `"k_fold"`, `"loo"`), same values and default as `general.validation_strategy`. |
| `n_folds` | `int` | `5` | Number of CV folds. |
| `n_repeats` | `int` | `1` | Repeated-split count; per-repeat scores are combined by `split_aggregation`. |
| `split_aggregation` | `str` | `"median"` | Per-repeat score aggregation (`"median"` or `"mean"`). |
| `train_test_split_test_size` | `float` | `0.2` | Hold-out size for `"train_test_split"`. |
| `random_state` | `int` or `None` | `42` | Seed of the data splits, the preprocessor and the model. |
| `sampler_seed` | `int` or `None` | `None` | TPE sampler seed; `None` falls back to `random_state`. |
| `space_overrides` | `Mapping[str, object]` or `None` | `None` | Search-space overrides keyed by algorithm name (callable or dict). |
| `user_hyperparameter_keys` | `list[str]` or `None` | `None` | Parameters set explicitly by the user for the complexity guard. |
| `limit_hyperparameters` | `bool` | `False` | Search only the parameters of `space_overrides`. |
| `complexity_guard` | `ComplexityGuardConfig` | `ComplexityGuardConfig()` | Adaptive complexity-guard settings. |
| `initial_params` | `dict[str, object]` or `None` | `None` | First enqueued trial (monotonicity anchor). |
| `previous_trials` | `list[FrozenTrial]` or `None` | `None` | TPE history transferred from the previous phase. |
| `preprocessor` | `TransformerMixin` or `None` | `None` | Ready preprocessor; takes precedence over the column lists. |
| `categorical_features`, `numerical_features` | `list[str]` or `None` | `None` | Column lists used to build the preprocessor. |
| `encoding` | `EncodingSettings` | `EncodingSettings()` | Categorical encoding and high-cardinality mode. |
| `preprocessing_override` | `PreprocessingOverride` or `Mapping` or `None` | `None` | Explicit per-algorithm preprocessing preset override. |
| `preprocessing_default` | `PreprocessingOverride` or `Mapping` or `None` | `None` | Run-level preprocessing preset override; per field it yields to `preprocessing_override`. |
| `winsorizer_exclude` | `list[str]` or `None` | `None` | Numerical columns excluded from winsorization. |
| `target_transform` | `TargetTransform` | `TargetTransform.none` | Target transformation applied inside the `model` step. |
| `target_transform_skew_threshold` | `float` or `None` | `None` | `|skew(y)|` threshold for the `"auto"` target-transform decision. |
| `feature_selection_cfg` | `FeatureSelectionCfg` or `Mapping` or `None` | `None` | Feature selection settings. |
| `oversampling` | `OversamplingSettings` | `OversamplingSettings()` | Oversampling settings. |
| `pruning` | `Mapping[str, object]` or `None` | `None` | Early-stopping settings. |
| `policies` | `InputPolicies` | `InputPolicies()` | Input-data diagnostics (`inf_policy`, `datetime_policy`, `drop_id_like_columns`). |
| `fit_best_model` | `bool` | `True` | Train the final model on all data after the search. |
| `phase_name` | `str` or `None` | `None` | Pipeline phase name used in log messages. |
| `collect_oof` | `bool` | `False` | Keep the out-of-fold predictions of every completed trial. |

The grouped settings (`EncodingSettings`, `OversamplingSettings`, `InputPolicies`) are defined in `common.settings`; their fields and defaults are the same ones the config exposes.

**Example:**

```python
from configurable_automl_engine import HpoRequest, optimize

request = HpoRequest(
    algo_name="random_forest",
    metric="r2",
    validation_strategy="k_fold",
    n_folds=5,
    n_trials=30,
)
result = optimize("random_forest", X, y, request)
```

**Returns:** `OptimizeResult` (a dataclass with `model`, `params`, `score`, `trials`, `complexity_guard`, `n_trials_evaluated`, `oof_predictions` and `trial_stats`) when the phase produced a valid result; `None` when **no trial of the current phase succeeded**. `model` is `None` when `fit_best_model=False`; otherwise it is the trained model with the best parameters. `trials` contains only the current phase's own Optuna trials (transferred `previous_trials` are excluded). `n_trials_evaluated` counts the phase's own completed trials. `trial_stats` is a `TrialStats` dataclass with the counters `n_trials`, `n_completed`, `n_pruned`, `n_failed` and `duration_seconds`, aggregated over the phase's own trials. In `'auto'` feature-selection mode `params` additionally contains the service key `use_feature_selection`, which is preserved between phases and consumed by the final fit; it is never passed to the model constructor. The worst-score sentinel is returned as `score` only when trials complete but all produce a non-finite metric.

**Raises:** `ValueError` when `algo_name` and `request.algo_name` disagree or when `n_trials` is invalid; `HyperoptError` when the algorithm has no search space and no `space_overrides` entry; `InvalidDataError` when `X` / `y` have an unsupported type, a size mismatch, or fail the input-data validation; `HPOHistoryError` when transferred trials are incompatible with the current space; `InvalidAlgorithmError` after repeated fatal trial failures.

---

## `create_model(algorithm, **hyperparams)`

`from configurable_automl_engine.models import create_model`

Creates a scikit-learn compatible regressor instance by algorithm name.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `algorithm` | `str` | Algorithm name from the [supported list](#algorithms-section) (e.g., `"random_forest"`, `"xgboosting"`), case-insensitive. |
| `**hyperparams` | `Any` | Hyperparameters passed to the estimator constructor. |

**Returns:** `RegressorMixin` instance.

**Raises:** `TypeError` if `algorithm` is not a string; `ValueError` for unknown algorithms or unknown hyperparameter names; `ImportError` for missing optional dependencies.

**Notes:** Hyperparameter names are checked like in the config validation: an unknown name raises `ValueError` listing the allowed parameters (`random_state` is the only exception — it is dropped for estimators that do not accept it, because the engine passes the run seed to every model). Sets `max_iter=10000` for SVR. Sets `kernel=RBF(1.0)` for GaussianProcessRegressor by default. Injects a fixed `random_state=42` into stochastic estimators (trees, forests, boosting, randomized linear models, XGBoost) unless the caller set `random_state` explicitly — an explicit value always wins. An explicit `random_state=None` (a truly random fit) is respected and produces a WARNING that the fit is not reproducible.

---

## `ModelTrainer`

`from configurable_automl_engine import ModelTrainer`

Orchestrator class for training, validation, and serialization of regression models.

The single constructor argument is a validated `TrainerSettings` object. Build it with `trainer_params.build_trainer_settings(TrainerConfig(...))`: `TrainerConfig` holds the raw fields (and the defaults) below, and `build_trainer_settings` validates them into the frozen `TrainerSettings` that `ModelTrainer` keeps. There is no flat `ModelTrainer(...)` keyword form.

```python
from configurable_automl_engine import ModelTrainer
from configurable_automl_engine.trainer_params import (
    TrainerConfig,
    build_trainer_settings,
)

settings = build_trainer_settings(
    TrainerConfig(algorithm="ridge", metric="r2", validation_strategy="k_fold")
)
trainer = ModelTrainer(settings)
```

The `TrainerConfig` fields that have a counterpart in the `general` config section have the same default as that config key.

> ⚠️ **Security — load model artifacts only from trusted sources.** `save()` and
> `load()` use `pickle` or `joblib`, and deserializing an artifact executes
> Python code stored in the file. Only load a `.pkl`, `.pickle` or `.joblib`
> file that you produced yourself or received from a party you trust; loading
> a file from an untrusted source can run arbitrary code in your process.
> `save()` writes a single self-contained artifact: a signature, a JSON header
> and the payload. The header records the payload kind, the serialization
> format, the payload size and its SHA-256 digest, the artifact format version
> and the engine and scikit-learn versions. `load()` reads the header first,
> checks the kind and the format version, warns about an engine/scikit-learn
> version mismatch and verifies the streamed payload digest **before**
> deserializing: a truncated, modified or foreign file (including a raw pickle
> without the container signature) raises `TrainingError`. The same applies to
> every artifact written through the container, including the ensemble bundle.
> The digest detects corruption; it does not make an untrusted file safe.
>
> An artifact can also be **signed** with an HMAC-SHA256 key: pass `hmac_key`
> (bytes) to `save()`/`load()`, or set `AUTOML_ARTIFACT_HMAC_KEY`. The
> signature covers the canonical header and the payload digest, so a modified
> header or a replaced payload is rejected even when the attacker recomputes
> the header digest. A signed artifact loaded without a key, an unsigned
> artifact loaded with a key, and a wrong key raise distinct `TrainingError`
> messages; the comparison uses `hmac.compare_digest` and runs before any
> deserialization. The key is never stored in the artifact or the
> configuration, and the library neither generates nor stores keys. Signing
> protects against substitution by a party who does **not** hold the key; it
> does not make loading a foreign artifact safe — for untrusted sources use a
> format that does not execute code on load (e.g. ONNX or skops).

**`TrainerConfig` fields:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `algorithm` | `str` | `"elasticnet"` | Algorithm name. |
| `hyperparams` | `dict` or `None` | `None` | Model hyperparameters. |
| `metric` | `str` | `"r2"` | Evaluation metric. |
| `custom_metrics` | `Mapping[str, CustomMetricSpec \| dict]` or `None` | `None` | Custom metrics that `metric` and `additional_metrics` may name; same fields and rules as [`general.custom_metrics`](#custom-metrics-custom_metrics). An invalid entry raises `TrainingError`. Stored with the model as declarations only. |
| `random_state` | `int` or `None` | `42` | Random seed. |
| `data_oversampling` | `bool` | `False` | Enable oversampling. |
| `data_oversampling_multiplier` | `float` | `1.0` | Oversampling multiplier. |
| `data_oversampling_algorithm` | `str` | `"random"` | Oversampling algorithm (`"random"`, `"smote"`, `"adasyn"`). |
| `data_oversampling_target_bins` | `int` | `8` | Number of quantile bins for the regression oversampling strategy (minimum 2). |
| `data_oversampling_add_noise` | `bool` | `False` | Add Gaussian noise to the numeric features of the oversampled data. |
| `data_oversampling_noise_level` | `float` | `0.01` | Noise intensity relative to the column standard deviation (must be > 0). |
| `serialization_format` | `SerializationFormat` | `pickle` | Save format. |
| `categorical_features` | `list[str]` or `None` | `None` | Categorical column names. |
| `numerical_features` | `list[str]` or `None` | `None` | Numerical column names. |
| `id_column` | `str` or `None` | `None` | ID column to exclude. |
| `encoding_strategy` | `str` | `"one_hot"` | Categorical encoding strategy: `"one_hot"`, `"ordinal"`, `"target"`, `"frequency"` or `"hashing"`. |
| `additional_metrics` | `Iterable[str]` or `None` | `None` | Additional (informational) metrics computed for the trained model with the same validation method as the main metric (hold-out split or the CV estimate — the fold mean for additive metrics, the pooled OOF value for non-additive ones — never a train score). Any iterable of strings is accepted (list, tuple, set, generator); names are normalized to lowercase. Stored in `additional_scores` after `fit()`. |
| `validation_strategy` | `str` or `ValidationStrategy` | `"auto"` | Validation strategy for the final model quality estimate, same default as `general.validation_strategy`: `"auto"`, `"train_test_split"` (one hold-out split), `"k_fold"` (CV fold mean) or `"loo"`. The engine path always passes the already-resolved strategy. |
| `n_folds` | `int` | `5` | Number of folds for `"k_fold"` (`>= 2`). |
| `test_size` | `float` or `int` | `0.2` | Hold-out size: a fraction in `(0, 1)` or an integer number of rows (like sklearn `train_test_split`). |
| `n_repeats` | `int` | `1` | Number of repeated validation splits (`>= 1`), same as `general.n_repeats`: with `R > 1` the base strategy is re-drawn with the deterministic seeds `random_state + r`; `1` keeps the single-split estimate. |
| `split_aggregation` | `str` | `"median"` | How the per-repeat estimates are combined: `"median"` (robust to one degenerate repeat) or `"mean"`. Used only when `n_repeats > 1`. |
| `preprocessing_override` | `dict` or `PreprocessingOverride` or `None` | `None` | Explicit override of the preprocessing preset. Partial or full overrides are supported; takes priority over the automatic class-based selection. Supported fields: `imputation_strategy`, `scaling`, `outliers` (a string shorthand or an object, same forms as in the config `preprocessing` block). |
| `high_cardinality_threshold` | `int` or `None` | `50` | Cardinality threshold for the automatic high-cardinality mode (`>= 0`). Columns with more unique values than the threshold are encoded with `high_cardinality_encoding` (default `"frequency"`); the rest use `encoding_strategy`. The mode is on by default, as in the engine config; set both parameters to `None` to disable it. |
| `high_cardinality_encoding` | `str` or `None` | `"frequency"` | Encoding strategy for high-cardinality columns (`"one_hot"`, `"ordinal"`, `"target"`, `"frequency"` or `"hashing"`). Must be set together with `high_cardinality_threshold`. |
| `hashing_n_components` | `int` | `16` | Number of binary columns per categorical column when `"hashing"` encoding is used (`>= 1`). Controls output dimensionality regardless of column cardinality. |
| `target_encoding_smoothing` | `float` | `20.0` | Smoothing parameter `m` of target encoding (`>= 0`). With `m=0` the raw per-category mean is used; larger values pull rare categories toward the global mean. |
| `target_encoding_fallback` | `float` or `None` | `None` | Fallback value for categories unseen in training under target encoding. `None` means the global target mean. |
| `inf_policy` | `str` | `"as_missing"` | Policy for infinite values (`±inf`) in numeric features during `fit()`: `"as_missing"` (default) — replace with NaN and log a WARNING listing the columns/counts; `"error"` — reject with `TrainingError` naming the columns. |
| `datetime_policy` | `str` | `"expand"` | Policy for datetime/timedelta columns during `fit()`: `"expand"` (default) — replace each column with derived numeric components (`year`, `month`, `day`, `dayofweek`, `hour` if non-zero) and log a WARNING listing the generated columns; `"drop"` — remove and warn; `"error"` — reject. |
| `drop_id_like_columns` | `bool` | `False` | Same as `general.drop_id_like_columns`. |
| `target_transform` | `TargetTransform` or `str` | `TargetTransform.none` | Same as `general.target_transform`: `"none"` / `"log1p"` / `"boxcox"` / `"yeo-johnson"`, the transformation of `y` inside the `model` step of `ModelTrainer.fit()`. GLM domain compatibility: with a non-`none` transformation the engine's target-domain guard validates GLM algorithms against the TRANSFORMED target before HPO. The `"auto"` value follows the engine's no-hold-out contract (every fit resolves its own method from its own `y_train` via `AutoTargetTransformer`, see [The `auto` mode](#target-transformation)); a direct standalone call with `"auto"` is rejected — pass an explicit method. |
| `target_transform_skew_threshold` | `float` or `None` | `None` | The `|skew(y)|` threshold of the fold-local `"auto"` resolution (must be > 0). `None` — the `AutoTargetTransformer` module default; only used when `target_transform` is `"auto"`. The engine forwards `general.target_transform_skew_threshold` here. |
| `feature_selection_cfg` | `FeatureSelectionCfg`, `dict` or `None` | `None` | Feature selection settings, same fields as [`general.feature_selection`](#feature-selection-feature_selection). `None` — disabled. |
| `feature_selection_active` | `bool` or `None` | `None` | Explicit on/off switch for feature selection (takes precedence over the mode in `feature_selection_cfg`); the engine passes the winner's `use_feature_selection` decision here. `None` — decided by the config. |
| `warn_id_like` | `bool` | `True` | Whether the ID-like WARNING is emitted during `fit()`. The engine path (via `prepare_dataset`) passes `False` so the diagnostics are not duplicated; standalone calls warn by default. |

**Key attributes:**

* `preprocessing_preset` — the resolved `PreprocessingPreset` (algorithm class, imputation strategy, scaling configuration, outlier handling) applied during `fit()`. Useful for observability and serialization.

**Key methods:**

* `ModelTrainer(settings)` — the single constructor; the validated `TrainerSettings` are used as-is (no defaults are filled in and no validation is repeated). Build them with `trainer_params.build_trainer_settings(TrainerConfig(...))`.
* `fit(X, y)` — Train the model with full preprocessing pipeline. The target is validated like at the engine entry point: a non-numeric or NaN/±inf target, or a constant one, is rejected with `TrainingError`.
* `predict(X)` — Make predictions on new data. Accepts the raw schema the model was trained on: datetime/timedelta columns expanded at training time (`datetime_policy="expand"`) are expanded the same way first (object-dtype date strings are parsed with `pd.to_datetime`), and extra columns (e.g. dropped ID-like ones) are ignored.
* `register_datetime_expansion(mapping)` — Record a datetime expansion applied upstream of `fit()` (used by the engine, which expands the data in `prepare_dataset`), so that `predict` re-applies it to raw data.
* `save(path, hmac_key=None)` — Serialize to disk as a single self-contained artifact container (signature, JSON header with the payload SHA-256 digest, payload). The write is atomic, so a failure never leaves a partial file or damages a previously saved artifact. With `hmac_key` (or `AUTOML_ARTIFACT_HMAC_KEY`) the header also carries an HMAC-SHA256 tag over the header and the payload digest.
* `load(path, hmac_key=None)` — Load from disk (class method). The container header is read first (kind and artifact format version checked, a version mismatch warned about), then the streamed payload digest is verified before deserialization; a missing signature, a truncated file, a modified payload or a mismatch raises `TrainingError`. The serialization format comes from the header, not from the file extension. With `hmac_key` (or `AUTOML_ARTIFACT_HMAC_KEY`) the header must be signed and its tag verified before the payload is read; a signed artifact loaded without a key is refused.

**Attributes after `fit()`:**

* `datetime_expansion_` — `dict[str, list[str]]`: source datetime/timedelta column → generated component columns; re-applied by `predict` (empty when nothing was expanded).
* `val_score` — value of the main metric computed on data the model has **not** been trained on: a hold-out split score (`train_test_split`) or the CV estimate (`k_fold`/`loo`) — the same validation method used by HPO to compare models. The CV estimate is the mean over folds for additive metrics and the pooled value over the out-of-fold vector for non-additive metrics (RMSE, MSE, R², nRMSE and their `neg_` aliases). With `n_repeats > 1` the per-repeat estimates are combined by `split_aggregation`. It is **not** a train score. Error-type metrics are returned as positive natural values (sign-corrected). When the pooled value is impossible (a scorer without the sklearn raw metric attributes, or no finite OOF pairs), the engine falls back to the per-fold mean and logs a WARNING once per algorithm and phase (e.g. an HPO phase name or the final fit).
* `additional_scores` — `dict[str, float]` with values of the configured additional metrics computed with the same validation method as `val_score` (empty if none were set); with `n_repeats > 1` they are aggregated by the same policy.
* `oof_score_` / `oof_predictions_` / `oof_coverage_` — the out-of-fold channel: with `n_repeats > 1` `oof_score_` is the median (or mean) of the per-repeat `RMSE_oof`, `oof_coverage_` is computed over the concatenation of all repeat vectors, `oof_predictions_` is the vector of the repeat whose `RMSE_oof` is closest to the aggregate (a representative diagnostic vector), and `oof_predictions_by_repeat_` holds every repeat's vector in memory: the Sanity Gate uses the repeats with a finite per-repeat `RMSE_oof` (a repeat invalidated as a whole is excluded) and aggregates circuits A/B and the circuit D gap ratio by the per-repeat median (peak memory therefore grows as O(R × N) while the vectors are retained; they are not persisted in the artifact, which keeps the scalar per-repeat statistics).
* `repeat_scores_` / `score_mean` / `score_median` / `score_std` — the per-repeat primary-metric values and their summary (`None` when `n_repeats = 1`).
* `oof_repeat_scores_` / `oof_score_std_` — the per-repeat `RMSE_oof` values and their standard deviation (`None` when `n_repeats = 1`). A repeat with non-finite predictions on a fold is invalidated as a whole: its primary/additional per-repeat values are NaN and its `RMSE_oof` is the worst-score sentinel `inf`, so the repeat is excluded from every aggregate.

### Categorical encoding

Categorical columns are encoded by a single shared preprocessor used both during HPO and final training. Five strategies are available via the `general.categorical_encoding` config key (or the `encoding` field of `HpoRequest` / `TrainerConfig`):

* `one_hot` (default) — each category becomes a binary column via `OneHotEncoder` with `sparse_output=True` (sparse one-hot). Unknown categories on prediction are ignored. The sparse encoder output keeps the preprocessed matrix in CSR storage whenever the total density is below `sparse_threshold` — this prevents the dense `n × n` float blow-up on high-cardinality/ID-like columns.
* `ordinal` — each categorical column becomes a single numeric column via `OrdinalEncoder` (categories ordered alphabetically). Unknown categories map to `-1`, so prediction never fails. Does not expand the number of columns but imposes an artificial ordering on categories.
* `target` — target encoding (`TargetEncodingTransformer`): each category is replaced by the smoothed mean of the target for that category, `(n_cat * mean_cat + m * global_mean) / (n_cat + m)`, where `m = general.target_encoding_smoothing`. All statistics are computed on the training part only, so no information from validation/test data leaks into the encoding — including cross-validation, where the preprocessor is refitted on every fold. To also avoid within-train leakage (a row's own target inflating its encoded feature, critical for high-cardinality columns with few rows per category), `fit_transform` uses cross-fitting: each training row is encoded with statistics computed on a fold that excludes it, while the full-sample statistics are fixed on the encoder for subsequent `transform` on new data. Categories absent from the training data map to `general.target_encoding_fallback` (default: the global target mean). One output column per input column.
* `frequency` — frequency encoding (`FrequencyEncodingTransformer`): each category is replaced by its relative frequency in the training data. Deterministic; unknown categories map to `0.0`. One output column per input column.
* `hashing` — feature hashing (`HashingEncodingTransformer`): each category is deterministically hashed (blake2b, salt derived from the random seed) into `general.hashing_n_components` binary columns per input column. The output dimensionality is fixed and independent of column cardinality — unlike one-hot, high-cardinality columns do not cause feature explosion. Unknown categories are hashed the same way, so prediction never fails. Hash collisions (different categories landing in the same column) are a documented limitation.

#### Sparse output of `hashing` and sparse one-hot

The hashing transformer returns a `scipy.sparse.csr_matrix` (COO→CSR, `nnz = n_samples * n_columns`, values `1.0`) instead of a dense `float64` matrix — exactly like sklearn's standard `FeatureHasher`. The default one-hot is sparse too (`OneHotEncoder(sparse_output=True)`): a unique-per-row ID column does not expand into a dense `n × n` float matrix per fold (≈3 GB at 20k rows). Building a dense `(n_rows, n_cols * n_components)` matrix would consume gigabytes of memory on real high-cardinality tables (OOM risk). `SplitCategoricalEncoder` is sparse-aware: parts are joined with `sp.hstack` when any encoder produces a sparse matrix.

Because `ColumnTransformer` uses the default `sparse_threshold=0.3`, its output becomes a `csr_matrix` whenever a sparse part is present and the total density is below the threshold; dense one-hot of a low-cardinality column stays dense (no behavior change). The models `gaussian_process_regression`, `isotonic_regression` and `ardregression` reject sparse input, so for them the preprocessor is automatically built with `force_dense_output=True` (`sparse_threshold=0.0`), returning a dense matrix (flag derived per algorithm by `models.requires_dense_input` in both `ModelTrainer` and `tuner.optimize`). `DataOversampler` handles sparse input as well: `random` oversampling stays sparse, while `smote`/`adasyn` convert the input to dense (they require dense distance matrices by nature).

The dimensionality and the storage format of the preprocessed matrix are logged at INFO level after each final fit: `preprocessed matrix: n × p (sparse/dense)` — the categorical expansion is always visible in the logs.

#### High-cardinality mode

The engine config, `ModelTrainer` and `tuner.optimize` enable the automatic high-cardinality mode **by default**: `general.high_cardinality_threshold=50` with `general.high_cardinality_encoding="frequency"`. Columns whose number of unique values strictly exceeds the threshold are encoded with `high_cardinality_encoding`, while the remaining categorical columns keep `categorical_encoding`. The split is computed at fit time from the training data only (via `SplitCategoricalEncoder`), so the decision never depends on validation/test observations. A threshold of `0` marks every non-empty column as high-cardinality; a threshold larger than every column's cardinality effectively disables the mode. To disable the automatic mode, set **both** `high_cardinality_threshold` and `high_cardinality_encoding` to `null`/`None` explicitly. Only the low-level building blocks `build_preprocessor`/`SplitCategoricalEncoder` keep `None` defaults (the mode is off unless both parameters are passed).

#### Low-level `build_preprocessor` inputs

The low-level building block `build_preprocessor` groups its related parameters into frozen dataclasses (importable from `configurable_automl_engine.preprocessing`):

* `ColumnGroups(feature_names, categorical_features, numerical_features)` — the full feature list and the categorical/numerical blocks.
* `EncodingPlan(encoding, random_state)` — the categorical strategy and the hashing seed.
* `HighCardinalityPlan(threshold, encoding, hashing_n_components)` — the automatic high-cardinality split (`threshold`/`encoding` must be set together).
* `TargetEncodingSettings(smoothing, fallback)` — the target-encoding smoothing and the unknown-category fallback.
* `OutputSettings(force_dense_output, add_indicator)` — dense output and missing-value indicators.
* `OutlierPlan(outliers, algorithm, winsorizer_exclude)` — the outlier spec, the algorithm context of the collapsed-column WARNING and the excluded numerical columns.

The numerical imputation strategy and the scaling spec stay flat arguments (`imputation_strategy`, `scaling`); all dataclasses are frozen and carry the documented defaults, so the same preprocessor is built as with the flat form.

#### Edge cases

* Columns with a single unique category or fully missing columns are handled without failures for all strategies (missing values are imputed with the most frequent category before encoding).
* NaNs in categorical columns are converted to strings and treated as ordinary categories.
* The automatic high-cardinality mode is on by default: threshold 50 + `"frequency"`. A saved model keeps the strategy parameters it was trained with.
* `target`/`frequency`/`hashing` encode columns before oversampling (the preprocessor step precedes the sampler step in the pipeline), so SMOTE/ADASYN always receive already-encoded numeric features.

### Target transformation

The `target_transform` setting of `ModelTrainer` (via `TrainerConfig`) and `general.target_transform` train the model on a transformed target and return predictions in the original scale. The transformation wraps the base regressor into a `TransformedTargetRegressor` — it is the **last** step of the pipeline: the `model` step itself becomes the wrapper, so the preprocessor, the feature selector and the oversampler all see the **original** `y` (SMOTER-style oversampling interpolates between existing target values, and the synthetic targets stay inside the transformation domain). The wrapper is rebuilt in every validation fold and in the feature-selection auto-check, so `val_score` measures the full wrapped pipeline.

With `general.target_transform` the engine applies the SAME transformation in every place that touches the target:

* every HPO trial pipeline (`tuner.optimize` / the engine's HPO phases) — the `model` step is wrapped, so the trials optimize the model trained on the transformed `y` (otherwise the selected hyperparameters would not match the final model);
* the final trainer (`persist_artifact`) and the outer hold-out trainer (`holdout_score`) — both receive `general.target_transform` via `ModelTrainer`;
* the pre-HPO target-domain guard of the GLM algorithms — validated against the TRANSFORMED target (see below).

Available values (enum `TargetTransform` in `common/definitions.py`):

| Value | Meaning | Requirements for `y` |
|-------|---------|----------------------|
| `"none"` (default) | No transformation; the `model` step stays the original estimator. | Any numeric `y`. |
| `"log1p"` | `log(1 + y)` forward, `expm1` inverse. | `min(y) > -1`. |
| `"boxcox"` | Box-Cox power transform (`PowerTransformer`, `standardize=True`). | `min(y) > 0` (strictly positive). |
| `"yeo-johnson"` | Yeo-Johnson power transform (`PowerTransformer`, `standardize=True`). | Any real `y`. |
| `"auto"` | The engine picks the transformation from the target skewness (see below). The decision point follows the estimation design: with a reserved outer hold-out the resolved method — never `"auto"` itself — is what the pipeline, the artifact metadata and the `ExperimentResult` carry; without a hold-out the placeholder reaches the trainers and every fold resolves its own method from its own `y_train` (the fitted `AutoTargetTransformer` carries `resolved_method_`). | Computed from `y`. |

Domain violations are rejected with a `ValueError` **before** any training: in the engine and in `tuner.optimize` the check (`validate_target_for_transform`) runs once before the first HPO trial, in a standalone `ModelTrainer.fit()` — at the start of the fit. The message names the method, the found minimum and suggests `yeo-johnson` as the unrestricted alternative.

**The `auto` mode.** With `general.target_transform: "auto"` the engine resolves the placeholder into a concrete method from the target skewness (`resolve_target_transform` in `preprocessing/target_transform.py`):

* `|skew(y)| > general.target_transform_skew_threshold` — the target is considered skewed and receives `"log1p"` when `min(y) > -1` (the domain of `log1p`), otherwise `"yeo-johnson"` (any real `y`);
* `|skew(y)| <= general.target_transform_skew_threshold` — the (almost) symmetric target keeps `"none"`.

**The decision point follows the estimation design.**

*With a reserved outer hold-out* (`holdout_fraction` a fraction, or `"auto"` on data with ≥ 100 rows) the decision is made exactly once, at the start of data preparation — after the hold-out is split off, before the first HPO trial and before the GLM target-domain guard (which therefore checks its domains against the target the trials will actually train on). The decision sample is the TRAIN part of the split, so the hold-out target values never influence how the pipeline is built. The resolved method is written back into the run configuration, so every later stage — the HPO trials, the finalists, the final and hold-out trainers, the artifact metadata (`artifact_metadata_["target_transform"]`) and the `ExperimentResult` (`config["general"]["target_transform"]`) — reports the concrete method and `"auto"` never leaks into the pipeline or the artifacts. The decision is announced at INFO level with the found skewness, the threshold and the chosen method.

*Without a reserved outer hold-out* (`holdout_fraction: null`, or `"auto"` on data below the auto-holdout threshold) a global decision before the cross-validation would be a leak: the full `y` is then the union of the internal CV folds' train and validation parts, so the validation-fold target values would influence the choice of the transformation — and the same rows would later be used to score the pipeline that choice built (the BBC-CV honest estimate evaluates the whole collected trial pool on those folds, so the leak would be especially damaging there). The engine therefore does NOT decide globally in this mode: the `"auto"` placeholder stays in the configuration and reaches the HPO trials, the finalists and the final trainer, where EVERY fit (every CV fold's train part included) resolves its own method from its own `y_train` via `AutoTargetTransformer` (`preprocessing/target_transform.py`). The values a fold is scored on can never influence the method that fold trains with. The config snapshot, the trainer settings and the artifact metadata honestly report the `"auto"` placeholder in this mode; the fitted `AutoTargetTransformer` inside the artifact carries the method its fit resolved (`resolved_method_`), and the per-fold resolution is announced at INFO level.

Passing `"auto"` directly to `ModelTrainer` / `tuner.optimize` is rejected with an explicit error — the strict public contract: the automatic choice is an engine-level feature (it needs the target), not a trainer setting. The engine's no-hold-out mode is the single documented exception (its trainers receive the placeholder deliberately, through the internal `allow_auto` channel). `tuner.optimize` accepts an explicit method; `"boxcox"` is never chosen by the `auto` mode (no skewness-based reason to prefer it over `yeo-johnson`, which has no domain restriction).

**Known simplification — the skewness sign is ignored.** The rule keys on the skewness magnitude, not its sign. `"log1p"` is optimal for the common right-skewed target, but for a strongly LEFT-skewed target with `min(y) > -1` it can increase `|skew|` further, while `"yeo-johnson"` would typically symmetrize better. The sign-aware choice (`skew > +thr → "log1p"`, `skew < -thr → "yeo-johnson"`) is a possible future refinement; today the behavior is deterministic and documented — users who need the sign-aware behavior set an explicit method.

**Degenerate targets.** A constant or otherwise degenerate `y` has an undefined sample skewness (scipy returns NaN); `resolve_target_transform` resolves such input deterministically to `"none"` instead of relying on the NaN comparison. In the engine this point is unreachable — the standard constant-target check rejects the data earlier — the guard makes the public function predictable on any input.

**Interaction with GLM algorithms.** GLM losses have a restricted target support (`gammaregressor`: `y > 0`, `poissonregressor`: `y >= 0`, `tweedieregressor`/`glm`: depends on `power`). With a concrete non-`none` `target_transform` the loss is applied to the TRANSFORMED `y`, so the pre-HPO target-domain guard checks the transformed target (`y_eff = TargetTransformer(target_transform).fit_transform(y)`). Because `"boxcox"` and `"yeo-johnson"` (`standardize=True`) both standardize the transformed values, `y_eff` typically spans negative values even for a strictly positive original target — `gammaregressor` (and `poissonregressor` when `min(y_eff) < 0`) is then disqualified before HPO, and the reason states that the domain was checked after the transformation. A transformation domain violation itself (e.g. `"boxcox"` on a target with zeros) is raised once, before the first trial. With `"auto"` in the no-hold-out mode the guard checks the UNTRANSFORMED `y` (no concrete method has been decided yet, and the fold-local resolution cannot assume one): a GLM whose loss domain rejects the original `y` is disqualified up front; a GLM that survives the untransformed check but fails on a transformed fold (e.g. `gammaregressor` with a `yeo-johnson` fold resolution) is penalized by the ordinary HPO failure policy.

**Clipping (inverse transform).** After `fit` the transformer remembers the transformed train range (`t_min_`/`t_max_`); `inverse_transform` clips its input into `[t_min_ - m, t_max_ + m]`, `m = clip_margin * (t_max_ - t_min_)` (`clip_margin=0.5` by default; the margin equals `clip_margin` itself for a zero-range target) before inverting, and the output is additionally clipped into the original train range expanded by the same relative margin. Both bounds matter for extrapolation: a linear model extrapolating in log space would otherwise produce `expm1(inf)` at prediction time, and a power transform (a negative Yeo-Johnson lambda in particular) can return NaN beyond the domain of its inverse formula even for a clipped input. `predict` always returns finite values. The number of clipped values is logged at DEBUG level. Because of the clipping the inverse transformation is intentionally inexact outside the train range, so the wrapper is created with `check_inverse=False`.

**Edge cases.** A constant target is rejected by the standard target validation before training; for a defensive direct use of `TargetTransformer` a constant `y` fits `yeo-johnson` with `standardize=False` and raises a clear `ValueError` for `boxcox`. `isotonic_regression` works with the wrapper too — the transformation sits after the `isotonic_selector` step.

**Bias warning.** After back-transformation from log scale a prediction corresponds to the conditional **median** of the target rather than its conditional mean (`exp(E[log y])` underestimates `E[y]`). MAE/MAPE typically improve with the transformation; RMSE can get worse.

---

## `run_parallel(task, ...)`

`from configurable_automl_engine.training_engine.thread_pool import ParallelTask, run_parallel`

Executes a function in parallel across multiple workers (threads or processes) with shared memory and disk persistence support.

The callable and its argument sequences are grouped into a `ParallelTask`
(`run_parallel(task, ...)`); the remaining arguments are the scheduling and
transport options.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `task` | `ParallelTask` | — | The callable and its argument sequences to run (see below). |
| `max_workers` | `int` or `None` | `None` | Max worker count (defaults to CPU count). |
| `mode` | `str` | `"threads"` | `"threads"` or `"processes"`. Any other value raises `ValueError`. |
| `timeout` | `float` or `None` | `None` | Global timeout in seconds for the whole batch. Used only in `"processes"` mode (hard: the workers are terminated). A task still running when it expires is `timed_out`, a task that has not started yet is `cancelled`. `None` — no limit. In `"threads"` mode it is ignored with a warning — a running Python function cannot be interrupted, so a soft timeout did not save time and only discarded ready results. |
| `task_timeout` | `float` or `None` | `None` | Per-task timeout in seconds, counted from the task's real start in the worker (the time spent in the queue does not count). A task that never starts is bounded by `submit + task_timeout + queue_budget`, `queue_budget = ceil(n_tasks / max_workers) * task_timeout`. When a task times out, its worker is terminated and the pool is restarted for the remaining tasks; a healthy task that was in flight at that moment is resubmitted from scratch. While tasks have not started, the wait loop polls every `POLL_INTERVAL` (0.5 s). Used only in `"processes"` mode. In `"threads"` mode it is ignored with a warning. |
| `shared_args_indices` | `list[int]` or `None` | `None` | Indices of DataFrame args to share via shared memory. Data is passed positionally and the index is NOT transferred (the worker always receives a `RangeIndex(0, n)`); worker code must not align `X`/`y` by index. When the free space of the shared-memory file system is insufficient (in Docker/Kubernetes `/dev/shm` defaults to 64 MB), the frame is automatically routed through the disk cache (Parquet, falling back to the system temp directory) or pickle instead of crashing the process with a Bus error (SIGBUS, exit 135). |
| `disk_args_indices` | `list[int]` or `None` | `None` | Indices of DataFrame args to persist to disk. |
| `shutdown_grace_period` | `float` | `5.0` | When workers are terminated (a timeout, a crash, an error, an interrupt), the seconds between SIGTERM and SIGKILL (`"processes"` mode only). |
| `mp_context` | `str`, `multiprocessing` context or `None` | `None` | The start method of the worker processes: `"forkserver"`, `"spawn"`, `"fork"` or a context object. `None` uses the engine default: **`"forkserver"` where the platform has it (Linux, macOS), otherwise `"spawn"` (Windows)** — the same on every supported Python version. Reason: `fork` copies a multi-threaded parent (pandas, BLAS, the executor's own threads) and can deadlock the child; Python 3.12+ warns about it and Python 3.14 made `forkserver` the POSIX default. Pinning the method keeps 3.11–3.14 consistent. Cost: the workers do not inherit the parent's memory, so patches made in the parent process do not reach them, and the function's module must be importable by name. To keep the worker start fast, the fork server preloads numpy/pandas and the function's module once per process. The queue deadline of a task (see `task_timeout`) also covers the worker start-up. |

`ParallelTask` is a frozen dataclass:

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `func` | `Callable` | — | Function to execute. In `"processes"` mode it must be picklable by reference (a module-level function). |
| `args_seq` | `Iterable[Sequence]` or `None` | `None` | Sequence of argument tuples. `None` means **one call without arguments**; an empty sequence (`[]`) means **zero tasks**: `func` is never called and the result is `[]`. |
| `kwargs_seq` | `Iterable[Mapping]` or `None` | `None` | Sequence of keyword argument dicts (same length as `args_seq`). |

**Returns:** `list[Any]` — results in the same order as inputs. A task that failed, timed out, crashed its worker or was cancelled returns `None`.

**Crash recovery (`"processes"` mode).** When a worker process dies (`os._exit`, a signal, a segfault in a C extension, the OOM killer), only its task is lost. The task is found by the PID of the worker that ran it and the worker's exit code; the pool is restarted and every unfinished task is resubmitted. A task that crashes its worker `MAX_CRASH_ATTEMPTS` times (2) is given up on (`crashed`), so the run always terminates.

**Fallback to threads.** The batch falls back to `"threads"` mode only when nothing has run yet: the process pool cannot be created, or the payload transport cannot be set up. A `WARNING` is logged, saying that the timeouts are dropped. Once tasks have been submitted nothing is ever rerun in threads: an infrastructure failure (for example, the replacement pool cannot be created after a timeout) marks the unfinished tasks as failed and keeps the finished results; a programming error (`TypeError`, `AttributeError`, ...) propagates after cleanup.

**Logging.** The log records of the worker processes are forwarded to the parent process and handled by the parent's handlers (the `general.log_to_file` file, the console), with every start method: with `forkserver` and `spawn` the workers do not inherit the parent's logging configuration. The levels configured in the parent apply in the workers too.

**The main script.** With `forkserver` and `spawn` the worker processes import the main script again, so a script must guard its top-level code with `if __name__ == "__main__":` (see "A script that uses `parallel_mode: \"processes\"`" in the configuration section). When the pool fails for that reason, the error message names the guard.

**Cleanup.** The shared-memory segments, the disk-cache temp files and the start-signal segments created by the run are removed on every exit path: success, timeout, crash, exception and `KeyboardInterrupt` (which is re-raised).

**Outcomes.** The engine itself calls the internal `run_parallel_outcomes(...)` (same task and scheduling options), which returns a `TaskOutcome` per task: `status` (`ok` / `failed` / `timed_out` / `crashed` / `cancelled`), `value`, `error` (exception type and message), `attempts` and `duration`. An algorithm whose HPO worker did not return is listed in `disqualified_algorithms` with the reason, e.g. `"timed out after 600 s"`, `"worker process crashed (exit code -9)"` or `"failed: ValueError: ..."`.

---

## `train_model(cfg_or_algo, metric_or_testsize, params_or_metric, ...)`

`from configurable_automl_engine.trainer import train_model`

Facade function for training a single model. Accepts either a config dictionary or positional arguments.

**Parameters:**

| Parameter | Type | Description |
|-----------|------|-------------|
| `cfg_or_algo` | `dict` or `str` | Config dict or algorithm name. |
| `metric_or_testsize` | `str` or `float` | Metric name or test size. |
| `params_or_metric` | `dict` or `str` | Hyperparameters or metric name. |
| `X` | `Any` | Feature matrix. |
| `y` | `Any` | Target vector. |
| `enable_logging` | `bool` | Enable result logging. |
| `random_state` | `int` or `None` | Random seed. |
| `log_path` | `str`, `Path`, or `None` | Log file path. Used only when `enable_logging=True`: file logging is initialized via `setup_logging` (one file handler per process — the first path wins), and the training-result message and library logs are written to this file. In the config-dict branch the `log_path` key takes precedence over this argument, except when present with a `None` value (falls back to the argument). |
| `feature_selection_cfg` (keyword-only) | `FeatureSelectionCfg`, `dict`, or `None` | Feature selection config (method, percentile, `min_features`, etc.). In the config-dict branch the `feature_selection_cfg` key takes precedence; a key present with a `None` value is treated as unset and falls back to this argument; `None` means `FeatureSelectionCfg()` (`mode='disabled'`). |
| `feature_selection_active` (keyword-only) | `bool` or `None` | Explicit feature selection activity flag (takes precedence over the config mode). In the config-dict branch the `feature_selection_active` key takes precedence; a key present with a `None` value is treated as unset and falls back to this argument; non-bool values are rejected by `ModelTrainer`; `None` defers the decision to the config. |

**Returns:** `float` — validation metric value computed on hold-out data (or the CV estimate: the fold mean for additive metrics, the pooled OOF value for non-additive ones) with the `ModelTrainer` validation strategy — an honest out-of-sample estimate, not a train score.

---

## `Reporter`, `JSONReporter`, `MarkdownReporter`, `CompositeReporter`

`from configurable_automl_engine.experiment import Reporter, JSONReporter, MarkdownReporter, CompositeReporter`.

The reporter framework: pure consumers of the `ExperimentResult` model (see [Training results](#training-results)) — they never reach into the training engine and never import MLflow. A reporter's `report(result)` produces one artifact and returns it: a file path (`Path`) for a file reporter, a rendered text (`str`) for a text reporter.

**`JSONReporter(path, *, indent=None)`** — writes the full experiment snapshot (config, per-run records, winner, honest scores) to a JSON file. The payload is produced by the model itself (`model_dump(mode="json")`), so numpy scalars, `Path`, enums and datetimes arrive already normalized to JSON types. Policies: the write is atomic (a temp file in the destination directory is renamed into place — a failure never leaves a partial file and never corrupts an existing report); missing parent directories are created; an existing file is overwritten (the last report wins); the file is UTF-8 with `ensure_ascii=False` (unicode labels stay readable) and gets the ordinary file-creation permissions (umask-based, not the private mode of the temp file). A value smuggled past the model validation raises `TypeError` naming the offending fields, with the destination untouched. The JSON parses back into a dict equivalent to `result.model_dump(mode="json")`, and `ExperimentResult.from_json()` restores an equal model.

**`MarkdownReporter(*, include_config=True)`** — renders a human-readable Markdown document: the run metadata (run id, status, metric with its direction, validation, hold-out size), the outcome (winner, its user-semantic score, the best params), the honest score estimates (`holdout_score` / `bbc_score` / `oof_score` labeled with their semantics, next to the optimistic selection score), the leaderboard (the `build_leaderboard` ranking table), the per-run details (status, score, best params, trials, the failure/disqualification reason) and the failure message. With `n_repeats > 1` the winner score and the OOF estimate are rendered as `aggregate ± std` with the repeat count/aggregation policy. The Sanity Gate section reports the winner's `RMSE_oof` spread and, when the gate records per-repeat circuit aggregates, labels the diversity/unique ratios and generalization gap as medians of the per-repeat values; otherwise it states that the circuit values come from one representative OOF repeat. A missing or non-finite statistic renders as `n/a` instead of failing the report; with repeated validation a missing spread renders as `aggregate ± n/a`. With `n_repeats = 1` the report uses the scalar view. The configuration snapshot is embedded as a collapsed `<details>` JSON block (`include_config=False` omits it). Table cells escape `|` and line breaks, so arbitrary names and parameters cannot break the table.

**`CompositeReporter(reporters)`** — runs several reporters in one call (the single registration point of a run): the reporters run in registration order, the call returns the tuple of their artifacts (empty for no reporters). The first reporter failure propagates (fail fast); the artifacts of the already-run reporters stay produced.

**Returns (JSONReporter):** `Path` — the written report file. **Returns (MarkdownReporter):** `str` — the Markdown document. **Returns (CompositeReporter):** `tuple` — the artifacts of the individual reporters.

## `MLflowReporter` (optional extra `[mlflow]`)

`from configurable_automl_engine.experiment import MLflowReporter`. Requires the optional extra: `pip install 'configurable-automl-engine[mlflow]'`.

The MLflow tracking adapter: logs the metrics, the parameters, the tags and the artifacts of one finished `ExperimentResult` into an MLflow run. It is the only component of the package that knows about MLflow — the `mlflow` import happens lazily, inside the adapter's `report` call (guarded by `is_installed`), so installing and importing the package without MLflow is unaffected and the engine core (`training_engine/`, `hpo/`, `tuner.py`) never touches MLflow.

**`MLflowReporter(*, nested=False, log_artifacts=True, artifact_prefix="experiment")`**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `nested` | `bool` | `False` | Run policy. `False` — log into the caller's active run (`mlflow.start_run()`); without an active run a `MLflowReporterError` is raised (the run placement is the caller's decision). `True` — start a nested run per `report` call, named after the experiment `run_id`; without an active parent the run is promoted to top level (MLflow's own semantics). |
| `log_artifacts` | `bool` | `True` | Also log the three text artifacts: the leaderboard table (`leaderboard.txt`), the JSON snapshot (`report.json`) and the Markdown report (`report.md`). |
| `artifact_prefix` | `str` | `"experiment"` | The directory prefix of the artifacts inside the run. |

**What is logged:**

* tags — the experiment `run_id`, the status, the metric name/direction (sklearn and user semantics), the label and the engine version, the failure message for a failed run;
* metrics — `automl.winner_score_<metric>`, the honest estimates (`automl.holdout_score_<metric>`, `automl.bbc_score_<metric>`, `automl.oof_score_<metric>`), `automl.duration_seconds`, the per-algorithm scores (`automl.score.<algorithm>.<phase>`) and `additional_metrics` (`automl.additional.<name>`);
* params — the run settings (metric, validation, folds, random state) and the best hyperparameters (the winner's as `automl.param.<key>`, the per-phase ones as `automl.param.<algorithm>__<phase>.<key>`, nested mappings flattened with a dot).

**Policies:**

* **failure policy** — a tracking-server failure (connection error, timeout, any MLflow API exception) never fails the experiment: the error is logged as a WARNING and `report` returns `None` (the "reported-failed" artifact). Usage errors still raise `MLflowReporterError`: a missing `mlflow` installation (the message names the `[mlflow]` extra) and a missing active run with `nested=False`. A failure mid-report leaves a *partial* run — the logging order is tags → metrics → params → artifacts, so a `log_params` failure keeps the tags and metrics but loses the params and artifacts; the WARNING names the failure, and the re-reporting policy (below) is the remedy;
* **metric sanitization** — NaN/±inf values (MLflow rejects them; `additional_metrics` may carry a NaN from sklearn) are skipped with a WARNING; the experiment's own score fields cannot be non-finite (the model validation rejects them);
* **parameter keys** — per-phase parameters are prefixed with `<algorithm>__<phase>`, so identical hyperparameter names across phases (an HPO refine of the same space) never collide (a re-logged different value would fail the MLflow run). The separator is `__` (not `:`): MLflow's parameter-name validation regex for Windows (`^[/\w.\- ]*$`) rejects a colon, which would make `log_params` raise `INVALID_PARAMETER_VALUE` on Windows and — per the failure policy — degrade the whole report to a warning. Both the phase segment and the flattened parameter sub-keys are additionally clamped to a head/tail budget (`...` in the middle): MLflow rejects an entity key over 250 characters (`MAX_ENTITY_KEY_LENGTH`), and an unconstrained user-configured phase name would otherwise fail `log_params` the same way. The truncation marker is ASCII `...` — the unicode ellipsis `…` fails MLflow's name-validation regex itself. As a final guard the *composed* key (prefix + algorithm + phase + sub-key) is clamped to the limit too — the segment budgets alone do not bound the sum of the parts;
* **autolog** — the reporter logs only experiment-level metrics/params under `automl.*` keys: an `mlflow.sklearn.autolog()` active in the caller's run does not conflict (its step-level training metrics are separate keys); the reporter never calls autolog itself;
* **re-reporting** — with `nested=True` every `report` call opens a fresh nested run, so the same result can be reported repeatedly (each call is its own MLflow run). With `nested=False` the data goes into the one active run: re-reporting the *same* result is safe (identical tag/param values are idempotent in MLflow and metric re-logs are appended as extra steps), but re-reporting a *different* result into the same run overwrites the `automl.*` param keys — prefer one active run per `ExperimentResult` (or `nested=True`).

**Returns:** `str` — the MLflow run id the data was logged into, or `None` when the tracking failed (see the failure policy).

```python
import mlflow

import configurable_automl_engine as caml
from configurable_automl_engine.experiment import MLflowReporter

run = caml.run_training(config=config, df=df, target="target")  # the engine run
result = run.experiment  # the ExperimentResult of this call

with mlflow.start_run(run_name="my-experiment"):
    MLflowReporter().report(result)          # into the active run
    # or: MLflowReporter(nested=True).report(result)  # a nested run per result
```

---

## `explain()` — interpretability of the best model

`from configurable_automl_engine.explain import explain_permutation_importance, explain_shap, aggregate_to_original_features, render_importance_markdown`. Facade method: `AutoMLExperiment.explain(...)` after `run()`.

Interpretation of the winner pipeline. Two computations, one per call:

* **`method="permutation"`** (default) — permutation importance (sklearn `permutation_importance`, no new dependencies): the mean change of the experiment metric when one feature is shuffled. Computed via `trainer.predict` on the **raw** (pre-pipeline) columns — one estimate per original data column regardless of the internal encoding/selection. Requires `y` (the metric needs the true values); the run's training data is used by default.
* **`method="shap"`** — mean absolute SHAP contributions (optional extra `[shap]`, `pip install 'configurable-automl-engine[shap]'`; import-guard via `is_installed`, and when the package is missing an `ExplainNotAvailableError` naming the extra is raised, not a bare `ModuleNotFoundError`). By default the per-component values are aggregated to the original columns (one-hot/hash component → source by name from `get_feature_names_out`); `post_preprocessing=True` returns them under the pipeline column names instead. The target is not used.

**Feature-name semantics.** Permutation importance: the original data columns (columns expanded from datetime act as standalone features; columns dropped by the pipeline — uninformative/ID-like ones — get zero importance). SHAP (`post_preprocessing=True`): the `get_feature_names_out` names — `cat__<col>`/`num__<col>`/`remainder__<col>`, one-hot appends the category (`cat__col_value`), hashing inserts a second separator (`cat__col__h0`); the aggregated view is the original columns. Unmatchable components (fallback names `xN`) are not attributed (a WARNING reports their total mass).

**Frame schema and datetime.** The datetime expansion recorded on the trainer (`datetime_policy: 'expand'`) is applied to the explanation frame **automatically** — both on the facade default path and on an explicit `X` (in both methods): a raw frame with the original datetime column is a legitimate input, the components (`ts_month` …) appear on their own. A frame with neither the source nor the components is rejected with `ExplainNotAvailableError` listing the missing columns. SHAP explains the model over the **full** post-preprocessing matrix: the sampler (`DataOversampler`) and the column reducers (`feature_selector`, `isotonic_selector`) are excluded from the transform chain — the reducers are applied on the model side by an adapter, so components are named and attributed to the original columns regardless of the active selection. Target alignment is checked explicitly: a Series is aligned by index (missing labels → a definite error), a positional target by length (a mismatch → a definite error, no silent truncation); `n_features`/`n_rows` are counted over the features and rows actually evaluated.

**Data semantics.** The importance is computed on the run's training rows: the final artifact is trained on all data (including the rows of a reserved hold-out — see `general.holdout_fraction`), so those rows are in-sample for it. Pass `X`/`y` explicitly to explain a different sample (for example, the held-out rows). The baseline metric (`baseline_score`) is converted to user semantics (positive RMSE/MAE, a "clean" R²); custom metrics must be registered in the process (the trainer does it in `fit()`).

**Resources.** `max_rows` (default 5000) — the row budget: large data is deterministically sampled (`random_state=0`); the permutation cost is `n_repeats × n_features` predictions, SHAP grows with both rows and features. Non-finite importance values (NaN/±inf) are replaced with `0.0` with a WARNING, so sorting and consumers keep working. Constant features correctly produce zero importance. An empty frame / no features / a model without a pipeline / a schema mismatch / an unknown `method` — `ExplainNotAvailableError`; before `run()` — `ExperimentNotRunError`.

**Sparse data.** The matrix after preprocessing may be sparse (one-hot/hashing) — permutation importance on a raw DataFrame works through the pipeline and supports both representations; some models (GPR/Isotonic/ARD) require dense — their pipeline is built with `force_dense_output` (see `models.SPARSE_UNSUPPORTED_ALGORITHMS`).

**Return value.** A structured result: `PermutationImportanceResult` (importances sorted descending — `FeatureImportance(feature, importance_mean, importance_std)`, `baseline_score`, `metric_user`, `n_rows`, `n_features`, `data_semantics`) or `ShapFeatureImportance` (`importances`, `post_preprocessing`, `baseline_prediction` — the mean prediction). With `markdown=True` (default) — a tuple `(importance, str)` where the second element is a ready Markdown section (`## Feature importance (...)` with a table and the baseline line) for embedding into a report.

**Storing the result on the run.** Every successful `explain()` call stores a JSON-safe payload of the result in `ExperimentResult.explanations` (the method, per-feature importances, the baseline and the computation metadata) — the last call wins: repeated calls with a different `method` (`permutation`/`shap`) or a different budget overwrite the stored payload. The values are plain numbers (`float`, no numpy types), the payload survives a JSON roundtrip and reaches the reports (`MarkdownReporter` renders the importance section) and the export bundle (`<run_id>_explain.json`). Until `explain()` has been called the field is `None`; a payload-storage failure (for example, on a manually modified result that rejects the payload) is logged as a WARNING and does not mask the call outcome.

```python
experiment = AutoMLExperiment(config, df, target="target")
experiment.run()
importance, section = experiment.explain()                     # permutation + Markdown
importance, section = experiment.explain(n_repeats=10)         # finer, costlier
per_component  = experiment.explain(method="shap",             # requires extra [shap]
                                    post_preprocessing=True)
```

---

## `AutoMLExperiment` (object API)

`import configurable_automl_engine as caml; caml.AutoMLExperiment(...)`

An object facade over a single engine run — the central entity of an experiment. It binds the configuration, the data and the run history: `run()` performs the full training cycle and registers the result in the store, the other methods expose the facets of a completed run.

```python
experiment = caml.AutoMLExperiment(config, df, target="target")
experiment.run()
experiment.leaderboard(print_table=True)
experiment.best_model().predict(X_new)
experiment.report()          # Markdown to stdout + a JSON snapshot next to the model
experiment.export("out/")    # a bundle of the run artifacts
experiment.explain()         # feature importance of the winner model
```

**Constructor:**

| Parameter | Type | Default | Description |
|----------|-----|---------|----------|
| `config` | `str`, `Path`, `Config` or `dict` | — | Configuration: a YAML/JSON path, a `Config` object or a dict — the same forms `train_best_model` accepts. |
| `data` | `pd.DataFrame` | — | Input dataset. Validated and snapshotted at `run()` time (see "Data snapshot" below). |
| `target` | `str` or `None` | `None` | Name of the target column (default `"target"`). |
| `store` | `ExperimentStore` or `None` | `None` | Run-history store; `None` creates a private in-memory store. |
| `store_path` | `str`, `Path` or `None` | `None` | Path of the JSONL history file: every `run()` result is appended to the file, the history is restored at construction. Ignored when an explicit `store` is passed. |
| `label` | `str` or `None` | `None` | Human-readable run label; attached to the `ExperimentResult` and visible in the reports. |
| `model_path_override` | `str`, `Path` or `None` | `None` | Alternative model save path (forwarded to the engine; the configured `general.path_to_model` is the default). |

**Methods:**

* `run() -> ExperimentResult` — performs the full training cycle (delegates to the instrumented `train_best_model`), registers the result in the store and returns it. Engine config/data validation errors propagate unchanged: `TypeError`, pydantic `ValidationError` for structural config errors, `ValueError` for runtime config checks and unusable data, and `PydanticCustomError` for custom-metric runtime checks. `RuntimeError` — when the orchestration failed (the failed `ExperimentResult` is still stored).
* `leaderboard(print_table=False) -> Leaderboard` — the algorithm ranking table of the last run (see [`build_leaderboard`](#leaderboard--build_leaderboard)); `print_table=True` additionally prints the table to stdout.
* `best_model() -> ModelTrainer` — the trained winner model: loaded from the artifact path of the result (the serialization format is determined by the extension, with a joblib → pickle fallback), so it always matches the accepted result.
* `ensemble_model() -> EnsembleModel` — the experimental top-K ensemble (see [`general.ensemble`](#experimental-ensemble-generalensemble)): loaded from the artifact path of the result's `ensemble` section. `RuntimeError` when the ensemble was not built (the feature is off, the run failed or the step was skipped).
* `report(reporter=None)` — the reporter chain over the last result. Default: a Markdown report to stdout and a full JSON snapshot (`experiment_report.json`) next to the model artifact (or in the current directory). An explicit `reporter` (or `CompositeReporter`) replaces the default chain; the reporter artifact(s) are returned.
* `export(directory) -> Path` — the bundle of the run artifacts (see [`export_experiment`](#export_experiment)).
* `explain(method="permutation", X=None, y=None, ...)` — interpretation of the winner, see [`explain()`](#explain--interpretability-of-the-best-model).

**Properties:** `result` — the `ExperimentResult` of the last `run()` (`None` before it); `run_id` — the identifier of the last run (`None` before it); `store` — the run-history store.

**Repeated `run()` policy.** A repeated call is allowed: it trains again, gets a new `run_id` and replaces `result`; the previous run's result stays in the store history. To keep the duplication from being silent, a `RuntimeWarning` is emitted on a repeat.

**State errors.** Every result consumer (`leaderboard`, `best_model`, `ensemble_model`, `report`, `export`, `explain`) raises `ExperimentNotRunError` (a subclass of `RuntimeError`) before `run()`, with a message naming the state and the fix.

**No shared state.** The facade keeps no global state: two experiments in different threads share nothing and may run concurrently (the engine supports `general.parallel_mode: threads`). Each `run()` calls `run_training` and registers the `ExperimentResult` it returns directly, so a foreign concurrent or sequential run never leaks into the experiment's state. A store-registration failure is logged as a WARNING and does not mask the run outcome.

**Data snapshot.** The data is snapshotted at `run()` time (a shallow copy of the DataFrame): mutations of the caller's frame after `run()` (adding/removing columns, reassignment) do not change the trained data. The snapshot is a copy of the frame object, not a deep copy of every block: mutating column values *in place* (`df.loc[...] = ...`) still lands in the training data, as with any pandas copy; assign a new frame instead.

```python
with warnings.catch_warnings():
    warnings.simplefilter("always")   # a repeated run() is not silent
    experiment.run()                  # a new run_id, the old one stays in the store
```

---

## `ExperimentStore` (run history)

`from configurable_automl_engine.experiment import ExperimentStore, RunSummary, DuplicateRunError, ExperimentStoreError`

A thread-safe history of experimental runs with optional JSONL persistence. The store keeps full `ExperimentResult` models in memory (an ordered mapping `run_id` → result) and, when constructed with `path`, mirrors every registration into a JSONL file, restoring the history from it at startup.

**Constructor:** `ExperimentStore(path=None, *, restore=True)`. `path` — path of the JSONL history file (missing parent directories are created on the first write; `None` — memory only). `restore=True` (default) restores the history from the file at construction; `False` — the file is only appended to.

**Policies:**

* registration is keyed by `run_id`; a duplicate raises `DuplicateRunError` unless `force=True` is passed (a forced registration replaces the stored result);
* the run label is taken from `ExperimentResult.label` and does **not** have to be unique: a label search returns all matching runs;
* JSONL persistence: every registration is appended to the file as one JSON line; on restore a damaged line (a truncated record, garbage, a record that fails the model validation after a schema change) is skipped with a `RuntimeWarning` — it never crashes the startup. A repeated `run_id` in the file: the last occurrence wins (the file is an append-only log);
* thread safety: one reentrant lock — the engine may register results of parallel runs (`general.parallel_mode: threads`); no update is lost, JSONL appends are serialized.

**Methods:**

* `add(result, *, force=False) -> None` — registers a completed run; `DuplicateRunError` on a duplicate `run_id` without `force`.
* `get(run_id) -> ExperimentResult` — the full result of one run (accepts a `UUID` or its canonical string); `KeyError` when the run is not registered.
* `find_by_label(label) -> list[ExperimentResult]` — all runs with the label in registration order; an unknown label — an empty list.
* `list_runs(*, status=None, label=None, order_by="started_at", descending=False) -> list[RunSummary]` — lightweight summaries instead of full models (listing a large history stays cheap). `status` — outcome filter (`'completed'`/`'failed'`, accepts a string), `label` — exact label, `order_by` — `'started_at'` / `'finished_at'` / `'duration_seconds'` (stable sort), `descending` — descending order. An invalid `status` — `ValueError`.
* `__len__` — the number of registered runs; `run_id in store` — a registration check; `close()` — close the file descriptor (idempotent, a no-op without `path`). The store is a context manager.

**`RunSummary`** — a frozen pydantic model of one run's metadata: `run_id`, `label`, `status`, `started_at`, `finished_at`, `duration_seconds`, `engine_version`.

---

## `Leaderboard` / `build_leaderboard`

`from configurable_automl_engine.experiment import Leaderboard, build_leaderboard`

The algorithm ranking table of one experiment — a pure view over `ExperimentResult`. `build_leaderboard(result)` ranks the algorithms by user-semantic scores (`AlgorithmRun.score`: positive RMSE/MAE, a "clean" R² — raw optimizer values, including the inversion of `neg_` metrics, never leave the result model).

**Ranking rules:**

* the direction follows `ExperimentResult.metric_direction`: for `minimize` metrics (RMSE, MAE and other errors) rank 1 is the smallest score, for `maximize` (R²) — the largest; the comparison uses the absolute float order, so the tie condition is exact equality;
* ties are resolved deterministically by the configuration order of the algorithms (the same tie-break as `select_winner` and the finalists pool): with equal scores the better rank goes to the algorithm declared earlier in the configuration. The order is restored from the config snapshot (`config['general']['phases']` → the `algorithms` section); if it cannot be restored, ties are sorted by name (names are unique, the order stays deterministic). A badly assembled snapshot never crashes the ranking;
* only valid records enter the table: `completed` records with a valid score; `failed`/`disqualified` records and `completed` ones without a valid score are filtered out (the exclusion reason is kept in the run history, not in the table);
* the `Phase` column names the phase of the algorithm's best result (the same direction choice and tie-break as the table); `Trials` — the number of COMPLETED trials of that phase (`n_trials_evaluated`), the history transferred between phases (`previous_trials`) is not counted;
* an empty table (a failed experiment, no valid records) is not an error: `build_leaderboard` returns an empty `Leaderboard`, `to_table` renders the `<no ranked algorithms>` placeholder, `to_summary` reports `Experiment failed`.

**`Leaderboard`** — a frozen dataclass model: `metric_user`, `metric_direction`, a tuple of `entries` (`LeaderboardEntry`: `rank`, `algorithm`, `score`, `trials`, `phase`, `phase_action`, `params`, `validation_strategy`, `n_folds`, `training_time_seconds`, `n_trials_failed`). Consumers: `len(board)`, iteration, `board.winner` (rank 1 or `None`), `board.to_table(max_cell_width=40)` — an aligned monospace grid `Rank | Algorithm | Score | Trials | Phase` (long names are truncated with an ellipsis, the width is measured over visual cells: CJK characters take two), `board.to_summary()` — the UX summary `N. Name  Score` with a `Winner: …` line.

---

## `export_experiment`

`from configurable_automl_engine.experiment import export_experiment`

Export of one completed run's artifact bundle into a directory (the engine of the `AutoMLExperiment.export` method). Everything the export produces is taken from the `ExperimentResult` model and the reporters — the exporter never enters the training engine, so it works in any consumer process.

**File-name contract** (every file is prefixed with `run_id`, so the exports of different runs — including two same-label experiments into one directory — never collide; the label and any other metadata text never go into a file name directly):

| File | Content |
|------|-----------|
| `<run_id>_model.<ext>` | The model artifact, **copied** from the recorded path (the original is untouched, the copy is byte-exact, the extension is kept as the serialization-format marker). |
| `<run_id>_ensemble.<ext>` | The experimental top-K ensemble artifact (see [`general.ensemble`](#experimental-ensemble-generalensemble)), **copied** from the `artifact_path` of the result's `ensemble` section — the same byte-exact contract as the model copy. The file appears in the bundle only when the run recorded a section with an artifact (the feature is off, a best-effort degradation or an unsaved artifact — a bundle without the ensemble file, without errors). |
| `<run_id>_explain.json` | The JSON-safe payload of the last `explain()` call (see [`explain()`](#explain--interpretability-of-the-best-model)): the method, the feature importances and the computation metadata. Absent when `explain()` was not called on the run. |
| `<run_id>_leaderboard.json` | The ranking table: the rendered table + the structured records. |
| `<run_id>_leaderboard.md` | The ranking table as plain text. |
| `<run_id>_report.md` | The full Markdown report (`MarkdownReporter`); with a stored `explain()` payload — the feature importance section. |
| `<run_id>_result.json` | The full JSON snapshot of the result (`JSONReporter`). |
| `<run_id>_metadata.json` | The run metadata: id, label, status (and the failure reason), timings, engine version, winner, the original artifact paths of the model and the ensemble (`model_source_path` / `ensemble_source_path`) and the map of exported files. |

**Read-only contract toward the result.** The export never mutates the result snapshot: the bundle path of the ensemble copy (`<run_id>_ensemble.<ext>`) is written **only** to the metadata file (the `exported_files` map + `ensemble_source_path`); the `artifact_path` field in the `ensemble` section inside `<run_id>_result.json` keeps pointing at the original location. The original files (model, ensemble) are never renamed or overwritten; after relocating the bundle to another machine the ensemble is restored by loading the copy from the bundle (the file with the same `run_id` prefix).

**Policies:**

* a non-existent destination directory is created recursively; an existing bundle of the same run is overwritten (the last export wins; foreign files in the directory are untouched);
* atomicity: the bundle is assembled in a temporary directory inside the destination and moved into place with a two-phase swap (first the files to be overwritten are moved aside to `.<name>.export-backup`, then the new files are renamed onto the freed names — every move is an atomic `os.replace`). A failure in the middle (a serialization error, a missing artifact) never leaves a partial bundle: the previous bundle stays untouched (or, on a fresh export, never appears), temporary leftovers are always removed; crash recovery is best-effort and does not stop at the first error;
* the destination path exists but is not a directory → `ExportError`; the recorded model artifact path is missing on disk → `ExportError` naming the file (the same contract for the ensemble artifact recorded in the `ensemble` section: the section promises a loadable artifact, its absence on disk is an `ExportError`, not a silent hole in the bundle); no write permission → a filesystem `OSError` before any artifacts are produced;
* the artifact path may be absent (a failed run) — the model file is simply not exported; a failed experiment (`status: "failed"`) is a legitimate input: its status and failure reason land in the metadata file (the ensemble attaches to the result only when the artifact was saved successfully, so a failed run may or may not carry an `ensemble` section with an artifact — both states are exported correctly). An export before `run()` is rejected by the facade with `ExperimentNotRunError`; an old result format without the `explanations`/`ensemble` fields is exported without errors.

```python
experiment.run()
experiment.export("artifacts/")   # returns the Path of the destination directory
```

---

## `DataOversampler`

`from configurable_automl_engine.oversampling import DataOversampler`. All parameters are keyword-only.

Oversampling wrapper compatible with imbalanced-learn pipelines.

**Parameters:**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `multiplier` | `float` | `1.0` | Dataset size multiplier. |
| `algorithm` | `str` | `"random"` | Algorithm (`"random"`, `"smote"`, `"adasyn"`). |
| `add_noise` | `bool` | `False` | Add Gaussian noise to numeric features. |
| `balance` | `bool` | `False` | Balance all classes to majority class size. |
| `random_state` | `int` or `None` | `42` | Random seed. |
| `noise_level` | `float` | `0.01` | Noise intensity relative to std. |
| `task` | `str` | `"regression"` | `"regression"` (default) — bin any numeric target into quantiles and use the regression path; `"classification"` — treat `y` as class labels. |
| `target_bins` | `int` | `8` | Number of quantile bins for the regression path (minimum 2). |

**Key methods:**

* `fit_resample(X, y)` — Resample with bypass of `_check_X_y` for categorical data support.
* `oversample(data, target)` — DataFrame-level oversampling interface.

# Migrating older configs

Removed options are rejected at load time with an error that explains the
replacement; nothing is translated silently.

| Old config | Replace with |
|------------|--------------|
| A pipeline whose last step is a search step (no final `select`) | Append `{action: "select", strategy: "cv_best", output: "winner"}` as the last step — or omit `phases` entirely to get the default pipeline. |
| `action: "refine_winner"` | `select` + `refine`: `all_algorithms → select(strategy: cv_best, output: top_k, k: N) → refine → select(strategy: cv_best, output: winner)`. For a single winner use `all_algorithms → select(strategy: cv_best, output: winner)`. |
| `general.sanity_gate.mode` (`off` / `warn_only` / `active`) | Remove the key. To use the Sanity Gate, add a select step with `strategy: "sanity_gate"`; without such a step the thresholds are not used. The gate report is always produced for those steps. |
| Report keys `disqualified_by_sanity_gate`, `sanity_gate_warn_only`, `sanity_gate_overhead_seconds`, `winner_if_active` | `result["sanity_gate"][<step name>]` (`disqualified`, `overhead_seconds`) and `result["disqualified_algorithms"]`. |
| `sanity_gate.corridor_delta: 0` | A tiny positive value such as `1e-9`, or a `cv_best` select. |
| `sanity_gate.permutation_max_rows: null` / `permutation_max_features: null` | An integer limit, or `check_permutation_sensitivity: false` to skip the shuffle test. |
| `sanity_gate.generalization_gap_mode` not set, expecting strict rejection | Set `generalization_gap_mode: "reject"` (the default is now `"warn"`). |
| Short algorithm aliases in the Python API (`create_model("rf")`, `TrainerConfig(algorithm="knn")`, `HpoRequest(algo_name="xgboost", ...)`, …) | The full names: `dt` → `decision_tree`, `rf` → `random_forest`, `et` → `extra_trees`, `gb` → `gradient_boosting`, `ab` → `adaboost`, `sgd` → `sgdregressor`, `knn` → `nearest_neighbors_regression`, `gpr` / `gaussianprocessregressor` → `gaussian_process_regression`, `isotonic` → `isotonic_regression`, `ard` → `ardregression`, `xgboost` → `xgboosting`, `ridge_regression` → `ridge`. |
| Direct Python API relying on the old defaults (`HpoRequest(validation_strategy="k_fold", ...)`, `TrainerConfig(validation_strategy="train_test_split", ...)`) | The direct API now has the same defaults as the config (`"auto"`, `"as_missing"`, `50` + `"frequency"`, guard `apply`). Pass the old values explicitly: `validation_strategy="k_fold"` / `"train_test_split"`, `inf_policy="error"`, `high_cardinality_threshold=None, high_cardinality_encoding=None`, `complexity_guard={"mode": "off"}`. |
| `create_model(...)` / `TrainerConfig(hyperparams=...)` with hyperparameter names the estimator does not accept | Remove or fix the names: they now raise `ValueError` (as in the config) instead of being dropped silently. |
| `algorithms.<name>.tuner` / `algorithms.<name>.trainer_module` (removed in 0.5.0) | Delete the keys. Custom tuner/trainer modules are no longer supported: the engine always uses its own HPO and `ModelTrainer`. |
| A model saved by engine 0.4.x or older (`ModelTrainer.load` raises `TrainingError`: artifact format 1) | Retrain the model with 0.5.0: the saved `ModelTrainer` state changed (artifact format 3). |
| A model saved by a 0.5.0 development build (`ModelTrainer.load` raises `TrainingError`: artifact format 2) | Retrain the model with 0.5.0: the preprocessing and oversampling classes inside the saved model moved to new modules (artifact format 3). |
| Assigning `ModelTrainer` attributes after construction (`trainer.hyperparams = ...`) | Pass the values to the constructor: the attributes are read-only properties since 0.5.0. |
