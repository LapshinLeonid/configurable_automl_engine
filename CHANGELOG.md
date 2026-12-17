# Changelog

Historical release notes, preserved for reference. This file is not actively
maintained; consult Git history, pull requests, and release tags for changes.

## [Unreleased]

### Breaking changes

- `configurable_automl_engine.training_engine.result_registry` is removed and
  with it `get_last_experiment_result`, `get_experiment_result_owned_by`,
  `publish_experiment_result` and `clear_experiment_result`. The process-wide
  result slot is gone; a caller that needs the full `ExperimentResult` of a run
  calls `run_training(...)` and reads it from the returned
  `TrainingRun.experiment`. `run_training` is exported from
  `configurable_automl_engine`; `train_best_model` is a thin wrapper that
  returns `TrainingRun.summary` and re-raises the orchestration error.

### Removed

- `models.LEGACY_PARAM_MAPPINGS` and `models.remap_legacy_param_names` are
  gone. Hyperparameter names are validated strictly against the estimator
  constructor signature: the legacy ARDRegression alias `n_iter` is no longer
  accepted (use `max_iter`), and the search space no longer rewrites it.

### Changed

- The internal validation helper `validation.norm_val_method` is renamed to
  `validation.norm_validation_strategy`, and the `make_cv` keyword argument
  `val_method` is renamed to `validation_strategy`. `iter_splits` keeps its
  behaviour for `auto`, `k_fold`, `loo` and `train_test_split`.
- The `hyperparameters` field description no longer references the removed
  legacy-name mapping.
