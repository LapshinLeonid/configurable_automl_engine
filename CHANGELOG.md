# Changelog

All notable changes to `configurable-automl-engine` are documented here. The
format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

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
