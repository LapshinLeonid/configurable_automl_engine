"""Test helpers: HPO-phase snapshots and HPO requests with neutral defaults."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import pandas as pd

from configurable_automl_engine.common.definitions import TargetTransform
from configurable_automl_engine.common.metrics import validate_custom_metrics
from configurable_automl_engine.common.settings import (
    EncodingSettings,
    InputPolicies,
    OversamplingSettings,
)
from configurable_automl_engine.hpo.request import (
    HpoRequest,
    SplitAggregation,
    as_complexity_guard_config,
)
from configurable_automl_engine.preprocessing import normalize_target_transform
from configurable_automl_engine.training_engine.config_parser import (
    HPOPhaseCfg,
    ValidationStrategy,
)
from configurable_automl_engine.training_engine.state import _HpoPhaseSpec


def make_phase_spec(**overrides: Any) -> _HpoPhaseSpec:
    """Build an HPO phase snapshot; keyword arguments override the defaults."""
    values: dict[str, Any] = {
        "phase": HPOPhaseCfg(name="coarse", n_trials=3, action="all_algorithms"),
        "prev_results": {},
        "y": pd.Series([1.0, 2.0, 3.0]),
        "metric_sklearn": "r2",
        "resolved_validation": ValidationStrategy.k_fold,
        "resolved_n_folds": 4,
        "resolved_test_size": 0.2,
        "categorical_features": ["c"],
        "numerical_features": ["a"],
        "oversampling_enabled": False,
        "oversampling_multiplier": 1.0,
        "oversampling_algorithm": "random",
        "oversampling_target_bins": 8,
        "oversampling_add_noise": False,
        "oversampling_noise_level": 0.01,
        "pruning_cfg": None,
        "encoding": "one_hot",
        "high_cardinality_threshold": 50,
        "high_cardinality_encoding": "frequency",
        "hashing_n_components": 16,
        "target_encoding_smoothing": 20.0,
        "target_encoding_fallback": None,
        "feature_selection_cfg": None,
    }
    values.update(overrides)
    return _HpoPhaseSpec(**values)


def make_hpo_request(algo_name: str = "ridge", **overrides: Any) -> HpoRequest:
    """Build an :class:`HpoRequest` with the canonical defaults.

    ``overrides`` use the former flat ``optimize`` keyword names; the same
    normalizations the flat facade applied are performed here (custom-metric
    validation, target-transform normalization, group assembly).
    """
    v: dict[str, Any] = {
        "metric": "r2",
        "custom_metrics": None,
        "validation_strategy": "auto",
        "n_folds": 5,
        "n_repeats": 1,
        "split_aggregation": "median",
        "n_trials": 50,
        "random_state": 42,
        "sampler_seed": None,
        "train_test_split_test_size": 0.2,
        "space_overrides": None,
        "initial_params": None,
        "previous_trials": None,
        "preprocessor": None,
        "categorical_features": None,
        "numerical_features": None,
        "encoding": None,
        "preprocessing_override": None,
        "winsorizer_exclude": None,
        "target_transform": TargetTransform.none,
        "target_transform_skew_threshold": None,
        "pruning": None,
        "high_cardinality_threshold": 50,
        "high_cardinality_encoding": "frequency",
        "hashing_n_components": 16,
        "target_encoding_smoothing": 20.0,
        "target_encoding_fallback": None,
        "feature_selection_cfg": None,
        "complexity_guard_cfg": None,
        "user_hyperparameter_keys": None,
        "limit_hyperparameters": False,
        "fit_best_model": True,
        "phase_name": None,
        "inf_policy": "as_missing",
        "datetime_policy": "expand",
        "drop_id_like_columns": False,
        "collect_oof": False,
        "data_oversampling": False,
        "data_oversampling_multiplier": 1.0,
        "data_oversampling_algorithm": "random",
        "data_oversampling_target_bins": 8,
        "data_oversampling_add_noise": False,
        "data_oversampling_noise_level": 0.01,
    }
    v.update(overrides)
    target_transform = v["target_transform"]
    allow_auto = target_transform is TargetTransform.auto or (
        isinstance(target_transform, str)
        and target_transform.strip().lower() == TargetTransform.auto.value
    )
    return HpoRequest(
        algo_name=algo_name,
        metric=v["metric"],
        custom_metrics=validate_custom_metrics(v["custom_metrics"]),
        n_trials=v["n_trials"],
        validation_strategy=v["validation_strategy"],
        n_folds=v["n_folds"],
        n_repeats=v["n_repeats"],
        split_aggregation=cast(SplitAggregation, v["split_aggregation"]),
        train_test_split_test_size=v["train_test_split_test_size"],
        random_state=v["random_state"],
        sampler_seed=v["sampler_seed"],
        space_overrides=v["space_overrides"],
        user_hyperparameter_keys=(
            None
            if v["user_hyperparameter_keys"] is None
            else list(v["user_hyperparameter_keys"])
        ),
        limit_hyperparameters=v["limit_hyperparameters"],
        complexity_guard=as_complexity_guard_config(v["complexity_guard_cfg"]),
        initial_params=(
            None if v["initial_params"] is None else dict(v["initial_params"])
        ),
        previous_trials=v["previous_trials"],
        preprocessor=v["preprocessor"],
        categorical_features=v["categorical_features"],
        numerical_features=v["numerical_features"],
        encoding=EncodingSettings(
            encoding=v["encoding"],
            high_cardinality_threshold=v["high_cardinality_threshold"],
            high_cardinality_encoding=v["high_cardinality_encoding"],
            hashing_n_components=v["hashing_n_components"],
            target_encoding_smoothing=v["target_encoding_smoothing"],
            target_encoding_fallback=v["target_encoding_fallback"],
        ),
        preprocessing_override=(
            dict(v["preprocessing_override"])
            if isinstance(v["preprocessing_override"], Mapping)
            else v["preprocessing_override"]
        ),
        winsorizer_exclude=(
            None if v["winsorizer_exclude"] is None else list(v["winsorizer_exclude"])
        ),
        target_transform=normalize_target_transform(target_transform, allow_auto=allow_auto),
        target_transform_skew_threshold=v["target_transform_skew_threshold"],
        feature_selection_cfg=(
            dict(v["feature_selection_cfg"])
            if isinstance(v["feature_selection_cfg"], Mapping)
            else v["feature_selection_cfg"]
        ),
        oversampling=OversamplingSettings(
            enable=v["data_oversampling"],
            multiplier=v["data_oversampling_multiplier"],
            algorithm=v["data_oversampling_algorithm"],
            target_bins=v["data_oversampling_target_bins"],
            add_noise=v["data_oversampling_add_noise"],
            noise_level=v["data_oversampling_noise_level"],
        ),
        pruning=None if v["pruning"] is None else dict(v["pruning"]),
        policies=InputPolicies(
            inf_policy=v["inf_policy"],
            datetime_policy=v["datetime_policy"],
            drop_id_like_columns=v["drop_id_like_columns"],
        ),
        fit_best_model=v["fit_best_model"],
        phase_name=v["phase_name"],
        collect_oof=v["collect_oof"],
    )
