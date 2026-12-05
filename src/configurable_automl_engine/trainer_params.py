"""Validation of the ``ModelTrainer`` configuration.

Every helper validates (and, where documented, normalizes) one group of the
configuration fields and raises ``TrainingError``, so invalid values are
rejected at initialization time, before training starts.
``build_trainer_settings`` takes a single :class:`TrainerConfig` and calls
the helpers in its validation order, returning the frozen
``TrainerSettings`` that ``ModelTrainer`` keeps. The module must not import
``configurable_automl_engine.trainer``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import cast

from configurable_automl_engine.common.custom_metrics import CustomMetricSpec
from configurable_automl_engine.common.errors import TrainingError
from configurable_automl_engine.common.metrics import validate_custom_metrics
from configurable_automl_engine.preprocessing import EncodingStrategy
from configurable_automl_engine.preprocessing_presets import PreprocessingOverride
from configurable_automl_engine.validation import (
    SUPPORTED_SPLIT_AGGREGATIONS,
    SUPPORTED_VALIDATION_METHODS,
    norm_validation_strategy,
)

from .common.definitions import SerializationFormat, TargetTransform, ValidationStrategy
from .common.settings import EncodingSettings, InputPolicies, OversamplingSettings
from .common.types import Params, ParamsInput
from .feature_selection import FeatureSelectionCfg
from .trainer_feature_selection import _validate_feature_selection_cfg
from .trainer_state import TrainerSettings

_ENCODING_STRATEGIES = ("one_hot", "ordinal", "target", "frequency", "hashing")


def _validate_algorithm(algorithm: object) -> str:
    """Validate the algorithm name and return it lowercased."""
    if not isinstance(algorithm, str):
        raise TrainingError(f"Invalid algorithm: {algorithm!r}")
    return algorithm.lower()


def _validate_hyperparams(hyperparams: object) -> Params:
    """Validate the hyperparameters and copy them into a mutable dict.

    ``None`` becomes an empty dict. A read-only mapping is accepted and
    copied, so the caller's container is never mutated by the engine.
    """
    if hyperparams is None:
        return {}
    if not isinstance(hyperparams, Mapping):
        raise TrainingError("hyperparams must be a dictionary")
    return dict(hyperparams)


def _validate_input_policies(
    *,
    inf_policy: str,
    datetime_policy: str,
    drop_id_like_columns: object,
    warn_id_like: object,
) -> None:
    """Validate the input-data diagnostics policies."""
    if inf_policy not in ("as_missing", "error"):
        raise TrainingError(
            f"Unknown inf_policy: {inf_policy!r}. Expected 'as_missing' or 'error'."
        )
    if datetime_policy not in ("expand", "drop", "error"):
        raise TrainingError(
            f"Unknown datetime_policy: {datetime_policy!r}. "
            "Expected 'expand', 'drop' or 'error'."
        )
    if not isinstance(drop_id_like_columns, bool):
        raise TrainingError(
            "drop_id_like_columns must be a bool, got "
            f"{type(drop_id_like_columns).__name__}"
        )
    if not isinstance(warn_id_like, bool):
        raise TrainingError(
            f"warn_id_like must be a bool, got {type(warn_id_like).__name__}"
        )


def _validate_encoding_strategy(encoding_strategy: str) -> EncodingStrategy:
    """Validate the categorical encoding strategy."""
    if encoding_strategy not in _ENCODING_STRATEGIES:
        raise TrainingError(
            f"Unknown encoding_strategy: {encoding_strategy!r}. "
            "Expected one of ('one_hot', 'ordinal', 'target', 'frequency', "
            "'hashing')."
        )
    return cast(EncodingStrategy, encoding_strategy)


def _validate_high_cardinality(
    *,
    high_cardinality_threshold: int | None,
    high_cardinality_encoding: str | None,
    hashing_n_components: int,
    target_encoding_smoothing: float,
) -> None:
    """Validate the high-cardinality encoding parameters."""
    if (high_cardinality_threshold is None) != (high_cardinality_encoding is None):
        raise TrainingError(
            "high_cardinality_threshold and high_cardinality_encoding must "
            "be set together (both provided or both None)."
        )
    if high_cardinality_threshold is not None and high_cardinality_threshold < 0:
        raise TrainingError(
            "high_cardinality_threshold must be >= 0, got "
            f"{high_cardinality_threshold}."
        )
    if (
        high_cardinality_encoding is not None
        and high_cardinality_encoding not in _ENCODING_STRATEGIES
    ):
        raise TrainingError(
            f"Unknown high_cardinality_encoding: {high_cardinality_encoding!r}."
        )
    if hashing_n_components < 1:
        raise TrainingError(
            f"hashing_n_components must be >= 1, got {hashing_n_components}."
        )
    if target_encoding_smoothing < 0:
        raise TrainingError(
            f"target_encoding_smoothing must be >= 0, got {target_encoding_smoothing}."
        )


def _normalize_additional_metrics(
    additional_metrics: Iterable[str] | None,
) -> list[str]:
    """Validate the additional metrics and return the lowercased names.

    Any iterable sequence of strings is accepted (list, tuple, set,
    generator, etc.). Scalar strings and mappings (dict) are rejected: a
    string cannot be iterated character-by-character into metric names, and
    iterating a dict over keys would be implicit and surprising behavior. The
    iterable is materialized exactly once so that generators and other
    one-shot iterators are validated correctly.
    """
    if additional_metrics is not None and isinstance(
        additional_metrics, (str, bytes, Mapping)
    ):
        raise TrainingError("additional_metrics must be an iterable of strings")
    normalized_metrics = list(additional_metrics or [])
    if not all(isinstance(m, str) for m in normalized_metrics):
        raise TrainingError("additional_metrics must be an iterable of strings")
    return [m.lower() for m in normalized_metrics]


def _validate_preprocessing_override(
    override: PreprocessingOverride | ParamsInput | None,
) -> PreprocessingOverride | None:
    """Validate and normalize a user-provided preprocessing preset override."""
    if override is None:
        return None
    if isinstance(override, PreprocessingOverride):
        return override
    try:
        if isinstance(override, Mapping):
            return PreprocessingOverride.model_validate(dict(override))
    except Exception as e:
        raise TrainingError(f"Invalid preprocessing_override: {e}") from e
    raise TrainingError(
        "preprocessing_override must be a dict or PreprocessingOverride, "
        f"got {type(override).__name__}"
    )


def _validate_feature_selection_active(value: object) -> bool | None:
    """Validate the explicit feature selection flag.

    The type is strictly bool | None: the string "false" from the
    configuration/YAML must not silently become True via bool("false") in
    _resolve_feature_selection_active, so non-boolean values are rejected at
    initialization time, like the other constructor parameters.
    """
    if value is not None and not isinstance(value, bool):
        raise TrainingError(
            "feature_selection_active must be a bool or None, got "
            f"{type(value).__name__}"
        )
    return value


def _validate_validation_strategy(
    validation_strategy: ValidationStrategy | str, n_folds: object
) -> str:
    """Validate the validation strategy and the fold count.

    The list of allowed methods is taken from
    validation.SUPPORTED_VALIDATION_METHODS — the single extension point of
    the strategy interface: adding a new strategy (e.g., TimeSeriesSplit)
    does not require changes here."""
    normalized_strategy = norm_validation_strategy(validation_strategy)
    if normalized_strategy not in SUPPORTED_VALIDATION_METHODS:
        raise TrainingError(
            f"Unknown validation_strategy: {validation_strategy!r}. "
            f"Expected one of {SUPPORTED_VALIDATION_METHODS}."
        )
    if not isinstance(n_folds, int) or isinstance(n_folds, bool) or n_folds < 1:
        raise TrainingError(f"n_folds must be a positive integer, got {n_folds!r}")
    if normalized_strategy == "k_fold" and n_folds < 2:
        raise TrainingError(
            f"n_folds must be >= 2 for k_fold validation, got {n_folds}"
        )
    return normalized_strategy


def _validate_n_repeats(n_repeats: object) -> int:
    """Validate the number of repeated validation splits."""
    if isinstance(n_repeats, bool) or not isinstance(n_repeats, int) or n_repeats < 1:
        raise TrainingError(f"n_repeats must be a positive integer, got {n_repeats!r}")
    return n_repeats


def _validate_split_aggregation(split_aggregation: object) -> str:
    """Validate the per-repeat score aggregation policy."""
    if split_aggregation not in SUPPORTED_SPLIT_AGGREGATIONS:
        raise TrainingError(
            "split_aggregation must be one of "
            f"{SUPPORTED_SPLIT_AGGREGATIONS}, got {split_aggregation!r}"
        )
    return split_aggregation


def _validate_test_size(test_size: object) -> float | int:
    """Validate the hold-out size.

    test_size accepts a fraction in (0, 1) or an integer number of rows (as
    in sklearn train_test_split): an integer test_size comes from the engine
    path after 'auto' resolution (choose_validation_method returns a row
    count).
    """
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
        raise TrainingError(f"test_size must be a number, got {test_size!r}")
    if isinstance(test_size, float) and not (0.0 < test_size < 1.0):
        raise TrainingError(
            f"test_size must be a fraction in (0, 1), got {test_size!r}"
        )
    if isinstance(test_size, int) and test_size < 1:
        raise TrainingError(
            f"test_size must be a positive integer (row count), got {test_size!r}"
        )
    return test_size


def _validate_oversampling(
    *, multiplier: float, algorithm: str, target_bins: int, noise_level: float
) -> None:
    """Validate the oversampling settings."""
    if multiplier < 1:
        raise TrainingError("data_oversampling_multiplier must be ≥ 1")
    if algorithm not in {"random", "smote", "adasyn"}:
        raise TrainingError("Unknown data_oversampling_algorithm")
    if target_bins < 2:
        raise TrainingError("data_oversampling_target_bins must be ≥ 2")
    if noise_level <= 0:
        raise TrainingError("data_oversampling_noise_level must be > 0")


def _validate_feature_lists(
    categorical_features: object, numerical_features: object
) -> None:
    """Validate the explicit categorical/numerical column lists."""
    for attr_name, features in [
        ("categorical_features", categorical_features),
        ("numerical_features", numerical_features),
    ]:
        if features is not None and (
            not isinstance(features, list)
            or not all(isinstance(f, str) for f in features)
        ):
            raise TrainingError(
                f"Parameter {attr_name} must be a list of strings (column names)"
            )


def _validate_custom_metrics(
    custom_metrics: Mapping[str, CustomMetricSpec | Mapping[str, object]] | None,
) -> dict[str, CustomMetricSpec]:
    """Validate the custom metric declarations (a ``TrainingError`` on failure)."""
    try:
        return validate_custom_metrics(custom_metrics)
    except ValueError as err:
        raise TrainingError(f"Invalid custom_metrics: {err}") from err


def _validate_skew_threshold(value: float | None) -> None:
    """Validate the ``auto`` skewness threshold (a ``TrainingError`` on failure).

    ``None`` — the ``AutoTargetTransformer`` module default; a value must be
    strictly positive (the same contract as
    ``general.target_transform_skew_threshold``).
    """
    if value is None:
        return
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TrainingError(
            f"target_transform_skew_threshold must be a number, got {value!r}."
        )
    if not value > 0:
        raise TrainingError(
            f"target_transform_skew_threshold must be strictly positive, got {value!r}."
        )


def _validate_target_transform(
    value: object, *, allow_auto: bool = False
) -> TargetTransform:
    """Validate the target transformation and normalize it to the enum.

    Both ``TargetTransform`` members and their value strings (including the
    aliases ``"none"``/``"log1p"``/``"boxcox"``/``"yeo-johnson"`` in any
    case) are accepted; anything else is rejected at initialization time.
    The ``auto`` member is rejected unless ``allow_auto``: normally it is a
    configuration-level placeholder resolved by the engine
    (``prepare_dataset``) before the trainers are built — the trainer
    settings carry only concrete methods. The exception is the engine's
    no-hold-out mode, where the ``auto`` decision lives inside every CV
    fold (the fold-local resolution contract of
    ``preprocessing.target_transform``): the engine-built trainers then
    receive the placeholder deliberately, and every fit resolves the
    concrete method from its own training ``y`` (``AutoTargetTransformer``).
    """
    if isinstance(value, TargetTransform):
        if value is TargetTransform.auto and not allow_auto:
            raise TrainingError(
                "target_transform='auto' must be resolved into a concrete "
                "method by the training engine before the trainer is built."
            )
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized == TargetTransform.auto.value:
            if not allow_auto:
                raise TrainingError(
                    "target_transform='auto' must be resolved into a concrete "
                    "method by the training engine before the trainer is built."
                )
            return TargetTransform.auto
        for member in TargetTransform:
            if normalized == member.value:
                return member
    raise TrainingError(
        f"Unknown target_transform: {value!r}. Expected one of "
        f"{[m.value for m in TargetTransform]}."
    )


@dataclass(frozen=True, slots=True)
class TrainerConfig:
    """The raw configuration of a ``ModelTrainer`` before validation.

    This is the single configuration object accepted by
    :func:`build_trainer_settings`: every field is the value a caller would
    otherwise pass as a separate ``ModelTrainer`` constructor argument, and
    the defaults live here (one place). ``build_trainer_settings`` validates
    the fields into a frozen
    :class:`~configurable_automl_engine.trainer_state.TrainerSettings`, which
    is the only argument of ``ModelTrainer``.

    Attributes:
        algorithm: The algorithm name (default ``'elasticnet'``).
        hyperparams: The hyperparameters of the model (``None`` — empty).
        metric: The primary metric key (default ``'r2'``).
        random_state: The seed of the splits and the model (default 42).
        data_oversampling: Whether the oversampler step is enabled.
        data_oversampling_multiplier: The oversampling sample multiplier.
        data_oversampling_algorithm: The oversampling algorithm name.
        data_oversampling_target_bins: The number of regression quantile bins.
        data_oversampling_add_noise: Whether Gaussian noise is added.
        data_oversampling_noise_level: The noise intensity.
        serialization_format: The artifact storage format.
        categorical_features: The categorical column names.
        numerical_features: The numerical column names.
        id_column: The identifier column excluded from training.
        encoding_strategy: The categorical encoding strategy.
        additional_metrics: The additional quality metrics.
        custom_metrics: The custom metric declarations.
        preprocessing_override: The explicit preprocessing preset override.
        high_cardinality_threshold: The high-cardinality mode threshold.
        high_cardinality_encoding: The high-cardinality encoding strategy.
        hashing_n_components: The number of columns per hashed column.
        target_encoding_smoothing: The target-encoding smoothing.
        target_encoding_fallback: The target-encoding unknown-category value.
        feature_selection_cfg: The feature selection configuration.
        feature_selection_active: The explicit feature selection activity
            flag (``None`` — resolved from the configuration).
        validation_strategy: The validation strategy of the final model.
        n_folds: The number of folds of ``'k_fold'``.
        test_size: The hold-out size of ``'train_test_split'``.
        inf_policy: The ±inf policy of the input diagnostics.
        datetime_policy: The datetime-column policy.
        drop_id_like_columns: Whether ID-like columns are dropped.
        warn_id_like: Whether the ID-like WARNING is emitted.
        target_transform: The target transformation of the ``model`` step.
        target_transform_skew_threshold: The ``'auto'`` decision threshold.
        n_repeats: The number of repeated validation splits.
        split_aggregation: How the per-repeat estimates are combined.
        allow_auto_target_transform: Engine-internal flag enabling the
            ``'auto'`` target transform placeholder.
    """

    algorithm: str = "elasticnet"
    hyperparams: ParamsInput | None = None
    metric: str = "r2"
    random_state: int | None = 42
    data_oversampling: bool = False
    data_oversampling_multiplier: float = 1.0
    data_oversampling_algorithm: str = "random"
    data_oversampling_target_bins: int = 8
    data_oversampling_add_noise: bool = False
    data_oversampling_noise_level: float = 0.01
    serialization_format: SerializationFormat = SerializationFormat.pickle
    categorical_features: list[str] | None = None
    numerical_features: list[str] | None = None
    id_column: str | None = None
    encoding_strategy: str = "one_hot"
    additional_metrics: Iterable[str] | None = None
    custom_metrics: Mapping[str, CustomMetricSpec | Mapping[str, object]] | None = None
    preprocessing_override: PreprocessingOverride | ParamsInput | None = None
    high_cardinality_threshold: int | None = 50
    high_cardinality_encoding: str | None = "frequency"
    hashing_n_components: int = 16
    target_encoding_smoothing: float = 20.0
    target_encoding_fallback: float | None = None
    feature_selection_cfg: FeatureSelectionCfg | ParamsInput | None = None
    feature_selection_active: object = None
    validation_strategy: ValidationStrategy | str = "auto"
    n_folds: int = 5
    test_size: float = 0.2
    inf_policy: str = "as_missing"
    datetime_policy: str = "expand"
    drop_id_like_columns: bool = False
    warn_id_like: bool = True
    target_transform: TargetTransform | str = TargetTransform.none
    target_transform_skew_threshold: float | None = None
    n_repeats: int = 1
    split_aggregation: str = "median"
    allow_auto_target_transform: bool = False


def build_trainer_settings(config: TrainerConfig) -> TrainerSettings:
    """Validate a ``TrainerConfig`` into frozen ``TrainerSettings``.

    The helpers run in a fixed validation order, so the first invalid field
    is reported. The configuration is not mutated.

    Args:
        config: The raw trainer configuration (see :class:`TrainerConfig`).

    Returns:
        TrainerSettings: The validated and normalized settings.

    Raises:
        TrainingError: If a configuration field is invalid.
    """
    algorithm = _validate_algorithm(config.algorithm)
    hyperparams = _validate_hyperparams(config.hyperparams)
    _validate_input_policies(
        inf_policy=config.inf_policy,
        datetime_policy=config.datetime_policy,
        drop_id_like_columns=config.drop_id_like_columns,
        warn_id_like=config.warn_id_like,
    )
    encoding = _validate_encoding_strategy(config.encoding_strategy)
    _validate_high_cardinality(
        high_cardinality_threshold=config.high_cardinality_threshold,
        high_cardinality_encoding=config.high_cardinality_encoding,
        hashing_n_components=config.hashing_n_components,
        target_encoding_smoothing=config.target_encoding_smoothing,
    )
    metrics = _normalize_additional_metrics(config.additional_metrics)
    custom = _validate_custom_metrics(config.custom_metrics)
    override = _validate_preprocessing_override(config.preprocessing_override)
    fs_cfg = _validate_feature_selection_cfg(config.feature_selection_cfg)
    fs_active = _validate_feature_selection_active(config.feature_selection_active)
    strategy = _validate_validation_strategy(config.validation_strategy, config.n_folds)
    test_size = _validate_test_size(config.test_size)
    n_repeats = _validate_n_repeats(config.n_repeats)
    split_aggregation = _validate_split_aggregation(config.split_aggregation)
    _validate_oversampling(
        multiplier=config.data_oversampling_multiplier,
        algorithm=config.data_oversampling_algorithm,
        target_bins=config.data_oversampling_target_bins,
        noise_level=config.data_oversampling_noise_level,
    )
    _validate_feature_lists(config.categorical_features, config.numerical_features)
    target_transform_enum = _validate_target_transform(
        config.target_transform, allow_auto=config.allow_auto_target_transform
    )
    _validate_skew_threshold(config.target_transform_skew_threshold)
    return TrainerSettings(
        algorithm=algorithm,
        hyperparams=hyperparams,
        metric=config.metric.lower(),
        random_state=config.random_state,
        serialization_format=config.serialization_format,
        categorical_features=(
            None
            if config.categorical_features is None
            else list(config.categorical_features)
        ),
        numerical_features=(
            None
            if config.numerical_features is None
            else list(config.numerical_features)
        ),
        id_column=config.id_column,
        encoding=EncodingSettings(
            encoding=encoding,
            high_cardinality_threshold=config.high_cardinality_threshold,
            high_cardinality_encoding=cast(
                EncodingStrategy | None, config.high_cardinality_encoding
            ),
            hashing_n_components=config.hashing_n_components,
            target_encoding_smoothing=config.target_encoding_smoothing,
            target_encoding_fallback=config.target_encoding_fallback,
        ),
        policies=InputPolicies(
            inf_policy=config.inf_policy,
            datetime_policy=config.datetime_policy,
            drop_id_like_columns=config.drop_id_like_columns,
        ),
        warn_id_like=config.warn_id_like,
        additional_metrics=metrics,
        preprocessing_override=override,
        feature_selection_cfg=fs_cfg,
        feature_selection_active=fs_active,
        validation_strategy=strategy,
        n_folds=config.n_folds,
        test_size=test_size,
        oversampling=OversamplingSettings(
            enable=config.data_oversampling,
            multiplier=config.data_oversampling_multiplier,
            algorithm=config.data_oversampling_algorithm,
            target_bins=config.data_oversampling_target_bins,
            add_noise=config.data_oversampling_add_noise,
            noise_level=config.data_oversampling_noise_level,
        ),
        custom_metrics=custom,
        target_transform=target_transform_enum,
        target_transform_skew_threshold=config.target_transform_skew_threshold,
        n_repeats=n_repeats,
        split_aggregation=split_aggregation,
    )
