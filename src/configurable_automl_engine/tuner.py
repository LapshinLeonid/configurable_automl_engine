"""Hyperparameter Optimisation Module: an engine for automated hyperparameter search.

A high-level wrapper around Optuna for automatic model configuration tuning
with support for dynamic search spaces, cross-validation and integrated
oversampling (see the ``optimize()`` docstring for the full contract).

This module is the public facade: ``optimize()`` keeps its signature,
collects its arguments into an ``hpo.request.HpoRequest`` and delegates the
run to ``optimize_request`` / ``hpo.runner.run_optimization``; the exceptions,
``OptimizeResult``, its aggregated trial statistics ``TrialStats`` and the
sentinel constants are re-exported from ``hpo.types``. The implementation
lives in the ``hpo`` package.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import cast

from optuna.trial import FrozenTrial, Trial
from sklearn.compose import ColumnTransformer

from configurable_automl_engine.common.custom_metrics import CustomMetricSpec
from configurable_automl_engine.common.definitions import (
    TargetTransform,
    ValidationStrategy,
)
from configurable_automl_engine.common.metrics import validate_custom_metrics
from configurable_automl_engine.common.types import (
    Frame,
    ParamsInput,
    TargetInput,
)
from configurable_automl_engine.feature_selection import (
    FeatureSelectionCfg,
)
from configurable_automl_engine.hpo.complexity_guard import (
    ComplexityGuardConfig,
)
from configurable_automl_engine.preprocessing import (
    EncodingStrategy,
    normalize_target_transform,
)
from configurable_automl_engine.preprocessing_presets import (
    PreprocessingOverride,
)

from .common.settings import EncodingSettings, InputPolicies, OversamplingSettings
from .hpo.request import HpoRequest, SplitAggregation, as_complexity_guard_config
from .hpo.runner import run_optimization
from .hpo.types import (
    HPO_WORST_SCORE,
    WORST_SCORE_THRESHOLD,
    HPOHistoryError,
    HyperoptError,
    InvalidAlgorithmError,
    InvalidDataError,
    OptimizeResult,
    TrialStats,
)

__all__ = [
    "HPO_WORST_SCORE",
    "WORST_SCORE_THRESHOLD",
    "HPOHistoryError",
    "HpoRequest",
    "HyperoptError",
    "InvalidAlgorithmError",
    "InvalidDataError",
    "OptimizeResult",
    "TrialStats",
    "optimize",
    "optimize_request",
]


# ═════════════════════ PUBLIC: optimize_request() ═══════════════════════════
def optimize_request(
    algo_name: str,
    X: Frame,
    y: TargetInput,
    request: HpoRequest,
) -> OptimizeResult | None:
    """Run a hyperparameter-optimisation phase from a prepared request.

    This is the object-based public entry point of the tuner. The flat
    ``optimize`` facade builds an :class:`~configurable_automl_engine.hpo.request.HpoRequest`
    and calls this function. The canonical defaults live in ``HpoRequest``, so
    a request passed here is used as-is.

    Args:
        algo_name: Algorithm name to optimise. It must match
            ``request.algo_name``.
        X: Input features.
        y: Target variable.
        request: The complete settings of the run (metric, validation,
            search space, preprocessing, seeds and the output options).

    Returns:
        OptimizeResult | None: The result of the phase, or ``None`` when no
            trial of the phase completed successfully.

    Raises:
        ValueError: If ``algo_name`` and ``request.algo_name`` disagree.
        HyperoptError: If no search space is defined for the algorithm.
        InvalidDataError: If ``X`` or ``y`` have an unsupported type, a
            size mismatch, or fail the input-data validation.
        InvalidAlgorithmError: After the fatal-failure limit is reached.
        HPOHistoryError: If transferred trials are incompatible with the
            current search space.
    """
    if request.algo_name != algo_name:
        raise ValueError(
            "algo_name does not match request.algo_name: "
            f"{algo_name!r} != {request.algo_name!r}"
        )
    return run_optimization(X, y, request)


# ═════════════════════ PUBLIC: optimize() ═══════════════════════════════════
def optimize(
    algo_name: str,
    X: Frame,
    y: TargetInput,
    *,
    data_oversampling: bool = False,
    data_oversampling_multiplier: float = 1.0,
    data_oversampling_algorithm: str = "random",
    data_oversampling_target_bins: int = 8,
    data_oversampling_add_noise: bool = False,
    data_oversampling_noise_level: float = 0.01,
    metric: str = "r2",
    custom_metrics: Mapping[str, CustomMetricSpec | Mapping[str, object]] | None = None,
    validation_strategy: ValidationStrategy | str = "auto",
    n_folds: int = 5,
    n_repeats: int = 1,
    split_aggregation: str = "median",
    n_trials: int = 50,
    random_state: int | None = 42,
    sampler_seed: int | None = None,
    train_test_split_test_size: float = 0.2,
    space_overrides: dict[str, Callable[[Trial], ParamsInput]] | None = None,
    initial_params: ParamsInput | None = None,
    previous_trials: list[FrozenTrial] | None = None,
    preprocessor: ColumnTransformer | None = None,
    categorical_features: list[str] | None = None,
    numerical_features: list[str] | None = None,
    encoding: EncodingStrategy | None = None,
    preprocessing_override: PreprocessingOverride | ParamsInput | None = None,
    winsorizer_exclude: list[str] | None = None,
    target_transform: TargetTransform | str = TargetTransform.none,
    target_transform_skew_threshold: float | None = None,
    pruning: ParamsInput | None = None,
    high_cardinality_threshold: int | None = 50,
    high_cardinality_encoding: EncodingStrategy | None = "frequency",
    hashing_n_components: int = 16,
    target_encoding_smoothing: float = 20.0,
    target_encoding_fallback: float | None = None,
    feature_selection_cfg: FeatureSelectionCfg | ParamsInput | None = None,
    complexity_guard_cfg: ComplexityGuardConfig | ParamsInput | None = None,
    user_hyperparameter_keys: list[str] | None = None,
    limit_hyperparameters: bool = False,
    fit_best_model: bool = True,
    phase_name: str | None = None,
    inf_policy: str = "as_missing",
    datetime_policy: str = "expand",
    drop_id_like_columns: bool = False,
    collect_oof: bool = False,
) -> OptimizeResult | None:
    """Run the model hyperparameter optimisation process using Optuna.

    The function automatically selects the validation strategy, sets up the
    parameter search space and trains the final model on all provided data
    (unless ``fit_best_model=False`` is passed).

    The defaults of the parameters that have a ``general.*`` counterpart in
    the engine config are the same as in the config, so a direct call and a
    config run with the same settings behave identically. The full parameter
    table lives in API_REFERENCE.md ("optimize(algo_name, X, y, ...)");

    Args:
        algo_name: Algorithm name to optimise.
        X: Input features.
        y: Target variable.
        data_oversampling: Flag to enable class balancing.
            Defaults to False.
        data_oversampling_multiplier: Scaling factor
            (for oversampling).
        data_oversampling_algorithm: Balancing algorithm name
            (e.g. 'random', 'smote').
        data_oversampling_target_bins: Number of quantile bins for the
            regression oversampling strategy. Defaults to 8.
        data_oversampling_add_noise: Whether to add Gaussian noise to
            the numeric features of the oversampled training fold.
            Defaults to False.
        data_oversampling_noise_level: Noise intensity relative to
            the column standard deviation. Defaults to 0.01.
        metric: Metric name to maximise. Defaults to 'r2'. A name declared
            in ``custom_metrics`` refers to that custom metric.
        custom_metrics: Custom metrics and scorers loaded by a dotted import
            path: name → ``CustomMetricSpec`` or a dict with its fields (the
            ``general.custom_metrics`` entries). ``None`` — none.
        validation_strategy: Validation method
            ('auto', 'k_fold', 'leave_one_out', 'train_test_split').
            Defaults to 'auto', as ``general.validation_strategy``.
        n_folds: Number of cross-validation folds. Defaults to 5.
        n_repeats: Number of repeats of the validation strategy in the
            multi-split (repeated) mode. ``1`` (default) — a single split;
            ``R > 1`` — the base strategy is re-drawn
            ``R`` times with the deterministic seeds ``random_state + r`` and
            the per-repeat trial scores are combined by
            ``split_aggregation``. LOO repeats are ignored with a WARNING.
        split_aggregation: How the per-repeat trial scores are combined:
            ``'median'`` (default) or ``'mean'``.
        n_trials: Number of search iterations (trials). Defaults to 50.
        random_state: Randomness state for the data splits, the
            preprocessor and the model seeds (CV folds, train_test_split,
            pruning folds, hashing / target-encoding cross-fit, stochastic
            estimator seeding). Defaults to 42. With ``None``, the data splits
            are not fixed and stochastic models draw a fresh RNG at fit time
            (a fully non-deterministic run); however, the feature selection
            step (``FeatureSelector``) always uses the fixed seed 42 so that
            selection stays reproducible across runs.
        sampler_seed: Seed of the TPE sampler, separated from
            ``random_state`` so that each HPO phase can use a different
            sampler seed (e.g. ``RANDOM_STATE + phase_ordinal``) while the
            data splits stay fixed across phases. This keeps CV evaluations
            comparable between phases (score monotonicity of
            ``enqueue_trial``, consistent TPE history). ``None`` (default) —
            the sampler falls back to ``random_state`` (the seed direct
            callers pass).
        train_test_split_test_size: Test size for split validation.
            Defaults to 0.2.
        space_overrides: Search space overrides keyed by the
            algorithm name. ``None`` (or no entry for ``algo_name``) — the
            default space of the algorithm (``DEFAULT_SPACES``). Each
            value may be a callable (a custom ``space_fn``, used as is), a
            dict of ``SearchSpaceEntry`` objects, or a dict of the same
            shorthands the Config path accepts (raw range lists, re-typed
            against the parameter type like in the config). A dict is merged
            over ``DEFAULT_SPACES`` (a partial override searches the listed
            ranges plus every other default range), unless
            ``limit_hyperparameters=True``, which searches only the listed
            parameters. Both forms go through the same physical clipping and
            complexity guard as a config run. An algorithm without a default
            space needs an override, otherwise ``HyperoptError`` is raised.
        initial_params: Hyperparameters from the
            previous phase for enqueue_trial. Keeps the improvement monotonic
            between HPO phases ("monotonicity anchor").
        previous_trials: Optuna trials of the
            previous HPO phase to be transferred into the new study via
            ``study.add_trials`` — the TPE history warm-start. The transfer
            happens BEFORE ``enqueue_trial``/``optimize``; the transferred
            trials feed the TPE sampler (including the ``n_startup_trials``
            window) but never count as the current phase's own trials. An
            empty list is a no-op. Trials with distributions incompatible with
            the current search space raise ``HPOHistoryError`` (fail fast).
        preprocessor: A ready ``ColumnTransformer`` for feature
            preprocessing. If passed, it takes precedence over
            ``categorical_features``/``numerical_features``.
        categorical_features: Names of categorical columns.
            If ``preprocessor`` is not passed, a preprocessor is built from them.
        numerical_features: Names of numerical columns.
            Used together with ``categorical_features``.
        encoding: Category encoding strategy
            ('one_hot', 'ordinal', 'target', 'frequency' or 'hashing').
            Defaults to ``None`` — 'one_hot' is used. Applied when building
            the preprocessor if ``preprocessor`` is not passed.
        preprocessing_override: Explicit
            override of the feature preprocessing preset. Set partially or
            fully; takes precedence over the automatic selection and is
            applied consistently with the final training.
        winsorizer_exclude: Numerical columns excluded from winsorization
            (the datetime-derived component columns; see
            ``datetime_expansion_map``). ``None`` (default) — derived
            automatically from the datetime expansion of ``X``, exactly as
            in ``ModelTrainer``, so tuning and the final fit see the same
            preprocessing; ``[]`` — nothing is excluded.
            Names outside the numerical feature set are ignored (with a
            DEBUG line); names missing from ``X`` raise ``ValueError``.
        target_transform: Transformation of the target ``y`` inside the
            ``model`` step of every trial pipeline and of the final best
            model: ``'none'`` (default) — no transformation; ``'log1p'`` —
            ``log(1 + y)`` (requires ``min(y) > -1``); ``'boxcox'`` — the
            Box-Cox power transformation (requires ``min(y) > 0``);
            ``'yeo-johnson'`` — the Yeo-Johnson power transformation (any
            real ``y``). The transformation is applied identically in the
            HPO trials and in the final full-data fit (the hyperparameters
            are selected for the model that is actually returned); a
            domain violation raises ``ValueError`` ONCE before the first
            trial. GLM algorithms with a restricted loss domain are
            validated against the TRANSFORMED target by the engine's
            target-domain guard (see ``general.target_transform``).
            Consistent with ``ModelTrainer(target_transform=...)``. The
            ``'auto'`` value is reserved for the training engine's
            no-hold-out mode (the concrete method is resolved inside every
            fold, see ``preprocessing.target_transform``); a direct caller
            passing ``'auto'`` gets pipelines that resolve the method
            fold-locally, but for a standalone run an explicit method is
            the recommended contract.
        target_transform_skew_threshold: The ``|skew(y)|`` threshold of the
            ``'auto'`` decision (``None`` (default) — the
            ``AutoTargetTransformer`` module default; a value must be
            strictly positive). Only used when ``target_transform`` is
            ``'auto'``; mirrors ``general.target_transform_skew_threshold``
            and ``ModelTrainer(target_transform_skew_threshold=...)``.
        pruning: Early stopping (pruning) settings.
            A dict with fields: ``enable`` (bool, False by default),
            ``strategy`` ('median' | 'hyperband', 'median' by default),
            ``min_steps`` (int >= 1, 1 by default), ``n_startup_trials``
            (int >= 1, only for 'median', 5 by default), ``reduction_factor``
            (int >= 2, only for 'hyperband', 3 by default). With
            ``enable=False`` or ``None`` every trial runs to completion. For
            validation strategies without natural steps (train_test_split)
            the pruner is not applied.
        high_cardinality_threshold: Cardinality threshold for the
            automatic mode (>= 0). Columns whose number of unique values is
            strictly greater than the threshold are encoded with
            ``high_cardinality_encoding``, the rest with ``encoding``.
            Defaults to 50, as ``general.high_cardinality_threshold``.
            ``None`` (together with ``high_cardinality_encoding=None``) —
            the mode is disabled.
        high_cardinality_encoding: Encoding strategy
            for high-cardinality columns. Set together with
            ``high_cardinality_threshold``. Defaults to 'frequency', as
            ``general.high_cardinality_encoding``.
        hashing_n_components: Number of binary columns per categorical
            column with 'hashing' encoding (>= 1).
        target_encoding_smoothing: Smoothing parameter of the target
            encoding (>= 0).
        target_encoding_fallback: Fallback value of target
            encoding for unknown categories (None — the global mean).
        feature_selection_cfg: Feature
            selection settings. ``None`` — the ``'disabled'`` mode (selection
            is not applied). In ``'always'`` mode the
            ``feature_selector`` step is present in every trial pipeline; in
            ``'disabled'`` mode it is absent; in ``'auto'`` mode Optuna itself
            chooses ``use_feature_selection`` (True/False) on validation
            splits in competition with model hyperparameters. For
            ``isotonic_regression`` selection is forcibly disabled (a
            univariate algorithm).
        complexity_guard_cfg: Settings
            of the adaptive complexity guard for tree/boosting search spaces
            (from ``general.complexity_guard``). ``None`` — the defaults of
            ``general.complexity_guard`` (mode 'apply'); ``{"mode": "off"}``
            disables the guard. When enabled, the dict-based search spaces of trees/boostings are
            tightened depending on ``n`` (effective training-fold rows) and
            ``p`` (features after preprocessing).
        user_hyperparameter_keys: Names of parameters set
            explicitly by the user (``algo.hyperparameters``); the guard
            intersects its ranges with these user ranges and applies
            ``user_range_policy`` on an empty intersection. ``None`` — the
            keys of the dict ``space_overrides`` entry of the algorithm (no
            dict override — no user ranges).
        limit_hyperparameters: Restrict the search to ONLY the
            parameters present in ``space_overrides`` for this algorithm
            (``AlgoCfg.limit_hyperparameters: true``): no ``DEFAULT_SPACES``
            entries are added and the SVR adaptive epsilon is not injected.
            Defaults to False — user ranges override and are merged into
            ``DEFAULT_SPACES``.
        fit_best_model: Whether to train the final model on all
            provided data after the search and return it in the ``model``
            field of the result. Defaults to True. Set to False when only
            the best parameters and score are needed (e.g. the training
            engine's HPO phases — the final model is trained by its own
            trainer): the redundant full-data fit is skipped and the
            ``model`` field of the result is None.
        phase_name: The name of the pipeline phase (e.g.
            'coarse'/'refine') used to deduplicate the WARNING about the
            fallback from the pooled metric to the per-fold mean (emitted
            once per algorithm and phase). ``None`` for direct callers — the
            warning falls back to a generic phase label.
        inf_policy: Policy for ±inf values in numeric features during
            the data validation: ``"as_missing"`` (default, as
            ``general.inf_policy``) — replace with NaN and warn; ``"error"`` —
            reject the data.
        datetime_policy: Policy for datetime/timedelta columns during
            the data validation: ``"expand"`` (default) — replace with
            derived components; ``"drop"`` — drop; ``"error"`` — reject.
        drop_id_like_columns: Whether ID-like columns are dropped
            (default ``False`` — they are only reported with a WARNING).

            The three policies above are applied once, on entry, and both the
            HPO trials and the final best-model fit work on the repaired
            matrix. The defaults are the same as in ``ModelTrainer`` and the
            engine config; the engine forwards the configured ``general.*``
            values to both. The returned ``model`` is a plain
            pipeline: unlike ``ModelTrainer.predict`` it does NOT re-apply
            the datetime expansion, so it expects the repaired schema.
        collect_oof: Whether to keep the out-of-fold predictions of
            every COMPLETED trial with a valid score and return them in
            ``OptimizeResult.oof_predictions`` (the input of the BBC-CV
            estimate). Costs ``n_trials × len(X)`` floats of memory.
            Defaults to False.

    Returns:
        OptimizeResult: The result of the phase — ``model`` (the trained
            model with the best parameters; ``None`` when
            ``fit_best_model=False`` — the fit is skipped), ``params`` (the
            found optimal hyperparameters; in ``'auto'`` mode it contains
            the auxiliary ``use_feature_selection`` key with the selection
            decision), ``score`` (the best raw "optimizer" metric value on
            validation, higher is better), ``trials`` — the frozen
            trials of the current phase ONLY (transferred
            ``previous_trials`` are excluded),
            ``n_trials_evaluated`` — the number of trials actually
            evaluated by the phase (own COMPLETED trials; transferred
            history never counts), and ``trial_stats`` — the aggregated
            statistics of the phase's own trials (the state counters
            requested / completed / pruned / failed and the phase
            duration; see ``TrialStats``).
        None: The "no valid result" signal — ``n_trials=0`` (an empty trial
            list) or no trial of the current phase completed (e.g., every
            trial was turned into ``optuna.TrialPruned`` by a non-fatal
            error, or every trial failed). Transferred history never counts
            toward the current phase validity; the caller (``_run_hpo``)
            treats ``None`` as the failure signal and excludes the algorithm
            from candidates (no fallback to previous-phase parameters).

    Raises:
        ValueError: If ``n_trials`` is a negative integer (or not an
            integer). The value ``n_trials=0`` is allowed and leads to an
            empty trial list → ``None``.
        PydanticCustomError: If a ``custom_metrics`` entry is invalid (a
            ``ValueError``; see ``CustomMetricSpec``).
        HyperoptError: If no search space is defined for the selected
            algorithm, or an invalid ``feature_selection_cfg`` is passed.
        HPOHistoryError: If ``previous_trials`` contain distributions
            incompatible with the current search space (fail fast).
    """
    # Thin wrapper: the keyword arguments are collected into one request
    # object, and the run itself lives in ``hpo.runner``.
    request = HpoRequest(
        algo_name=algo_name,
        metric=metric,
        custom_metrics=validate_custom_metrics(custom_metrics),
        n_trials=n_trials,
        validation_strategy=validation_strategy,
        n_folds=n_folds,
        n_repeats=n_repeats,
        split_aggregation=cast(SplitAggregation, split_aggregation),
        train_test_split_test_size=train_test_split_test_size,
        random_state=random_state,
        sampler_seed=sampler_seed,
        space_overrides=space_overrides,
        user_hyperparameter_keys=(
            None if user_hyperparameter_keys is None else list(user_hyperparameter_keys)
        ),
        limit_hyperparameters=limit_hyperparameters,
        complexity_guard=as_complexity_guard_config(complexity_guard_cfg),
        initial_params=None if initial_params is None else dict(initial_params),
        previous_trials=previous_trials,
        preprocessor=preprocessor,
        categorical_features=categorical_features,
        numerical_features=numerical_features,
        encoding=EncodingSettings(
            encoding=encoding,
            high_cardinality_threshold=high_cardinality_threshold,
            high_cardinality_encoding=high_cardinality_encoding,
            hashing_n_components=hashing_n_components,
            target_encoding_smoothing=target_encoding_smoothing,
            target_encoding_fallback=target_encoding_fallback,
        ),
        preprocessing_override=(
            dict(preprocessing_override)
            if isinstance(preprocessing_override, Mapping)
            else preprocessing_override
        ),
        winsorizer_exclude=(
            None if winsorizer_exclude is None else list(winsorizer_exclude)
        ),
        target_transform=normalize_target_transform(
            target_transform,
            # The engine's no-hold-out mode passes the 'auto' placeholder
            # deliberately: the concrete method is resolved inside every
            # fold (AutoTargetTransformer). Direct callers keep the strict
            # contract (an explicit method is required).
            allow_auto=target_transform is TargetTransform.auto
            or (
                isinstance(target_transform, str)
                and target_transform.strip().lower() == TargetTransform.auto.value
            ),
        ),
        target_transform_skew_threshold=target_transform_skew_threshold,
        feature_selection_cfg=(
            dict(feature_selection_cfg)
            if isinstance(feature_selection_cfg, Mapping)
            else feature_selection_cfg
        ),
        oversampling=OversamplingSettings(
            enable=data_oversampling,
            multiplier=data_oversampling_multiplier,
            algorithm=data_oversampling_algorithm,
            target_bins=data_oversampling_target_bins,
            add_noise=data_oversampling_add_noise,
            noise_level=data_oversampling_noise_level,
        ),
        pruning=None if pruning is None else dict(pruning),
        policies=InputPolicies(
            inf_policy=inf_policy,
            datetime_policy=datetime_policy,
            drop_id_like_columns=drop_id_like_columns,
        ),
        fit_best_model=fit_best_model,
        phase_name=phase_name,
        collect_oof=collect_oof,
    )
    return optimize_request(algo_name, X, y, request)
