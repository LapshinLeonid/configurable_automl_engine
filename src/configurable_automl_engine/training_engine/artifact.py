"""Final training, artifact persistence and the report (Training Engine).

Assembles the ``ModelTrainer`` of an algorithm from the configuration
(``_build_trainer`` — the single assembly point shared with the finalists),
trains and saves the winner (``_fit_and_save``), computes the reported
estimates (OOF score, outer hold-out score, BBC-CV) and builds the result
dict (``persist_artifact``). It may import ``state``, ``data_prep`` and
``hpo_phases`` and must not import ``finalists``, ``select_steps`` or
``component``.
"""

from __future__ import annotations

import copy
import logging
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from configurable_automl_engine.common.casts import as_float, as_scorer
from configurable_automl_engine.common.definitions import (
    WORST_SCORE_THRESHOLD,
    TargetTransform,
)
from configurable_automl_engine.common.errors import InvalidPredictionError
from configurable_automl_engine.common.metrics import (
    BBC_N_BOOTSTRAP,
    BBC_TIME_BUDGET_SECONDS,
    bbc_cv_score,
    get_scorer_object,
    pooled_scorer_value,
    to_sklearn_name,
    to_user_value,
)
from configurable_automl_engine.common.types import (
    Array,
    BoolArray,
    Frame,
    JSONDict,
    Params,
    Scorer,
    Series,
    Target,
    TrainResult,
)
from configurable_automl_engine.preprocessing_presets import (
    merge_preprocessing_overrides,
)
from configurable_automl_engine.trainer import ModelTrainer
from configurable_automl_engine.trainer_params import (
    TrainerConfig,
    build_trainer_settings,
)
from configurable_automl_engine.training_engine.config_parser import (
    AlgoCfg,
    Config,
    ValidationStrategy,
)
from configurable_automl_engine.validation import aggregate_split_scores

from .data_prep import _register_datetime_expansion
from .hpo_phases import _algorithms_as_dict
from .state import PreparedData

_LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
#  Final fit & save                                                           #
# --------------------------------------------------------------------------- #
def _build_trainer(
    algo_name: str,
    algo_cfg: AlgoCfg,
    best_params: Params,
    cfg: Config,
    metric_name_sklearn: str = "r2",
    *,
    validation_strategy: ValidationStrategy | str = "auto",
    n_folds: int = 5,
    test_size: float = 0.2,
    random_state: int | None = None,
    target_transform: TargetTransform = TargetTransform.none,
    repeat_scoring: bool = True,
) -> ModelTrainer:
    """Construct a ``ModelTrainer`` for an algorithm from its configuration.

    The single assembly point for the trainer, used both by the final training
    of the winner (``_fit_and_save``) and by the training of finalists on 100%
    of the data (``_fit_finalist``): it guarantees that both paths pass the
    same preprocessing, oversampling, encoding, feature selection, and
    validation settings to the trainer.

    Args:
        algo_name: The name of the selected algorithm.
        algo_cfg: The algorithm configuration.
        best_params: The found optimal hyperparameters.
        cfg: The common configuration object.
        metric_name_sklearn: The main metric name in sklearn format.
        validation_strategy: The resolved
            validation strategy (the engine passes the method resolved once
            in ``prepare_dataset``, so the final ``val_score`` is computed
            with the same method as the model comparison estimate in HPO).
        n_folds: The number of folds (for 'k_fold').
        test_size: The hold-out size.
        random_state: The engine seed from
            ``general.random_state``; drives the ModelTrainer's data splits
            and model seeds. ``None`` — non-reproducible final training.
        target_transform: The target transformation of the ``model`` step
            (``general.target_transform``): the same transformation the HPO
            trials trained on, so the final (and hold-out) model matches the
            search. Default ``TargetTransform.none``. The
            ``general.target_transform_skew_threshold`` of the run is
            forwarded into the trainer settings, so the fold-local ``auto``
            resolution inside the trainer uses the same threshold as the
            HPO trials.
        repeat_scoring: Whether to run the repeated validation scoring of
            ``general.n_repeats``. The hold-out trainer discards its
            validation scores, so it passes ``False`` and uses one split.

    Raises:
        ValueError: If ``best_params`` is ``None`` (a signal of a complete HPO
            failure).
    """
    if best_params is None:
        raise ValueError(
            f"Algorithm '{algo_name}' produced no hyperparameters "
            "(best_params is None): HPO phase failed completely. The algorithm "
            "should have been excluded before the final fit."
        )
    # The HPO winner's feature selection decision: in 'auto' mode the
    # "use_feature_selection" key is fixed in the Optuna best_params; in
    # 'always'/'disabled' modes the key is absent -> None, and ModelTrainer
    # resolves the activity itself from the configuration. The helper key is
    # popped from a copy: the original best_params (also returned in
    # result["params"]) is not mutated, and "use_feature_selection" is
    # guaranteed not to leak into the ModelTrainer hyperparameters.
    # ``isotonic_feature`` is the informational name of the numerical feature
    # selected by the isotonic HPO (reported in the params, not a constructor
    # or data-adapter hyperparameter) — it is popped for the same reason.
    trainer_params = dict(best_params)
    fs_active = trainer_params.pop("use_feature_selection", None)
    trainer_params.pop("isotonic_feature", None)

    general = cfg.general
    n_repeats = general.n_repeats if repeat_scoring else 1
    split_aggregation = general.split_aggregation if repeat_scoring else "median"
    oversampling = cfg.oversampling
    return ModelTrainer(
        build_trainer_settings(
            TrainerConfig(
                algorithm=algo_name,
                hyperparams=trainer_params,
                metric=metric_name_sklearn,
                # The engine seed: the ModelTrainer's data splits and model seeds
                # follow ``general.random_state`` (None — a non-reproducible fit).
                random_state=random_state,
                data_oversampling=oversampling.enable,
                data_oversampling_multiplier=oversampling.multiplier,
                data_oversampling_algorithm=oversampling.algorithm,
                data_oversampling_target_bins=oversampling.target_bins,
                data_oversampling_add_noise=oversampling.add_noise,
                data_oversampling_noise_level=oversampling.noise_level,
                serialization_format=general.serialization_format,
                encoding_strategy=general.categorical_encoding,
                additional_metrics=general.additional_metrics,
                custom_metrics=general.custom_metrics,
                # The run-level default (general.preprocessing) and the
                # per-algorithm block are merged into the single public
                # ``preprocessing_override`` argument of ModelTrainer: the
                # algorithm level wins per field.
                preprocessing_override=merge_preprocessing_overrides(
                    general.preprocessing, algo_cfg.preprocessing
                ),
                high_cardinality_threshold=general.high_cardinality_threshold,
                high_cardinality_encoding=general.high_cardinality_encoding,
                hashing_n_components=general.hashing_n_components,
                target_encoding_smoothing=general.target_encoding_smoothing,
                target_encoding_fallback=general.target_encoding_fallback,
                feature_selection_cfg=general.feature_selection,
                feature_selection_active=cast(bool | None, fs_active),
                validation_strategy=validation_strategy,
                n_folds=n_folds,
                test_size=test_size,
                n_repeats=n_repeats,
                split_aggregation=split_aggregation,
                # The final fit treats the data exactly as the pipeline entry
                # point: prepare_dataset has already applied the policies, so
                # re-validation is a no-op; the ID-like WARNING is suppressed
                # because it was already reported there once.
                inf_policy=general.inf_policy,
                datetime_policy=general.datetime_policy,
                drop_id_like_columns=general.drop_id_like_columns,
                warn_id_like=False,
                target_transform=target_transform,
                target_transform_skew_threshold=(
                    general.target_transform_skew_threshold
                ),
                # The engine's no-hold-out mode keeps the 'auto' placeholder in the
                # settings: the concrete method is resolved fold-locally inside
                # every fit (AutoTargetTransformer). The strict public contract
                # ('auto' rejected) is preserved for direct callers.
                allow_auto_target_transform=target_transform is TargetTransform.auto,
            )
        )
    )


def _fit_and_save(
    algo_name: str,
    algo_cfg: AlgoCfg,
    X: Frame,
    y: Target,
    best_params: Params,
    model_path: Path,
    cfg: Config,
    metric_name_sklearn: str = "r2",
    *,
    validation_strategy: ValidationStrategy | str = "auto",
    n_folds: int = 5,
    test_size: float = 0.2,
    random_state: int | None = None,
    datetime_expansion: dict[str, list[str]] | None = None,
    target_transform: TargetTransform = TargetTransform.none,
) -> ModelTrainer:
    """Train the final model and save the result to disk.

    Args:
        algo_name: The name of the selected algorithm.
        algo_cfg: The algorithm configuration with the trainer path.
        X: The full feature matrix for training.
        y: The full target vector.
        best_params: The found optimal hyperparameters.
        model_path: The path to save the model file to.
        cfg: The common configuration object used to obtain the
            oversampling settings.
        metric_name_sklearn: The main metric name in sklearn format.
        validation_strategy: The resolved
            validation strategy of the final model.
        n_folds: The number of folds (for 'k_fold').
        test_size: The hold-out size (a fraction or a number
            of rows after 'auto' resolution).
        random_state: The engine seed (``general.random_state``)
            for the final model's splits and model seeds.
        datetime_expansion: The datetime
            expansion applied upstream (``PreparedData.datetime_expansion``);
            registered on the trainer before saving so that the artifact
            accepts the raw input schema.
        target_transform: The target transformation of the ``model`` step
            (``general.target_transform``); forwarded to the trainer so the
            final model trains on the transformed target like the HPO trials.

    Raises:
        ValueError: If ``best_params`` is ``None`` — a sign that HPO returned
            no valid hyperparameters (protection against the TypeError
            'NoneType' object is not iterable).
    """
    trainer = _build_trainer(
        algo_name,
        algo_cfg,
        best_params,
        cfg,
        metric_name_sklearn=metric_name_sklearn,
        validation_strategy=validation_strategy,
        n_folds=n_folds,
        test_size=test_size,
        random_state=random_state,
        target_transform=target_transform,
    )
    # The expansion is registered BEFORE fit: the datetime-derived component
    # columns are excluded from winsorization when the preprocessor is
    # assembled (year/month/day features are bounded by construction).
    _register_datetime_expansion(trainer, datetime_expansion)
    trainer.fit(X, y)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    trainer.save(model_path)
    return trainer


def _finite_float_or_none(value: object) -> float | None:
    """Normalize an optional numeric trainer statistic to a finite float."""
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        return None
    normalized = as_float(value)
    return normalized if np.isfinite(normalized) else None


def _effective_repeat_count(trainer: ModelTrainer) -> int:
    """Return the number of repeats the final trainer actually scored.

    ``repeat_scores_`` is ``None`` for a single-split run (and for an
    artifact that does not record the field); its length is the effective
    repeat count. Reading the trainer state instead of the config keeps a
    strategy whose repeats were ignored (``loo``) reported as one split.
    """
    repeat_scores = getattr(trainer, "repeat_scores_", None)
    if isinstance(repeat_scores, (list, tuple)) and repeat_scores:
        return len(repeat_scores)
    return 1


def _add_repeat_statistics(
    result: TrainResult,
    trainer: ModelTrainer,
    winner_repeat_scores: tuple[float, ...] | None = None,
    oof_score_std: float | None = None,
) -> None:
    """Attach the multi-split spread to the dict result.

    The aggregate values (``score`` / ``oof_score``) keep their existing
    keys, so a single-split run produces the plain report. With
    more than one repeat the dict additionally carries ``n_repeats`` and the
    finite spreads of the winner and OOF estimates. The keys are omitted for
    a single split and for non-finite/absent statistics.

    ``score_std`` must describe the same estimate as ``result["score"]``.
    With a reserved outer hold-out the artifact trainer is refit on all rows,
    so its repeat scores are not the HPO selection scores; the caller passes
    the winner trial's ``repeat_scores`` to keep the pair consistent.
    ``oof_score_std`` is computed by ``_oof_score_with_std_in_user_metric``
    from the same per-repeat comparison-metric values as ``oof_score``.
    """
    if winner_repeat_scores is not None:
        n_repeats = len(winner_repeat_scores)
        finite_winner_scores = [
            float(value)
            for value in winner_repeat_scores
            if np.isfinite(value) and float(value) > WORST_SCORE_THRESHOLD
        ]
        score_std = (
            float(np.std(finite_winner_scores))
            if len(finite_winner_scores) > 1
            else None
        )
    else:
        n_repeats = _effective_repeat_count(trainer)
        score_std = _finite_float_or_none(getattr(trainer, "score_std", None))
    if n_repeats <= 1:
        return
    result["n_repeats"] = n_repeats
    if score_std is not None:
        result["score_std"] = score_std
    normalized_oof_std = _finite_float_or_none(oof_score_std)
    if normalized_oof_std is not None:
        result["oof_score_std"] = normalized_oof_std


def _pooled_raw_oof_metric(
    scorer: Scorer, oof_true: Array, oof_pred: object, expected: BoolArray
) -> float | None:
    """Return the pooled raw scorer value on one OOF vector, if possible.

    The value is masked by the split-design ``expected`` mask (the validation
    rows of the split the OOF vector belongs to): rows outside it stay masked
    out even when finite, and a non-finite prediction on an expected row
    raises ``InvalidPredictionError`` (caught here → ``None``) instead of
    being silently scored on the predicted subset."""
    try:
        oof_pred_arr = np.asarray(cast(ArrayLike, oof_pred), dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None
    if oof_true.shape != oof_pred_arr.shape:
        return None
    expected_arr = np.asarray(expected, dtype=bool).reshape(-1)
    if expected_arr.shape != oof_true.shape:
        return None
    if not np.any(expected_arr & np.isfinite(oof_true)):
        return None
    try:
        return float(
            pooled_scorer_value(scorer, oof_true, oof_pred_arr, expected=expected_arr)
        )
    except (ValueError, TypeError):
        return None


def _rmse_user_repeat_values(
    metric_user: str, oof_repeat_scores: object
) -> list[float]:
    """Convert the finite RMSE repeat scores into user-semantic values."""
    if not isinstance(oof_repeat_scores, (list, tuple)):
        return []
    return [
        float(to_user_value(metric_user, -float(value)))
        for value in oof_repeat_scores
        if np.isfinite(value) and float(value) > WORST_SCORE_THRESHOLD
    ]


def _rmse_oof_score_with_std_in_user_metric(
    metric_user: str,
    oof_aggregate: object,
    oof_repeat_scores: object,
) -> tuple[float | None, float | None]:
    """Build the RMSE-family OOF aggregate and its per-repeat spread."""
    if oof_aggregate is None or not np.isfinite(cast(ArrayLike, oof_aggregate)):
        return None, None
    user_repeats = _rmse_user_repeat_values(metric_user, oof_repeat_scores)
    std = float(np.std(user_repeats)) if len(user_repeats) > 1 else None
    return to_user_value(metric_user, -as_float(oof_aggregate)), std


def _select_oof_repeat_pairs(
    trainer: ModelTrainer, oof_repeat_scores: object
) -> list[tuple[Target, BoolArray]] | None:
    """Select the per-repeat OOF vectors with their split-design masks.

    The mask of each vector is the trainer's ``oof_expected_by_repeat_`` /
    ``oof_expected_`` (the validation rows of the split design). The
    per-repeat vectors are filtered by the finite repeat scores, and the
    masks are filtered identically.

    When the trainer keeps no split-design mask, ``None`` is returned and no
    OOF score is reported: deriving a mask from ``np.isfinite(prediction)``
    would score the model on its private predicted subset — the masking
    pattern the metric-honesty invariant forbids. This affects only a trainer
    without masks (a pre-``oof_expected`` artifact); the in-run path always
    carries them."""
    repeat_vectors = getattr(trainer, "oof_predictions_by_repeat_", None)
    repeat_expected = getattr(trainer, "oof_expected_by_repeat_", None)
    if isinstance(repeat_vectors, (list, tuple)) and len(repeat_vectors) > 1:
        vectors: list[Target] = list(repeat_vectors)
        if isinstance(repeat_expected, (list, tuple)) and len(repeat_expected) == len(
            vectors
        ):
            expecteds: list[BoolArray] = [
                np.asarray(mask, dtype=bool).reshape(-1) for mask in repeat_expected
            ]
        else:
            return None
        pairs = list(zip(vectors, expecteds, strict=True))
        if isinstance(oof_repeat_scores, (list, tuple)) and len(
            oof_repeat_scores
        ) == len(pairs):
            pairs = [
                (vector, mask)
                for (vector, mask), repeat_score in zip(
                    pairs, oof_repeat_scores, strict=True
                )
                if np.isfinite(repeat_score)
            ]
        return pairs
    single_vector = getattr(trainer, "oof_predictions_", None)
    if single_vector is None:
        return None
    single_expected = getattr(trainer, "oof_expected_", None)
    if single_expected is None:
        return None
    return [(single_vector, np.asarray(single_expected, dtype=bool).reshape(-1))]


def _raw_and_user_oof_scores(
    metric_user: str,
    y: Series,
    pairs: list[tuple[Target, BoolArray]],
) -> tuple[list[float], list[float]] | None:
    """Score every OOF vector with the pooled scorer in raw and user semantics."""
    try:
        oof_true = np.asarray(y, dtype=float).reshape(-1)
        scorer = get_scorer_object(metric_user, global_y=oof_true)
    except Exception as err:  # noqa: BLE001 — a bad metric must not crash the report
        _LOG.warning(
            "OOF score could not be computed for metric '%s': %s", metric_user, err
        )
        return None

    raw_scores: list[float] = []
    for vector, expected in pairs:
        raw = _pooled_raw_oof_metric(as_scorer(scorer), oof_true, vector, expected)
        if raw is not None and np.isfinite(raw):
            raw_scores.append(raw)
    if not raw_scores:
        return None
    user_scores = [float(to_user_value(metric_user, raw)) for raw in raw_scores]
    return raw_scores, user_scores


def _oof_score_with_std_in_user_metric(
    metric_user: str,
    trainer: ModelTrainer,
    y: Series,
) -> tuple[float | None, float | None]:
    """Compute the OOF aggregate and its per-repeat spread.

    The OOF channel is built on the same splits that HPO used to select the
    winner and its hyperparameters, so the value carries the same best-of-N
    selection bias as ``result["score"]`` (on ``k_fold``/``loo`` without an
    outer hold-out it equals the best-trial score for pooled metrics). It is
    a diagnostic, not an independent estimate of generalization: the honest
    estimate is ``result["holdout_score"]``.

    For the RMSE family the trainer already stores the aggregate over
    repeats (median or mean by ``split_aggregation``), so it is used
    directly. Other metrics are recomputed on every per-repeat OOF vector and
    combined by the same policy. The spread is computed in the same
    comparison metric (never from the trainer's ``RMSE_oof`` diagnostics) so
    the report always pairs ``oof_score`` with the matching std. A trainer
    without per-repeat vectors (for example a saved artifact without the
    per-repeat field) falls back to its representative ``oof_predictions_``
    vector and no spread.

    Args:
        metric_user: The user-facing comparison metric name.
        trainer: The trained ``ModelTrainer`` (OOF attributes populated).
        y: The full target vector (for the OOF rows alignment).

    Returns:
        ``(aggregate in user semantics, per-repeat std or None)``.
    """
    is_rmse = to_sklearn_name(metric_user) == "neg_root_mean_squared_error"
    oof_aggregate = getattr(trainer, "oof_score_", None)
    oof_repeat_scores = getattr(trainer, "oof_repeat_scores_", None)
    if is_rmse:
        return _rmse_oof_score_with_std_in_user_metric(
            metric_user, oof_aggregate, oof_repeat_scores
        )

    if isinstance(oof_repeat_scores, (list, tuple)) and not any(
        np.isfinite(value) for value in oof_repeat_scores
    ):
        return None, None
    pairs = _select_oof_repeat_pairs(trainer, oof_repeat_scores)
    if pairs is None:
        return None, None
    computed = _raw_and_user_oof_scores(metric_user, y, pairs)
    if computed is None:
        return None, None
    raw_scores, user_scores = computed
    if len(pairs) > 1:
        raw = float(
            aggregate_split_scores(
                raw_scores, getattr(trainer, "split_aggregation", "median")
            )
        )
        if not np.isfinite(raw):
            return None, None
    else:
        raw = raw_scores[0]
    std = float(np.std(user_scores)) if len(user_scores) > 1 else None
    return to_user_value(metric_user, raw), std


def _compute_holdout_score(
    *,
    cfg: Config,
    winner_cfg: AlgoCfg,
    prepared: PreparedData,
    winner_algo: str,
    final_params: Params,
) -> float:
    """Compute the honest hold-out score of the winner.

    Trains the winning algorithm with its best parameters on the train part
    of the reserved outer hold-out (the rows that were split off before HPO),
    predicts the hold-out rows, and returns the comparison metric
    (``general.comparison_metric``) in user semantics. The final artifact is
    still trained on ALL data by ``persist_artifact``; this estimate is a
    true out-of-sample quality of the chosen pipeline configuration.

    Args:
        cfg: The configuration object.
        winner_cfg: The configuration of the winning algorithm.
        prepared: The prepared data and settings (X/y are the
            TRAIN part of the outer split; ``holdout_X``/``holdout_y`` are
            the reserved rows).
        winner_algo: The winning algorithm name.
        final_params: The winner's best hyperparameters.


    Returns:
        float: The comparison metric value on the hold-out rows in user
            semantics. ``float("nan")`` when the estimate cannot be computed
            (including a model that returned non-finite predictions on the
            hold-out rows — the failure is logged with its reason).
    """
    try:
        if prepared.holdout_X is None or prepared.holdout_y is None:
            return float("nan")
        # The trainer is assembled through the same single point as the final
        # fit (``_build_trainer``): the feature-selection helper key
        # (``use_feature_selection``) is popped from a copy by the same
        # contract. The validation parameters are forwarded so the pipeline
        # matches the engine's fit.
        holdout_trainer = _build_trainer(
            winner_algo,
            winner_cfg,
            final_params,
            cfg,
            metric_name_sklearn=to_sklearn_name(prepared.metric_user),
            validation_strategy=prepared.resolved_validation,
            n_folds=prepared.resolved_n_folds,
            test_size=prepared.resolved_test_size,
            random_state=prepared.random_state,
            target_transform=cfg.general.target_transform,
            repeat_scoring=False,
        )
        # The expansion is registered BEFORE fit: the datetime-derived
        # component columns are excluded from winsorization.
        _register_datetime_expansion(holdout_trainer, prepared.datetime_expansion)
        # Train on the train part of the outer split only: the hold-out rows
        # never participate in the fit, so the estimate on them is honest.
        holdout_trainer.fit(prepared.X, prepared.y)
        pred = np.asarray(
            holdout_trainer.predict(prepared.holdout_X), dtype=float
        ).reshape(-1)
        true = np.asarray(prepared.holdout_y, dtype=float).reshape(-1)
        # The hold-out rows are rows the model was REQUIRED to predict: a
        # non-finite (NaN/Inf) prediction is a quality defect of the model
        # (not a coverage gap), so it is NOT masked out of the estimate —
        # a model that fails on most of the hold-out rows must not get a
        # good score from the few rows it happened to predict (the values
        # are never replaced with zeros). The error is caught by the outer
        # handler: the estimate becomes NaN and the failure is logged.
        if not np.isfinite(pred).all():
            raise InvalidPredictionError(
                "Model returned non-finite predictions for validation samples "
                f"({int((~np.isfinite(pred)).sum())} of {len(pred)} hold-out rows)"
            )
        mask = np.isfinite(true)
        if not np.any(mask):
            return float("nan")
        scorer = get_scorer_object(
            prepared.metric_user,
            global_y=np.asarray(prepared.y, dtype=float).reshape(-1),
        )
        # Every hold-out row is one the model was required to predict (the
        # non-finite prediction check above already passed); the finite-target
        # mask only drops rows with a non-finite target.
        raw = pooled_scorer_value(
            as_scorer(scorer),
            true[mask],
            pred[mask],
            expected=np.ones(int(mask.sum()), dtype=bool),
        )
        if not np.isfinite(raw):
            return float("nan")
        return to_user_value(prepared.metric_user, raw)
    except Exception as err:  # noqa: BLE001 — a hold-out estimate failure is non-fatal
        _LOG.warning(
            "Hold-out score could not be computed for winner '%s': %s",
            winner_algo,
            err,
        )
        return float("nan")


def persist_artifact(
    *,
    cfg: Config,
    prepared: PreparedData,
    winner_algo: str,
    final_score: float,
    final_params: Params,
    model_path_override: str | Path | None,
    disqualified_algorithms: dict[str, str],
    pre_trained_trainer: ModelTrainer | None = None,
    sanity_gate_sections: dict[str, JSONDict] | None = None,
    complexity_guard_sections: JSONDict | None = None,
    n_trials_evaluated: int | None = None,
    oof_pool: list[Array] | None = None,
    winner_repeat_scores: tuple[float, ...] | None = None,
) -> TrainResult:
    """Final training of the winner, artifact persistence, and report assembly.

    Pipeline step 5. Trains the winning algorithm's model on the full dataset
    via ``_fit_and_save`` (or reuses the already-trained finalist of the
    terminal ``sanity_gate`` select step), saves the artifact to disk and
    builds the result dict. The report keys and the semantics of ``score``,
    ``oof_score``, ``holdout_score`` and ``bbc_score`` are documented in
    API_REFERENCE.md ("Training results"); the keys are added to the result
    only when their data is present.

    Args:
        cfg: The configuration object.
        prepared: The prepared data and settings.
        winner_algo: The name of the winning algorithm (from the terminal
            select step context).
        final_score: The raw winner score (already passed the
            ``is_valid_winner_score`` invariant).
        final_params: The winner's best hyperparameters.
        model_path_override: An alternative model save
            path.
        disqualified_algorithms: Disqualified algorithms
            (name → reason); added to the result when present.
        pre_trained_trainer: The winner's already-trained
            ``ModelTrainer`` on 100% of the data (terminal ``sanity_gate``
            select step). If given, retraining is NOT performed — the artifact
            is saved from it (finalists are trained once). Exception: when
            ``general.holdout_fraction`` is set, the pre-trained finalist
            covered only the train part of the outer split, so it is NOT
            reused — the artifact is refit on ALL data (train + hold-out
            concatenated in ``full_X``/``full_y``) via ``_fit_and_save``.
        sanity_gate_sections: Report
            sections of the ``sanity_gate`` select steps (key — the phase
            name).
        complexity_guard_sections: Aggregated report
            section of the adaptive complexity guard: key ``"parameters"`` —
            the list of "before → after" records (with the reason, size mode,
            ``n``/``p``, ``leaf_min``, level, and the applied flag).
        n_trials_evaluated: The number of trials actually
            evaluated by the winner's HPO phase (own COMPLETED trials;
            transferred history never counts). ``None`` or 0 (unknown) — the
            key is omitted from the result.
        oof_pool: The OOF prediction matrices of
            all evaluated trials (``PhaseContext.oof_pool``); empty or
            ``None`` — ``bbc_score`` is not reported.
        winner_repeat_scores: The per-repeat scores of the HPO trial behind
            ``final_score`` (``None`` for a single split or an unavailable
            record). They provide ``score_std`` for the same estimate as the
            reported winner score.

    Returns:
        TrainResult: A dict with the training results.

    Raises:
        Exception: The final training/saving error is propagated (logged
            before being re-raised).
    """
    model_path = Path(model_path_override or cfg.general.path_to_model)
    winner_cfg = _algorithms_as_dict(cfg.algorithms)[winner_algo]
    full_X, full_y = _full_training_data(prepared)
    trainer = _fit_or_reuse_trainer(
        cfg=cfg,
        prepared=prepared,
        winner_algo=winner_algo,
        winner_cfg=winner_cfg,
        full_X=full_X,
        full_y=full_y,
        final_params=final_params,
        model_path=model_path,
        pre_trained_trainer=pre_trained_trainer,
    )

    result = _base_result(
        cfg=cfg,
        prepared=prepared,
        winner_algo=winner_algo,
        final_score=final_score,
        final_params=final_params,
        model_path=model_path,
    )
    oof_score_std = _attach_oof_score(result, prepared, trainer, full_y)
    _attach_report_metadata(
        result,
        cfg=cfg,
        trainer=trainer,
        n_trials_evaluated=n_trials_evaluated,
        disqualified_algorithms=disqualified_algorithms,
        sanity_gate_sections=sanity_gate_sections,
        complexity_guard_sections=complexity_guard_sections,
    )
    _add_repeat_statistics(
        result, trainer, winner_repeat_scores, oof_score_std=oof_score_std
    )
    _attach_honest_estimates(
        result,
        cfg=cfg,
        prepared=prepared,
        winner_algo=winner_algo,
        winner_cfg=winner_cfg,
        final_params=final_params,
        oof_pool=oof_pool,
    )
    return result


def _full_training_data(prepared: PreparedData) -> tuple[Frame, Series]:
    """Return the final-training data (train part plus reserved hold-out)."""
    if prepared.holdout_X is None or prepared.holdout_y is None:
        return prepared.X, prepared.y
    full_X = pd.concat([prepared.X, prepared.holdout_X], axis=0)
    full_y = pd.concat([prepared.y, prepared.holdout_y], axis=0)
    _LOG.info(
        "Refitting the final model on ALL data (%d train + %d hold-out rows); "
        "the hold-out score remains an honest estimate of the winner on "
        "the reserved rows.",
        len(prepared.X),
        len(prepared.holdout_X),
    )
    return full_X, full_y


def _fit_or_reuse_trainer(
    *,
    cfg: Config,
    prepared: PreparedData,
    winner_algo: str,
    winner_cfg: AlgoCfg,
    full_X: Frame,
    full_y: Target,
    final_params: Params,
    model_path: Path,
    pre_trained_trainer: ModelTrainer | None,
) -> ModelTrainer:
    """Reuse the pre-trained finalist or fit and save the final model."""
    try:
        if pre_trained_trainer is not None and prepared.holdout_X is None:
            trainer = pre_trained_trainer
            _register_datetime_expansion(trainer, prepared.datetime_expansion)
            model_path.parent.mkdir(parents=True, exist_ok=True)
            trainer.save(model_path)
        else:
            trainer = _fit_and_save(
                winner_algo,
                winner_cfg,
                full_X,
                full_y,
                final_params,
                model_path,
                cfg,
                metric_name_sklearn=prepared.metric_sklearn,
                validation_strategy=prepared.resolved_validation,
                n_folds=prepared.resolved_n_folds,
                test_size=prepared.resolved_test_size,
                random_state=cfg.general.random_state,
                datetime_expansion=prepared.datetime_expansion,
                target_transform=cfg.general.target_transform,
            )
        _LOG.info("Model saved to %s", model_path.resolve())
    except Exception as e:
        _LOG.error(f"Failed to save final model: {e}")
        raise
    return trainer


def _base_result(
    *,
    cfg: Config,
    prepared: PreparedData,
    winner_algo: str,
    final_score: float,
    final_params: Params,
    model_path: Path,
) -> TrainResult:
    """Build the mandatory part of the training results."""
    return {
        "algorithm": winner_algo,
        "score": to_user_value(prepared.metric_user, final_score),
        "metric": prepared.metric_user,
        "params": final_params,
        "model_path": str(model_path),
        "random_state": cfg.general.random_state,
    }


def _attach_oof_score(
    result: TrainResult,
    prepared: PreparedData,
    trainer: ModelTrainer,
    full_y: Series,
) -> float | None:
    """Attach the pooled OOF estimate and return its spread."""
    oof_score, oof_score_std = _oof_score_with_std_in_user_metric(
        prepared.metric_user, trainer, full_y
    )
    if oof_score is not None:
        result["oof_score"] = oof_score
    return oof_score_std


def _attach_report_metadata(
    result: TrainResult,
    *,
    cfg: Config,
    trainer: ModelTrainer,
    n_trials_evaluated: int | None,
    disqualified_algorithms: dict[str, str],
    sanity_gate_sections: dict[str, JSONDict] | None,
    complexity_guard_sections: JSONDict | None,
) -> None:
    """Attach the optional report sections (counts, audits, extra metrics)."""
    if n_trials_evaluated is not None and int(n_trials_evaluated) > 0:
        result["n_trials_evaluated"] = int(n_trials_evaluated)
    if disqualified_algorithms:
        result["disqualified_algorithms"] = dict(disqualified_algorithms)
    if sanity_gate_sections:
        result["sanity_gate"] = copy.deepcopy(sanity_gate_sections)
    if complexity_guard_sections:
        result["complexity_guard"] = copy.deepcopy(complexity_guard_sections)
    if cfg.general.additional_metrics:
        result["additional_metrics"] = dict(trainer.additional_scores)


def _attach_honest_estimates(
    result: TrainResult,
    *,
    cfg: Config,
    prepared: PreparedData,
    winner_algo: str,
    winner_cfg: AlgoCfg,
    final_params: Params,
    oof_pool: list[Array] | None,
) -> None:
    """Attach the hold-out and BBC-CV honest estimates when available."""
    if prepared.holdout_X is not None and prepared.holdout_y is not None:
        result["holdout_score"] = _compute_holdout_score(
            cfg=cfg,
            winner_cfg=winner_cfg,
            prepared=prepared,
            winner_algo=winner_algo,
            final_params=final_params,
        )
    if oof_pool and prepared.holdout_X is None:
        bbc_score = _bbc_score_in_user_metric(
            prepared.metric_user,
            oof_pool,
            prepared.y,
            prepared.random_state,
            n_bootstrap=cfg.general.bbc_n_bootstrap,
            time_budget=cfg.general.bbc_time_budget_seconds,
        )
        if bbc_score is not None:
            result["bbc_score"] = bbc_score


def _bbc_score_in_user_metric(
    metric_user: str,
    oof_pool: list[Array],
    y: Series,
    random_state: int | None,
    *,
    n_bootstrap: int = BBC_N_BOOTSTRAP,
    time_budget: float | None = BBC_TIME_BUDGET_SECONDS,
) -> float | None:
    """Compute the BBC-CV estimate in the comparison metric semantics.

    Args:
        metric_user: The user-facing comparison metric name.
        oof_pool: The OOF prediction matrices of all
            evaluated trials (``(n_trials × n_repeats, n_rows)`` each).
        y: The target vector the OOF rows are aligned to.
        random_state: The bootstrap seed (the engine seed).
        n_bootstrap: The number of bootstrap resamples.
        time_budget: The wall-clock budget of the bootstrap loop in seconds;
            ``None`` or ``0`` — no limit.
    """
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    matrices = [m for m in oof_pool if m.ndim == 2 and m.shape[1] == len(y_arr)]
    if len(matrices) != len(oof_pool):
        _LOG.warning(
            "BBC-CV: %d OOF matrix(es) are not aligned to the %d target rows "
            "and are ignored.",
            len(oof_pool) - len(matrices),
            len(y_arr),
        )
    if not matrices:
        return None
    try:
        scorer = get_scorer_object(metric_user, global_y=y_arr)
        raw = bbc_cv_score(
            scorer,
            y_arr,
            np.vstack(matrices),
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            time_budget=time_budget,
        )
    except Exception as err:  # noqa: BLE001 — a BBC-CV failure must not crash the report
        _LOG.warning("BBC-CV estimate could not be computed: %s", err)
        return None
    return to_user_value(metric_user, raw)
