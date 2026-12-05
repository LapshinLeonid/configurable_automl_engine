"""Shared state of the training pipeline (Training Engine).

The dataclasses exchanged between the pipeline steps: the per-algorithm HPO
record (``PhaseResult``), the prepared data (``PreparedData``), the phase
context (``PhaseContext``), the finalists and the robust winner result
(``FinalistCandidate`` / ``RobustWinnerResult``), the HPO worker payloads
(``_HPOWorkerResult`` / ``_HpoPhaseSpec``) and the step outcomes
(``TargetDomainOutcome`` / ``WorkerOutcome`` / ``SelectOutcome``) that
``component`` applies to the ``PhaseContext``. The module holds data only, so
the step modules can share these types without importing each other. It must
not import any other pipeline step module (``data_prep``, ``hpo_phases``,
``finalists``, ``select_steps``, ``artifact``, ``component``).
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from optuna.trial import FrozenTrial

from configurable_automl_engine.common.custom_metrics import CustomMetricSpec
from configurable_automl_engine.common.definitions import TargetTransform
from configurable_automl_engine.common.types import (
    Array,
    DataFrame,
    JSONDict,
    Params,
    Predictor,
    Series,
    Target,
)
from configurable_automl_engine.hpo.types import TrialStats
from configurable_automl_engine.training_engine.config.sanity_gate import (
    SanityGateMode,
)
from configurable_automl_engine.training_engine.config_parser import (
    AlgoCfg,
    FeatureSelectionCfg,
    HPOPhaseCfg,
    ValidationStrategy,
)

from .sanity_gate import SanityCheckResult

if TYPE_CHECKING:
    from configurable_automl_engine.hpo.complexity_guard import (
        ComplexityGuardConfig,
    )
    from configurable_automl_engine.preprocessing_presets import (
        PreprocessingOverride,
    )
    from configurable_automl_engine.trainer import ModelTrainer
    from configurable_automl_engine.training_engine.config.complexity_guard import (
        ComplexityGuardCfg,
    )

__all__ = [
    "FinalistCandidate",
    "PhaseContext",
    "PhaseResult",
    "PhaseTiming",
    "PreparedData",
    "RobustWinnerResult",
    "SelectOutcome",
    "TargetDomainOutcome",
    "WorkerOutcome",
    "_HPOWorkerResult",
    "_HpoPhaseSpec",
]


@dataclass(frozen=True)
class PhaseResult:
    """Result of an HPO phase for a single algorithm.

    The single record of the pipeline working set
    (``PhaseContext.working_set: dict[str, PhaseResult]``): the CV score,
    the best parameters and the parallel trials in one place.
    The select steps narrow the working set by rebuilding the dict — the
    ``trials`` travel with the record automatically (no separate
    synchronization).

    Attributes:
        score (float): The raw CV score of the phase (optimizer semantics,
            higher is better). Already passes the ``is_valid_winner_score``
            invariant.
        params (Params): The best found hyperparameters.
        trials (list[FrozenTrial]): The Optuna trials of the current phase
            ONLY (transferred TPE history is excluded); passed as
            ``previous_trials`` to the next HPO phase (refine warm-start).
        complexity_guard (list[JSONDict]): Log records of the adaptive
            complexity guard for the phase (one per restricted parameter,
            "before → after" with the reason). Empty when the guard
            produced no records.
        n_trials_evaluated (int): The number of trials actually evaluated by
            the phase (own COMPLETED trials; transferred history never
            counts). Reported in ``result["n_trials_evaluated"]`` next to the
            best-trial ``score``: the score is the maximum over exactly these
            trials, so a larger count implies a more optimistic score.
            Defaults to 0 when the count is unknown.
        oof_predictions (np.ndarray | None): The out-of-fold predictions of
            the phase's completed trials, shape
            ``(n_trials × n_repeats, n_rows)`` — one row per repeat of every
            trial (the BBC-CV input); ``None`` when OOF collection is off.
        trial_stats (TrialStats): The aggregated statistics of the phase's
            own trials (state counters: requested / completed / pruned /
            failed, and the phase duration) — the input of the Trials and
            "number of failed trials" columns of the leaderboard.
    """

    score: float
    params: Params
    trials: list[FrozenTrial] = field(default_factory=list)
    complexity_guard: list[JSONDict] = field(default_factory=list)
    n_trials_evaluated: int = 0
    oof_predictions: Array | None = None
    trial_stats: TrialStats = field(default_factory=TrialStats)


@dataclass(frozen=True)
class FinalistCandidate:
    """A two-stage selection finalist: a model trained on 100% of the data.

    Assembled before ``select_robust_winner`` (finalists are trained on the
    full data exactly once; the result is reused for ``RMSE_full``, the audit,
    and the report — no duplicated training).

    Attributes:
        algo_name (str): The algorithm name.
        model (Predictor | None): The pipeline trained on 100% of the data
            (``trainer.pipeline``) or ``None`` when the trainer has no fitted
            pipeline; used by the audit (circuit B) and for ``y_pred_full``
            predictions.
        params (Params): The best hyperparameters from HPO
            (``phase_results[algo_name].params``).
        cv_score (float): The raw score from the HPO phase (optimizer
            semantics); used by the ``cv_best`` select step and the report.
        rmse_oof (float | None): The finalist's aggregated ``RMSE_oof``
            (median or mean of the per-repeat values, as configured by
            ``split_aggregation``; ``trainer.oof_score_``); ``None`` if an
            OOF estimate is impossible. Reported and used as the fallback
            tie-break; the primary ranking uses the common-row RMSE computed
            from ``y_pred_oof`` (see ``robust_winner.common_row_rmse``).
        rmse_oof_std (float | None): The standard deviation of the per-repeat
            ``RMSE_oof`` values (``None`` when ``n_repeats = 1`` or no repeat
            is valid).
        y_pred_oof (Target | None): The OOF prediction vector
            (``trainer.oof_predictions_``), aligned to the rows of X, or
            ``None`` when the trainer kept no OOF vector. Used by the
            Sanity Gate audit and by the common-row finalist ranking.
        y_pred_full (Target): The full-fit model's predictions on the same rows
            (``trainer.predict(X)``); used by circuit D (RMSE_full) and the
            report.
        rmse_full (float | None): ``RMSE_full = RMSE(y, y_pred_full)``;
            ``None`` if it cannot be computed.
        trainer (ModelTrainer | None): The finalist's ``ModelTrainer`` itself;
            passed to ``persist_artifact`` so the artifact can be saved WITHOUT
            retraining the winner.
        y_pred_oof_by_repeat (list[Array | Series] | None): The OOF
            vectors of the valid repeats of the multi-split validation,
            aligned to the rows of X and each one-dimensional (NaN marks an
            uncovered row); repeats invalidated by the scoring layer are
            excluded. ``None`` when the trainer keeps no usable per-repeat
            vectors or keeps no per-repeat metadata at all.
        has_valid_oof (bool): ``False`` when per-repeat metadata is present
            but every repeat was invalidated. Such a finalist has no valid
            ranking value and is rejected by the Sanity Gate instead of
            falling back to an invalidated representative vector.
        n_repeats (int): The total number of repeats recorded by the trainer
            (including invalidated ones); this is the value reported by the
            gate section for every candidate and for the section itself.
    """

    algo_name: str
    model: Predictor | None
    params: Params
    cv_score: float
    rmse_oof: float | None
    y_pred_oof: Target | None
    y_pred_full: Target
    rmse_full: float | None = None
    trainer: ModelTrainer | None = None
    rmse_oof_std: float | None = None
    y_pred_oof_by_repeat: list[Array | Series] | None = None
    has_valid_oof: bool = True
    n_repeats: int = 1


@dataclass(frozen=True)
class RobustWinnerResult:
    """Result of the robust winner selection.

    Attributes:
        winner_algo (str): The name of the winning algorithm.
        mode (SanityGateMode): The gate operation mode ('off'/'active').
            Select steps with ``strategy: sanity_gate`` run in ``active`` mode;
            ``off`` is the plain CV-leader ranking without audit.
        pool (list[str]): The finalists pool order (deterministic tie-break on
            equal RMSE_oof).
        audit (dict[str, SanityCheckResult]): The audit of each finalist
            (name → result). Filled when mode != 'off'.
        disqualified (dict[str, list[str]]): Disqualified finalists
            (name → reasons). In ``active`` mode the reasons are applied.
        fallback_used (bool): True when all candidates were rejected and the
            winner was chosen by the fallback criterion (the "least
            problematic" model).
        winner_rmse_oof (float | None): The winner's ``RMSE_oof``.
    """

    winner_algo: str
    mode: SanityGateMode
    pool: list[str]
    audit: dict[str, SanityCheckResult] = field(default_factory=dict)
    disqualified: dict[str, list[str]] = field(default_factory=dict)
    fallback_used: bool = False
    winner_rmse_oof: float | None = None


@dataclass(frozen=True)
class PreparedData:
    """Prepared data and resolved settings for the HPO phases.

    The single container that ``prepare_dataset`` creates exactly once and that
    ``execute_phases`` / ``persist_artifact`` consume. Guarantees that all
    pipeline stages use the same feature representation, metric, and validation
    strategy without duplicating computations.

    Attributes:
        X (pd.DataFrame): The feature matrix without the target column.
        y (pd.Series): The target vector.
        metric_user (str): The user-facing comparison metric name
            (``general.comparison_metric``).
        metric_sklearn (str): The metric name in sklearn semantics (e.g.
            ``neg_root_mean_squared_error``).
        resolved_validation (ValidationStrategy): The resolved validation
            strategy: 'auto' is already expanded into a concrete method
            ('k_fold'/'train_test_split'/'loo').
        resolved_n_folds (int): The number of folds (relevant for 'k_fold').
        resolved_test_size (float | int): The hold-out size — a fraction or an
            integer number of rows after 'auto' resolution.
        categorical_features (list[str]): The detected categorical columns.
        numerical_features (list[str]): The detected numerical columns.
        random_state (int | None): The engine seed from
            ``general.random_state``; ``None`` — a non-reproducible run.
        holdout_X (pd.DataFrame | None): The feature matrix of the reserved
            outer hold-out (``general.holdout_fraction``); ``None`` when the
            hold-out is not configured.
        holdout_y (pd.Series | None): The target vector of the reserved outer
            hold-out; ``None`` when the hold-out is not configured.
        holdout_fraction (float | None): The resolved
            ``general.holdout_fraction`` value (the fraction of rows reserved
            before HPO; ``'auto'`` already expanded); ``None`` when no
            hold-out is reserved.
        datetime_expansion (dict[str, list[str]]): The datetime expansion
            applied by the input-data diagnostics (``general.datetime_policy:
            'expand'``): source column → generated component columns. It is
            registered on the saved trainer so that the artifact can predict
            on the raw input schema.
    """

    X: DataFrame
    y: Series
    metric_user: str
    metric_sklearn: str
    resolved_validation: ValidationStrategy
    resolved_n_folds: int
    resolved_test_size: float | int
    categorical_features: list[str]
    numerical_features: list[str]
    random_state: int | None = None
    holdout_X: DataFrame | None = None
    holdout_y: Series | None = None
    holdout_fraction: float | None = None
    datetime_expansion: dict[str, list[str]] = field(default_factory=dict)


@dataclass(frozen=True)
class PhaseTiming:
    """Wall-clock timings of one pipeline phase.

    Collected by ``execute_phases`` around every phase (HPO or select) and
    consumed by the run-result assembly in ``component`` (the
    ``ExperimentResult`` of the instrumented run).

    Attributes:
        phase_name (str): The phase name (``HPOPhaseCfg.name``).
        action (str): The phase action ('all_algorithms', 'refine' or
            'select' — the string values of ``HPOPhaseAction``).
        started_at (datetime): The phase start (timezone-aware UTC).
        finished_at (datetime): The phase finish (timezone-aware UTC).
        duration_seconds (float): The wall-clock duration (monotonic clock,
            independent of the wall-clock stamps).
    """

    phase_name: str
    action: str
    started_at: dt.datetime
    finished_at: dt.datetime
    duration_seconds: float


@dataclass
class PhaseContext:
    """Explicit context shared between pipeline phases.

    Replaces the local ``phase_results`` variable: the context is created by
    ``execute_phases`` once and only ``component`` mutates it — the step
    functions return outcomes (``TargetDomainOutcome``, ``WorkerOutcome``,
    ``SelectOutcome``) that ``component`` applies. The
    select step output REPLACES the working set (subsequent ``refine`` /
    ``select`` steps operate on it).

    Attributes:
        working_set (dict[str, PhaseResult]): The working set
            "algorithm → PhaseResult". Rebuilt by each HPO phase and
            replaced by the output of each select step.
        disqualified_algorithms (dict[str, str]): Circuit breaker:
            "algorithm → reason". Populated by HPO failures and Sanity Gate
            select-step disqualifications — the sources are mixed deliberately;
            the detailed gate audit lives in ``sanity_gate_sections``.
        full_fit_trainers (dict[str, ModelTrainer]): The ``ModelTrainer``
            objects of the last ``sanity_gate`` select step, trained on 100%
            of the data.
            Cleared by each HPO phase (its params rebuild the working set)
            and rebuilt by each sanity-select (full-fit trainers are not
            reused).
        sanity_gate_sections (dict[str, JSONDict]): Report sections of
            the ``sanity_gate`` select steps (key — the phase name).
        winner_algo (str | None): The winner of the terminal select step
            (``output: winner``); ``None`` until it runs.
        pre_trained_trainer (ModelTrainer | None): The winner's trainer of
            the terminal ``sanity_gate`` select step, trained on 100% of the
            data (no retraining of the winner required); ``None`` otherwise.
        complexity_guard_records (list[JSONDict]): The accumulated
            "before → after" records of the adaptive complexity guard across
            all HPO phases (one per restricted parameter), for the report.
        oof_pool (list[np.ndarray]): The OOF prediction matrices of every
            algorithm in every HPO phase (``(n_trials × n_repeats, n_rows)``
            each) — all configurations the selection chose from; the BBC-CV
            input. Empty when OOF collection is off.
        phase_timings (list[PhaseTiming]): The wall-clock timings of the
            completed phases, in pipeline order — the input of the run-level
            phase timing section of ``ExperimentResult``.
        disqualification_phases (dict[str, str]): "algorithm → the phase
            name where it was disqualified by the circuit breaker" — the
            attribute point of the ``disqualified`` records in the
            ``ExperimentResult`` runs (one record per disqualification, not
            one per phase). The target-domain guard disqualifications are
            attributed to the first pipeline phase.
        leaderboard_snapshot (dict[str, PhaseResult]): The full leaderboard
            of the last HPO phase (every algorithm with a valid score),
            snapshotted before select steps narrow the working set — the
            source of the experimental top-K ensemble
            (``general.ensemble``): the terminal select keeps only the
            winner in the working set, so the ensemble ranks the snapshot
            instead.
    """

    working_set: dict[str, PhaseResult] = field(default_factory=dict)
    disqualified_algorithms: dict[str, str] = field(default_factory=dict)
    full_fit_trainers: dict[str, ModelTrainer] = field(default_factory=dict)
    sanity_gate_sections: dict[str, JSONDict] = field(default_factory=dict)
    winner_algo: str | None = None
    pre_trained_trainer: ModelTrainer | None = None
    complexity_guard_records: list[JSONDict] = field(default_factory=list)
    oof_pool: list[Array] = field(default_factory=list)
    phase_timings: list[PhaseTiming] = field(default_factory=list)
    disqualification_phases: dict[str, str] = field(default_factory=dict)
    leaderboard_snapshot: dict[str, PhaseResult] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TargetDomainOutcome:
    """The result of the target-domain guard (``_apply_target_domain_guard``).

    Attributes:
        algorithms (dict[str, AlgoCfg]): The algorithms with the clipped
            search spaces applied (unchanged configs are kept as is).
        disqualified (dict[str, str]): The algorithms disqualified up front:
            "algorithm → reason" (merged into the circuit breaker).
    """

    algorithms: dict[str, AlgoCfg] = field(compare=False)
    disqualified: dict[str, str]


@dataclass(frozen=True, slots=True)
class WorkerOutcome:
    """The HPO worker results of a phase, sorted by their effect.

    Built by ``_consume_worker_results``; ``component`` merges it into the
    phase results and the ``PhaseContext``.

    Attributes:
        results (dict[str, PhaseResult]): The successful results
            "algorithm → PhaseResult" (worker order).
        disqualified (dict[str, str]): The circuit breaker additions
            "algorithm → reason".
        oof_pool (list[np.ndarray]): The OOF prediction matrices of the
            successful results (the BBC-CV pool additions).
    """

    results: dict[str, PhaseResult] = field(compare=False)
    disqualified: dict[str, str]
    oof_pool: list[Array] = field(compare=False)


@dataclass(frozen=True, slots=True)
class SelectOutcome:
    """The new pipeline state after a select step (``select_step_outcome``).

    Every field is the complete new value of the ``PhaseContext`` field of
    the same name; ``component._apply_select_outcome`` assigns them.

    Attributes:
        working_set (dict[str, PhaseResult]): The step output.
        winner_algo (str | None): The winner of a terminal step.
        pre_trained_trainer (ModelTrainer | None): The winner's full-fit
            trainer.
        full_fit_trainers (dict[str, ModelTrainer]): The full-fit trainers
            kept for the output candidates.
        disqualified_algorithms (dict[str, str]): The circuit breaker after
            the step (gate disqualifications added, fallback candidates of
            this step removed).
        sanity_gate_section (JSONDict | None): The report section of a
            ``sanity_gate`` step (``None`` for ``cv_best``). The section
            carries the aggregated multi-split statistics (``n_repeats`` and
            the median diversity/unique ratios and generalization gap)
            together with the per-finalist audit.
    """

    working_set: dict[str, PhaseResult] = field(compare=False)
    winner_algo: str | None
    pre_trained_trainer: ModelTrainer | None = field(compare=False)
    full_fit_trainers: dict[str, ModelTrainer] = field(compare=False)
    disqualified_algorithms: dict[str, str]
    sanity_gate_section: JSONDict | None = field(compare=False)


@dataclass
class _HPOWorkerResult:
    """Result of a single HPO worker (serialized between processes).

    Attributes:
        name (str): The algorithm name.
        score (float | None): A valid "raw" score; ``None`` on failure.
        params (Params | None): The best parameters; ``None`` on
            failure.
        trials (list[FrozenTrial] | None): The phase's own Optuna trials;
            ``None`` on failure.
        disqualify_reason (str | None): Circuit breaker disqualification
            reason; ``None`` — the algorithm is not disqualified.
        history_error (str | None): A TPE history transfer error
            (``HPOHistoryError``) raised inside the worker. Carried as a
            string (not the exception object) so the result stays
            serializable in the "processes" mode; the consumer re-raises the
            error in the main process — fail fast even in the parallel mode,
            where ``run_parallel`` otherwise swallows worker exceptions.
        complexity_guard (list[JSONDict]): The adaptive complexity
            guard "before → after" records of the phase (serializable in the
            "processes" mode).
        n_trials_evaluated (int): The number of trials actually evaluated by
            the phase (own COMPLETED trials; transferred history never
            counts); 0 when the count is unknown.
        oof_predictions (np.ndarray | None): The OOF predictions of the
            phase's completed trials (``(n_trials × n_repeats, n_rows)``);
            ``None`` when OOF collection is off.
        trial_stats (TrialStats): The aggregated statistics of the phase's
            own trials (state counters and the phase duration); defaults
            are used when the worker failed before any trial ran.
    """

    name: str
    score: float | None = None
    params: Params | None = None
    trials: list[FrozenTrial] | None = None
    disqualify_reason: str | None = None
    history_error: str | None = None
    complexity_guard: list[JSONDict] = field(default_factory=list)
    n_trials_evaluated: int = 0
    oof_predictions: Array | None = None
    trial_stats: TrialStats = field(default_factory=TrialStats)


@dataclass
class _HpoPhaseSpec:
    """An immutable snapshot of the HPO phase parameters passed to the worker.

    Built in ``execute_phases`` once per phase and passed to
    ``_hpo_phase_worker`` as an explicit argument. This keeps the worker a
    module-level function (not a closure), which can be serialized in the
    "processes" mode: a closure inside ``execute_phases`` cannot be
    serialized. The feature matrix ``X`` is NOT part of the snapshot: in the
    "processes" mode it is transferred to the workers through ``run_parallel``
    shared memory / disk, so it is not pickled for every algorithm.

    Attributes:
        phase (HPOPhaseCfg): Configuration of the current phase.
        prev_results (dict[str, PhaseResult]): Snapshot of the previous phase
            results (for warm-start refine: params + TPE trials).
        y (pd.Series): The target vector.
        metric_sklearn (str): Metric name in sklearn semantics.
        custom_metrics (dict[str, CustomMetricSpec]): The
            ``general.custom_metrics`` declarations (registered by the worker
            before the metric is resolved).
        resolved_validation (ValidationStrategy): The resolved validation
            strategy.
        resolved_n_folds (int): Number of folds for 'k_fold'.
        resolved_test_size (float | int): Size of the hold-out part.
        n_repeats (int): Number of repeats of the multi-split (repeated)
            validation (``general.n_repeats``).
        split_aggregation (str): How the per-repeat trial scores are combined
            (``general.split_aggregation``: ``'median'`` or ``'mean'``).
        categorical_features (list[str]): Detected categorical columns.
        numerical_features (list[str]): Detected numeric columns.
        oversampling_enabled (bool): Whether oversampling is enabled.
        oversampling_multiplier (float): Sample increase coefficient.
        oversampling_algorithm (str): Oversampling algorithm name.
        oversampling_target_bins (int): Number of quantile bins for the
            regression oversampling strategy.
        oversampling_add_noise (bool): Whether to add Gaussian noise to the
            oversampled numeric features.
        oversampling_noise_level (float): Noise intensity relative to the
            column standard deviation.
        pruning_cfg (Params | None): Early stopping settings.
        encoding (str): Categorical encoding strategy.
        high_cardinality_threshold (int | None): High-cardinality threshold.
        high_cardinality_encoding (str | None): High-cardinality strategy.
        hashing_n_components (int): Number of hashing components.
        target_encoding_smoothing (float): Target encoding smoothing.
        target_encoding_fallback (float | None): Target encoding fallback.
        feature_selection_cfg (FeatureSelectionCfg | dict | None): Feature
            selection configuration.
        winsorizer_exclude (list[str]): The numerical columns excluded from
            winsorization in the HPO trials (the datetime-derived component
            columns of ``PreparedData.datetime_expansion``; empty — nothing
            is excluded).
        preprocessing_default (PreprocessingOverride | None): The run-level
            (``general.preprocessing``) preset override, merged with the
            per-algorithm block in the worker before the HPO request is
            built. ``None`` — no run-level default.
        random_state (int | None): The random seed of the data splits and the
            preprocessor — the ``general.random_state`` engine seed for every
            HPO phase (so folds stay comparable between phases and with the
            final ``ModelTrainer`` fit); ``None`` — the splits are not fixed
            (non-reproducible run).
        sampler_seed (int | None): The per-phase TPE sampler seed
            (``general.random_state + hpo_phase_ordinal`` — a different seed
            per HPO phase, so TPE random startup points do not repeat between
            phases); ``None`` — the sampler is not seeded.
        inf_policy (str): ``general.inf_policy`` for the HPO data
            validation.
        datetime_policy (str): ``general.datetime_policy`` for the HPO data
            validation.
        drop_id_like_columns (bool): ``general.drop_id_like_columns`` for the
            HPO data validation.
        target_transform (TargetTransform): ``general.target_transform`` —
            the transformation of the target ``y`` inside the ``model`` step
            of every trial pipeline (``TargetTransform.none`` — no
            transformation).
        target_transform_skew_threshold (float | None): The ``|skew(y)|``
            threshold of the fold-local ``auto`` resolution
            (``general.target_transform_skew_threshold``; ``None`` — the
            ``AutoTargetTransformer`` module default).
        collect_oof (bool): Whether the HPO run keeps the OOF predictions of
            every trial for the BBC-CV estimate.
    """

    phase: HPOPhaseCfg
    prev_results: dict[str, PhaseResult]
    y: Series
    metric_sklearn: str
    resolved_validation: ValidationStrategy
    resolved_n_folds: int
    resolved_test_size: float | int
    categorical_features: list[str]
    numerical_features: list[str]
    oversampling_enabled: bool
    oversampling_multiplier: float
    oversampling_algorithm: str
    oversampling_target_bins: int
    oversampling_add_noise: bool
    oversampling_noise_level: float
    pruning_cfg: Params | None
    encoding: str
    high_cardinality_threshold: int | None
    high_cardinality_encoding: str | None
    hashing_n_components: int
    target_encoding_smoothing: float
    target_encoding_fallback: float | None
    feature_selection_cfg: FeatureSelectionCfg | Params | None
    winsorizer_exclude: list[str] = field(default_factory=list)
    preprocessing_default: PreprocessingOverride | None = None
    complexity_guard_cfg: ComplexityGuardCfg | ComplexityGuardConfig | None = None
    user_hyperparameter_keys: list[str] | None = None
    random_state: int | None = None
    sampler_seed: int | None = None
    inf_policy: str = "as_missing"
    datetime_policy: str = "expand"
    drop_id_like_columns: bool = False
    target_transform: TargetTransform = TargetTransform.none
    target_transform_skew_threshold: float | None = None
    collect_oof: bool = False
    custom_metrics: dict[str, CustomMetricSpec] = field(default_factory=dict)
    n_repeats: int = 1
    split_aggregation: str = "median"
