"""Module managing the model training lifecycle (Training Engine).

Provides an automated pipeline from input data validation to saving the
final model: multi-phase hyperparameter search (HPO), dynamic algorithm
loading, and parallel computation.

The public training loop is decomposed into steps:

    - load_config: Load and validate the configuration and input data.
    - prepare_dataset: Prepare X/y, resolve validation strategy and column types.
    - execute_phases: Multi-phase hyperparameter search (HPO).
    - select_winner: Deterministically select the winning algorithm.
    - persist_artifact: Final training, model persistence, and report assembly.

Winner selection is performed by an explicit pipeline select step:
``sanity_gate`` (a finalists pool, a ModelSanityGate audit, ranking by
RMSE_oof) or ``cv_best`` (plain ranking by CV score). The steps live in
dedicated modules — state, data_prep, hpo_phases, finalists, select_steps,
artifact (import them from there). This module only orchestrates the steps
and is the only one that mutates the ``PhaseContext``: the steps are pure
functions that return outcomes, applied here.

Main components: ``train_best_model`` (public interface) and
``execute_phases`` (the phase loop).
"""

from __future__ import annotations

import datetime as dt
import logging
import math
import time
from collections.abc import Mapping
from pathlib import Path
from typing import cast

import pandas as pd
from optuna.trial import TrialState

from configurable_automl_engine.common.datetime_features import (
    datetime_expansion_columns,
)
from configurable_automl_engine.common.metrics import register_custom_metrics
from configurable_automl_engine.common.types import TrainResult
from configurable_automl_engine.experiment.result import ExperimentResult
from configurable_automl_engine.oversampling import experimental as _oversampling
from configurable_automl_engine.training_engine.config_parser import (
    AlgoCfg,
    Config,
    HPOPhaseCfg,
)

from .artifact import ArtifactLocation, persist_artifact
from .data_prep import load_config, prepare_dataset
from .ensemble_step import build_ensemble_from_context
from .finalists import is_valid_winner_score
from .hpo_phases import (
    _algorithms_as_dict,
    _apply_target_domain_guard,
    _bbc_enabled,
    _consume_worker_results,
    _hpo_phase_worker,
    _merge_complexity_guard_records,
)
from .run_result import (
    build_experiment_result,
    build_failed_experiment_result,
)
from .select_steps import select_step_outcome
from .state import (
    PhaseContext,
    PhaseResult,
    PhaseTiming,
    PreparedData,
    SelectOutcome,
    WorkerOutcome,
    _HpoPhaseSpec,
    _HPOWorkerResult,
)
from .thread_pool import ParallelTask, TaskOutcome, run_parallel_outcomes
from .training_run import TrainingRun

__all__ = ["execute_phases", "run_training", "train_best_model"]

_LOG = logging.getLogger(__name__)


def execute_phases(
    cfg: Config,
    prepared: PreparedData,
) -> PhaseContext:
    """Run all pipeline phases and return the final phase context.

    Pipeline step 3. Contains the phase loop, parallel HPO execution,
    select steps (their finalists are trained in parallel too), circuit
    breaker disqualification, and filtering
    of invalid results. The HPO worker ``_hpo_phase_worker`` and the helper
    ``_execute_hpo_phase`` are module-level functions: the phase data is
    passed through ``_HpoPhaseSpec`` so that the worker is serializable in
    the "processes" mode. The feature matrix ``X`` is passed as a separate
    argument and transferred via ``run_parallel`` shared memory / disk in
    that mode.

    Key semantics:

    * the working set is not accumulated — each HPO phase rebuilds it from
      scratch, so an algorithm that failed in the current phase is fully
      excluded; the select step output replaces the working set and the
      final winner is determined by the terminal select step;
    * ``action='refine'`` warm-starts HPO for every candidate of the incoming
      working set (``params`` become ``initial_params``, ``trials`` become
      ``previous_trials`` for the TPE history transfer); incoming scores are
      ignored; there is no narrowing in refine — narrowing is the job of
      explicit select steps. If refine wipes out the whole working set,
      ``RuntimeError`` is raised — a silent fallback to pre-refine parameters
      would hide the regression (deliberate design decision);
    * each HPO phase runs the TPE sampler with its own seed
      (``general.random_state + hpo_phase_ordinal``), while the data splits
      keep the SAME engine seed for every phase — scores stay comparable and
      the monotonicity of ``enqueue_trial`` holds. With
      ``general.random_state=None`` the run is non-reproducible (a WARNING is
      logged in ``prepare_dataset``).

    Args:
        cfg: The configuration object.
        prepared: The prepared data and resolved settings.

    Returns:
        PhaseContext: The final phase context. For a valid config the last
            phase is a terminal select (``output: winner``), so ``winner_algo``
            points to the winner and the working set holds a single record. The
            context is empty if no phases ran (``general.phases`` is empty) —
            the protection against an empty phase list stays in
            ``train_best_model``.

    Raises:
        RuntimeError: If an HPO phase produced no valid score, a select step
            received an empty working set, or no finalist was trained on the
            full dataset.
        HPOHistoryError: If the transferred TPE history of a refine phase is
            incompatible with the current search space (fail fast).
    """
    ctx = PhaseContext()

    # Initial candidate list (all enabled algorithms)
    all_algorithms = _algorithms_as_dict(cfg.algorithms)
    # Target-domain guard (before any trial): GLMs whose loss domain does not
    # fit y are disqualified up front, a partly invalid Tweedie power range
    # is clipped to its valid part. With a non-``none`` general.
    # target_transform the domain is checked against the TRANSFORMED target
    # (the HPO trials train on it).
    guard = _apply_target_domain_guard(
        all_algorithms,
        prepared.y,
        ctx.disqualified_algorithms,
        target_transform=cfg.general.target_transform,
    )
    all_algorithms = guard.algorithms
    ctx.disqualified_algorithms.update(guard.disqualified)
    # The attribute point of the guard disqualifications in the run-result
    # records: the first pipeline phase (the guard runs before any phase).
    for name in guard.disqualified:
        ctx.disqualification_phases.setdefault(
            name, cfg.general.phases[0].name if cfg.general.phases else ""
        )
    # Disqualified algorithms (circuit breaker): name -> reason; populated
    # by HPO failures and select steps. Disqualification does not abort the
    # run: the algorithm is excluded from candidates and results, the rest
    # continue training.
    # The engine seed from ``general.random_state``: drives the data splits /
    # preprocessor (passed to the HPO workers as ``random_state``) and the TPE
    # sampler base seed (``random_state + hpo_phase_ordinal``; with None the
    # sampler and the splits are non-deterministic). The default value of
    # ``general.random_state`` is 42 (the ``validation.RANDOM_STATE`` default).
    engine_random_state = cfg.general.random_state
    # BBC-CV: without an outer hold-out the OOF predictions of every trial
    # are kept, so persist_artifact can report the bias-corrected estimate.
    collect_oof = _bbc_enabled(cfg, prepared, all_algorithms)
    # HPO phase ordinal: incremented only for all_algorithms/refine phases
    # (select steps are not counted). The per-phase SAMPLER seed is derived
    # from the engine seed: the first HPO phase keeps the documented engine
    # seed (42 by default), every next HPO phase gets a different seed,
    # so TPE random startup points never repeat between phases. When the
    # engine seed is None the sampler is not seeded at all. The data
    # splits / preprocessor seed stays fixed for every phase (see the
    # _HpoPhaseSpec construction in _build_phase_spec).
    hpo_phase_ordinal = 0
    for phase in cfg.general.phases:
        # Wall-clock timings of the phase: collected for every pipeline
        # phase (HPO or select) and consumed by the run-result assembly
        # (the ExperimentResult phase timing records).
        phase_started_at = dt.datetime.now(dt.UTC)
        phase_started_monotonic = time.monotonic()
        if phase.action == "select":
            # The select step operates on already-finished HPO results and
            # runs between the HPO phases; a sanity_gate select trains its
            # finalists through its own run_parallel pool.
            outcome = select_step_outcome(phase, cfg, prepared, ctx)
            _apply_select_outcome(ctx, outcome, phase.name)
            _attribute_disqualifications(ctx, phase.name)
            ctx.phase_timings.append(
                _phase_timing(phase, phase_started_at, phase_started_monotonic)
            )
            continue

        phase_seed = (
            engine_random_state + hpo_phase_ordinal
            if engine_random_state is not None
            else None
        )
        hpo_phase_ordinal += 1
        _execute_hpo_step(
            phase,
            cfg=cfg,
            prepared=prepared,
            ctx=ctx,
            all_algorithms=all_algorithms,
            phase_seed=phase_seed,
            collect_oof=collect_oof,
        )
        _attribute_disqualifications(ctx, phase.name)
        ctx.phase_timings.append(
            _phase_timing(phase, phase_started_at, phase_started_monotonic)
        )
    return ctx


def _attribute_disqualifications(ctx: PhaseContext, phase_name: str) -> None:
    """Record the phase where each new circuit-breaker disqualification happened.

    The ``disqualified`` records of the run result (``ExperimentResult``)
    are attributed to the phase where the algorithm was disqualified — one
    record per disqualification, not one per phase.
    """
    for name in ctx.disqualified_algorithms:
        ctx.disqualification_phases.setdefault(name, phase_name)


def _phase_timing(
    phase: HPOPhaseCfg,
    started_at: dt.datetime,
    started_monotonic: float,
) -> PhaseTiming:
    """Build the timing record of a completed pipeline phase."""
    return PhaseTiming(
        phase_name=phase.name,
        action=phase.action,
        started_at=started_at,
        finished_at=dt.datetime.now(dt.UTC),
        duration_seconds=time.monotonic() - started_monotonic,
    )


def _execute_hpo_step(
    phase: HPOPhaseCfg,
    *,
    cfg: Config,
    prepared: PreparedData,
    ctx: PhaseContext,
    all_algorithms: dict[str, AlgoCfg],
    phase_seed: int | None,
    collect_oof: bool,
) -> None:
    """Run one HPO phase (``all_algorithms`` / ``refine``) of the pipeline.

    Args:
        phase: The HPO phase configuration.
        cfg: The configuration object.
        prepared: The prepared data and resolved settings.
        ctx: The pipeline phase context (mutated).
        all_algorithms: The configured algorithms (after
            the target-domain guard).
        phase_seed: The per-phase TPE sampler seed.
        collect_oof: Whether the OOF predictions are kept for BBC-CV.
    """
    _LOG.info(
        f"--- Starting Phase: {phase.name} ({phase.n_trials}"
        f" trials, action: {phase.action}, sampler_seed: {phase_seed}) ---"
    )

    # Snapshot of the incoming working set. Used ONLY to pass
    # initial_params to the worker of a refine phase. Records from
    # previous phases are NOT carried into the current one: the working
    # set is rebuilt from the current phase only, so an algorithm that
    # failed in it (returned None or an invalid score) does not keep a
    # stale record from a previous phase and does not compete with real
    # results. Consequence: the final winner is chosen by the terminal
    # select step.
    prev_results = ctx.working_set

    # The HPO phase rebuilds the working set from scratch, so the full-fit
    # trainers and the terminal select result of previous phases do not
    # match the working set parameters.
    ctx.full_fit_trainers.clear()
    ctx.winner_algo = None
    ctx.pre_trained_trainer = None

    current_candidates = _phase_candidates(phase, all_algorithms, prev_results, ctx)

    # Each phase starts with an empty working set: it is rebuilt from the
    # current phase only, so an algorithm that fails in this phase does not
    # keep a stale record from a previous phase.
    phase_results: dict[str, PhaseResult] = {}

    # Candidates participating in the current phase (needed for the
    # diagnostics in the "no valid results" message)
    phase_candidates = list(current_candidates.keys())

    spec = _build_phase_spec(
        phase,
        cfg=cfg,
        prepared=prepared,
        prev_results=prev_results,
        phase_seed=phase_seed,
        collect_oof=collect_oof,
    )
    _run_phase_workers(cfg, current_candidates, spec, prepared.X, phase_results, ctx)

    # Disqualified algorithms (circuit breaker) are removed from the results and
    # from the candidates of the following phases: they must not win and must
    # not waste compute again.
    # working_set.pop is a safety net for disqualification in the same
    # phase (a no-op for the already-rebuilt dict).
    for name in list(ctx.disqualified_algorithms):
        phase_results.pop(name, None)
        current_candidates.pop(name, None)

    valid_results = _valid_phase_results(phase_results)

    # Keep only the valid results of the current phase in the working set:
    # entries with an invalid score (HPO_WORST_SCORE etc.) are removed.
    # Since the phase results started empty, the working set is guaranteed
    # to contain only this phase's results.
    ctx.working_set = valid_results
    # The experimental top-K ensemble (general.ensemble) ranks the FULL
    # leaderboard of the run, not the narrowed terminal working set: the
    # snapshot is refreshed after every HPO phase (the working set is
    # rebuilt from scratch), so the snapshot always mirrors the last HPO
    # phase — the same records the leaderboard of the result is built from.
    ctx.leaderboard_snapshot = dict(valid_results)

    # Accumulate the adaptive complexity guard records of the phase into
    # the report section (one "before → after" record per restricted
    # parameter across all algorithms and phases: the A/B rules of the
    # same parameter are merged, and identical records of repeated
    # phases are not duplicated).
    for record in phase_results.values():
        ctx.complexity_guard_records.extend(record.complexity_guard)
    ctx.complexity_guard_records = _merge_complexity_guard_records(
        ctx.complexity_guard_records
    )

    if not valid_results:
        failed_algos = [n for n in phase_candidates if n not in valid_results]
        message = (
            f"No algorithms produced valid scores in phase '{phase.name}'. "
            f"Failed algorithms: {failed_algos}"
        )
        if ctx.disqualified_algorithms:
            message += f". Disqualified algorithms: {dict(ctx.disqualified_algorithms)}"
        raise RuntimeError(message)


def _phase_candidates(
    phase: HPOPhaseCfg,
    all_algorithms: dict[str, AlgoCfg],
    prev_results: dict[str, PhaseResult],
    ctx: PhaseContext,
) -> dict[str, AlgoCfg]:
    """Select the candidates of an HPO phase."""
    if phase.action == "refine":
        # Refine: warm-start HPO for the ENTIRE incoming working set. The
        # input is the last HPO phase results or the output of the previous
        # select step; params become initial_params for enqueue_trial (the
        # monotonicity anchor) and trials become previous_trials for
        # study.add_trials (the TPE history warm-start); incoming scores
        # are ignored. There is no narrowing: no winners, top-K, or
        # corridors — narrowing is done by explicit select steps. The
        # output replaces the working set: the same names with updated
        # records.
        if prev_results:
            return {
                n: all_algorithms[n]
                for n in prev_results
                if n in all_algorithms and n not in ctx.disqualified_algorithms
            }
        # refine as the first phase: the incoming working set is the
        # full set of enabled algorithms, no warm-start is passed
        # (there are no previous results).
        return {
            n: a
            for n, a in all_algorithms.items()
            if a.enable and n not in ctx.disqualified_algorithms
        }
    # all_algorithms phase: every enabled algorithm, results from
    # previous phases are not accumulated. Algorithms disqualified by
    # the circuit breaker do not return to the phase.
    return {
        n: a
        for n, a in all_algorithms.items()
        if a.enable and n not in ctx.disqualified_algorithms
    }


def _build_phase_spec(
    phase: HPOPhaseCfg,
    *,
    cfg: Config,
    prepared: PreparedData,
    prev_results: dict[str, PhaseResult],
    phase_seed: int | None,
    collect_oof: bool,
) -> _HpoPhaseSpec:
    """Build the immutable snapshot of the HPO phase parameters for the worker.

    The worker is a module-level function and all phase data is passed to it
    through ``spec`` explicitly so that the worker is serializable in the
    "processes" mode (a closure inside ``execute_phases`` cannot be
    serialized). The feature matrix ``X`` is NOT put into the spec: in the
    processes mode it is transferred to the workers through ``run_parallel``
    shared memory / disk, so it is not pickled for every algorithm. The
    target vector ``y`` (a single column) stays in the spec.

    Args:
        phase: The HPO phase configuration.
        cfg: The configuration object.
        prepared: The prepared data and resolved settings.
        prev_results: The incoming working set.
        phase_seed: The per-phase TPE sampler seed.
        collect_oof: Whether the OOF predictions are kept for BBC-CV.
    """
    ovr = cfg.oversampling
    pruning_cfg: dict[str, object] | None = None
    if cfg.general.pruning.enable:
        pruning_cfg = {
            "enable": cfg.general.pruning.enable,
            "strategy": cfg.general.pruning.strategy.value,
            "min_steps": cfg.general.pruning.min_steps,
            "n_startup_trials": cfg.general.pruning.n_startup_trials,
            "reduction_factor": cfg.general.pruning.reduction_factor,
        }
    return _HpoPhaseSpec(
        phase=phase,
        prev_results=prev_results,
        y=prepared.y,
        metric_sklearn=prepared.metric_sklearn,
        resolved_validation=prepared.resolved_validation,
        resolved_n_folds=prepared.resolved_n_folds,
        resolved_test_size=prepared.resolved_test_size,
        n_repeats=cfg.general.n_repeats,
        split_aggregation=cfg.general.split_aggregation,
        categorical_features=prepared.categorical_features,
        numerical_features=prepared.numerical_features,
        oversampling_enabled=ovr.enable,
        oversampling_multiplier=ovr.multiplier,
        oversampling_algorithm=ovr.algorithm.value,
        oversampling_target_bins=ovr.target_bins,
        oversampling_add_noise=ovr.add_noise,
        oversampling_noise_level=ovr.noise_level,
        pruning_cfg=pruning_cfg,
        encoding=cfg.general.categorical_encoding,
        high_cardinality_threshold=cfg.general.high_cardinality_threshold,
        high_cardinality_encoding=cfg.general.high_cardinality_encoding,
        hashing_n_components=cfg.general.hashing_n_components,
        target_encoding_smoothing=cfg.general.target_encoding_smoothing,
        target_encoding_fallback=cfg.general.target_encoding_fallback,
        feature_selection_cfg=cfg.general.feature_selection,
        winsorizer_exclude=datetime_expansion_columns(prepared.datetime_expansion),
        preprocessing_default=cfg.general.preprocessing,
        complexity_guard_cfg=cfg.general.complexity_guard,
        # Data splits and preprocessor: the engine seed (general.
        # random_state), so every phase (and the final ModelTrainer fit)
        # uses the same folds; None — non-reproducible splits.
        random_state=cfg.general.random_state,
        # TPE sampler: a per-phase seed derived from the engine seed, so
        # startup points do not repeat between phases; None — unseeded.
        sampler_seed=phase_seed,
        inf_policy=cfg.general.inf_policy,
        datetime_policy=cfg.general.datetime_policy,
        drop_id_like_columns=cfg.general.drop_id_like_columns,
        target_transform=cfg.general.target_transform,
        target_transform_skew_threshold=(cfg.general.target_transform_skew_threshold),
        collect_oof=collect_oof,
        custom_metrics=dict(cfg.general.custom_metrics),
    )


def _run_phase_workers(
    cfg: Config,
    current_candidates: dict[str, AlgoCfg],
    spec: _HpoPhaseSpec,
    X: pd.DataFrame,
    phase_results: dict[str, PhaseResult],
    ctx: PhaseContext,
) -> None:
    """Run the HPO workers of a phase (parallel or sequential)."""
    # Execution (parallel or sequential)
    if cfg.general.parallel_strategy == "algorithms" and len(current_candidates) > 1:
        outcomes = run_parallel_outcomes(
            ParallelTask(
                _hpo_phase_worker,
                args_seq=[(n, a, spec, X) for n, a in current_candidates.items()],
            ),
            max_workers=cfg.general.max_workers,
            mode=cfg.general.parallel_mode,
            # X is transferred through shared memory (or the disk cache)
            # instead of being pickled inside the spec for every algorithm.
            shared_args_indices=(
                [3] if cfg.general.parallel_mode == "processes" else None
            ),
            # Timeouts are supported only in processes mode.
            # In threads mode config validation forbids them, and
            # run_parallel ignores them with a warning on direct calls.
            # Here the threads path does not pass the fallback `or 3600`:
            # otherwise, on a default threads config
            # (phase_timeout=None -> 3600) the ignore-warning would fire
            # on every phase.
            timeout=(
                None
                if cfg.general.parallel_mode == "threads"
                else (cfg.general.phase_timeout or 3600)
            ),
            task_timeout=(
                None
                if cfg.general.parallel_mode == "threads"
                else cfg.general.task_timeout
            ),
            # None — the run_parallel default (forkserver, else spawn).
            mp_context=cfg.general.start_method,
        )
        ctx.disqualified_algorithms.update(
            _lost_worker_reasons(list(current_candidates), outcomes)
        )
        results: list[_HPOWorkerResult | None] = [
            cast(_HPOWorkerResult, o.value) if o.ok else None for o in outcomes
        ]
        _apply_worker_outcome(ctx, phase_results, _consume_worker_results(results))
    else:
        for n, a in current_candidates.items():
            res = _hpo_phase_worker(n, a, spec, X)
            _apply_worker_outcome(ctx, phase_results, _consume_worker_results([res]))


def _lost_worker_reasons(
    names: list[str], outcomes: list[TaskOutcome]
) -> dict[str, str]:
    """The algorithms whose HPO worker returned nothing, with the reason.

    A worker that timed out, crashed or failed in the pool leaves no result,
    so the algorithm would silently disappear from the phase; it is recorded
    in the circuit breaker instead, so the result and the log say why."""
    lost = {n: o.reason() for n, o in zip(names, outcomes, strict=True) if not o.ok}
    for name, reason in lost.items():
        _LOG.warning("Algorithm %s lost in the HPO phase: %s", name, reason)
    return lost


def _apply_worker_outcome(
    ctx: PhaseContext,
    phase_results: dict[str, PhaseResult],
    outcome: WorkerOutcome,
) -> None:
    """Merge the HPO worker outcome into the phase results and the context."""
    ctx.disqualified_algorithms.update(outcome.disqualified)
    ctx.oof_pool.extend(outcome.oof_pool)
    phase_results.update(outcome.results)


def _apply_select_outcome(
    ctx: PhaseContext, outcome: SelectOutcome, phase_name: str
) -> None:
    """Replace the pipeline state with the outcome of a select step."""
    ctx.working_set = outcome.working_set
    ctx.winner_algo = outcome.winner_algo
    ctx.pre_trained_trainer = outcome.pre_trained_trainer
    ctx.full_fit_trainers = outcome.full_fit_trainers
    ctx.disqualified_algorithms = outcome.disqualified_algorithms
    if outcome.sanity_gate_section is not None:
        ctx.sanity_gate_sections[phase_name] = outcome.sanity_gate_section


def _valid_phase_results(
    phase_results: dict[str, PhaseResult],
) -> dict[str, PhaseResult]:
    """Filter out invalid phase results.

    None/NaN/±inf and the worst-score sentinel class are excluded. The
    sentinel class is defined as any score at or below the exact float32
    minimum (WORST_SCORE_THRESHOLD): it covers both the HPO_WORST_SCORE
    constant (returned by the tuner when a trial metric is non-finite) and
    the raw float(np.finfo(np.float32).min) value (possible from numpy-cast
    metrics), which the coarser math.isclose(rel_tol=1e-9)
    check misses (relative difference ≈ 9.88e-9). Real metrics of such
    magnitude are practically impossible, so the threshold cannot drop a
    legitimate winner. params must be a dict (the tuner failure signal is
    params=None); garbage score types (None, strings, etc.) are rejected
    by is_valid_winner_score."""
    valid_results: dict[str, PhaseResult] = {}
    for name, record in phase_results.items():
        params = record.params
        score = record.score
        if not isinstance(params, dict):
            _LOG.warning(
                "Algorithm %s produced invalid params %r (expected dict); "
                "excluding from phase candidates",
                name,
                params,
            )
            continue
        if not is_valid_winner_score(score):
            _LOG.warning(
                "Algorithm %s produced invalid score %r (non-finite or "
                "worst-score sentinel); excluding from phase candidates",
                name,
                score,
            )
            continue
        valid_results[name] = record
    return valid_results


# --------------------------------------------------------------------------- #
#  Public API                                                                 #
# --------------------------------------------------------------------------- #


def train_best_model(
    config: str | Path | Config | Mapping[str, object],
    df: pd.DataFrame,
    target: str | None = None,
    model_path_override: str | Path | None = None,
) -> TrainResult:
    """Main interface for training the best model.

    A thin wrapper over :func:`run_training`: it returns the ``TrainResult``
    summary of a completed run and re-raises the original orchestration
    exception of a failed one (the traceback is preserved).

    Winner selection is performed by an explicit pipeline select step with
    ``strategy: sanity_gate`` (a finalists pool, a one-time training of the
    finalists on 100% of the data, a ``ModelSanityGate`` audit, ranking by
    ``RMSE_oof``). The terminal select (``output: winner``) hands the
    winner's already-trained trainer to ``persist_artifact`` via
    ``pre_trained_trainer`` — no retraining of the winner is required.
    Exception: when ``general.holdout_fraction`` is set, the saved artifact
    is refit on ALL data (train + hold-out rows are concatenated back),
    because the sanity-gate finalists were trained on the train part of the
    outer split only. There is no global ``general.sanity_gate.mode``
    switch: selection is performed ONLY by an explicit select step, and the
    ``general.sanity_gate`` section is the source of thresholds.

    Multi-phase semantics: the working set is not accumulated — each HPO
    phase rebuilds it from scratch, and the select step output replaces it.
    The last phase of a valid config is a terminal select
    (``output: winner``), whose result determines the artifact.

    The run is instrumented: alongside the dict result the full run history
    (per-algorithm / per-phase records, trial statistics, phase and run
    timings, the resolved validation settings) is assembled into the
    ``ExperimentResult`` model (``training_engine.run_result``). The model is
    built from the same sources as the dict, so the dict contract is
    unchanged. A caller that needs the full result uses :func:`run_training`
    and reads it from the returned ``TrainingRun.experiment``.

    Args:
        config: The training
            configuration. Can be a file path, a dict, or a Config object.
        df: The input data.
        target: The target column name. Defaults to 'target'.
        model_path_override: An alternative model save path.

    Returns:
        TrainResult: A dict with the results: the algorithm name, ``score``
            — the metric value in user semantics (positive RMSE/MAE, plain R²;
            for neg_-scorers the value is inverted back), ``metric`` — the
            user-facing comparison metric name, the parameters, and the file
            path. If any algorithms were disqualified during the run by the
            circuit breaker (consecutive fatal HPO errors or a Sanity Gate
            select-step audit), the ``disqualified_algorithms`` key is added —
            a dict {algorithm name: disqualification reason}. Each select step
            with ``strategy: sanity_gate`` adds its section to
            ``result["sanity_gate"]`` (key — the phase name).

    Raises:
        TypeError: If a config of an unsupported type is passed.
        RuntimeError: If no algorithm completed an HPO phase successfully, a
            select step received an empty working set, or no finalist was
            trained on the full dataset. The disqualification of a single
            algorithm (``InvalidAlgorithmError``) does NOT abort the run: the
            algorithm is excluded from the candidates and the rest continue
            training.
    """
    run = run_training(
        config,
        df,
        target=target,
        model_path_override=model_path_override,
    )
    if run.error is not None:
        raise run.error
    summary = run.summary
    if summary is None:  # pragma: no cover - a successful run always has a summary
        raise RuntimeError("The training run produced no summary result.")
    return summary


def run_training(
    config: str | Path | Config | Mapping[str, object],
    df: pd.DataFrame,
    target: str | None = None,
    model_path_override: str | Path | None = None,
) -> TrainingRun:
    """Run the full training pipeline and return the caller-owned outcome.

    Orchestrates the decomposed pipeline (``load_config → prepare_dataset →
    execute_phases → persist_artifact``). The logic of each step is extracted
    into separate module functions; here only the winner-score invariant and
    the hand-off of the winner/trainer from the terminal select step context
    to ``persist_artifact`` remain.

    The result of the run belongs to this call: the assembled
    ``ExperimentResult`` is returned in ``TrainingRun.experiment`` (a
    concurrent or sequential run of another experiment never affects it),
    the dict summary in ``TrainingRun.summary``. An orchestration failure
    (``RuntimeError``) does not propagate from here: the failed
    ``ExperimentResult`` (``status: "failed"`` with the error message and
    the records of the completed phases) is returned in
    ``TrainingRun.experiment`` and the error in ``TrainingRun.error``.

    Args:
        config: The training
            configuration. Can be a file path, a dict, or a Config object.
        df: The input data.
        target: The target column name. Defaults to 'target'.
        model_path_override: An alternative model save path.

    Returns:
        TrainingRun: The summary, the assembled ``ExperimentResult`` and the
            orchestration error (``None`` on success).

    Raises:
        TypeError: If a config of an unsupported type is passed (before the
            pipeline starts; nothing is returned).
        ValueError: If the input data is unusable (before the pipeline
            starts; nothing is returned).
    """
    cfg, target_col = load_config(config, df, target)
    # The orchestrator resolves the comparison metric (finalists, report)
    # in this process; the workers register the same declarations themselves.
    register_custom_metrics(cfg.general.custom_metrics)
    # Evidence gate: surface the experimental status once per run at
    # config validation time; the sampler itself warns once per process per
    # (algorithm, multiplier) instead of once per fold per trial.
    if cfg.oversampling.enable and _oversampling.OVERSAMPLING_EXPERIMENTAL:
        _LOG.warning(_oversampling.EXPERIMENTAL_WARNING_MESSAGE)
    prepared = prepare_dataset(cfg, df, target_col)
    # Run-level timing: the timestamps and the monotonic duration of the
    # whole run — the input of the ExperimentResult timing fields.
    run_started_at = dt.datetime.now(dt.UTC)
    run_started_monotonic = time.monotonic()
    run_finished = _RunFinish(run_started_at, run_started_monotonic)
    ctx: PhaseContext | None = None
    try:
        ctx = execute_phases(cfg, prepared)
        result, experiment_result = _run_after_phases(
            cfg=cfg,
            prepared=prepared,
            ctx=ctx,
            model_path_override=model_path_override,
            run_finished=run_finished,
        )
    except RuntimeError as err:
        # Orchestration failure (a phase produced no valid scores, a select
        # received an empty working set, an invalid winner score): the error
        # is returned to the caller, and a failed ExperimentResult is
        # assembled — the partial evidence of the completed phases is
        # preserved.
        _LOG.error("Run failed: %s", err)
        failed_result = _build_failed_run(
            cfg=cfg,
            prepared=prepared,
            ctx=ctx,
            error_message=str(err),
            run_finished=run_finished,
        )
        if failed_result is None:
            # The failed-result assembly itself failed (a programming error):
            # the original orchestration error is the one to surface.
            raise
        return TrainingRun(summary=None, experiment=failed_result, error=err)
    return TrainingRun(summary=result, experiment=experiment_result, error=None)


def _winner_repeat_scores(record: PhaseResult) -> tuple[float, ...] | None:
    """Per-repeat scores of the HPO trial that produced ``record.score``.

    ``result["score"]`` is the winner's HPO score. The final artifact trainer
    can be refit on a different row set (when an outer hold-out is reserved),
    so its repeat scores cannot be paired with that score. The best trial
    keeps the per-repeat values as Optuna user attributes; they are the
    source of ``score_std``. ``None`` for a single split or a serialized or
    mocked record without the attribute.
    """
    best_value = float("-inf")
    best_scores: tuple[float, ...] | None = None
    for trial in record.trials:
        # A pruned trial keeps its last intermediate value in ``value``; it
        # must never outrank the best completed trial or become the source of
        # the reported repeat statistics.
        if trial.state != TrialState.COMPLETE:
            continue
        value = trial.value
        if value is None or not math.isfinite(float(value)):
            continue
        if float(value) <= best_value:
            continue
        best_value = float(value)
        raw_scores = trial.user_attrs.get("repeat_scores")
        if isinstance(raw_scores, (list, tuple)) and raw_scores:
            try:
                best_scores = tuple(float(score) for score in raw_scores)
            except (TypeError, ValueError):
                best_scores = None
        else:
            best_scores = None
    return best_scores


def _run_after_phases(
    *,
    cfg: Config,
    prepared: PreparedData,
    ctx: PhaseContext,
    model_path_override: str | Path | None,
    run_finished: _RunFinish,
) -> tuple[TrainResult, ExperimentResult]:
    """Finish the run after ``execute_phases``: winner checks, the final
    artifact, and the ``ExperimentResult`` assembly.

    The winner is taken from the terminal select step context: the last phase
    of a valid config must be a select with output: winner (cross-validated
    by the schema), so ctx.winner_algo is already set. Returns the dict result
    and the assembled ``ExperimentResult`` of the run.
    """
    if ctx.winner_algo is None or not ctx.working_set:
        # Protection against an empty phase list (the config allows phases: []):
        # the loop in execute_phases did not run — raise a clear RuntimeError.
        raise RuntimeError("No valid results after HPO phases; cannot select a winner.")

    winner_algo = ctx.winner_algo
    winner_record = ctx.working_set[winner_algo]
    final_score = winner_record.score
    final_params = winner_record.params
    # The honest evaluation count of the winner's HPO phase: the number of
    # trials actually evaluated (own COMPLETED trials; transferred history
    # never counts). 0 means "unknown" — persist_artifact then omits the
    # key.
    n_trials_evaluated = int(winner_record.n_trials_evaluated or 0)
    # Final invariant: the winner's score must be finite and strictly above the
    # worst-score sentinel class before entering result["score"]. Otherwise the
    # sentinel could leak into the report — for neg_-metrics to_user_value
    # would invert it into the absurd +3.4e38.
    if not is_valid_winner_score(final_score):
        raise RuntimeError(
            f"Winner '{winner_algo}' produced an invalid final score "
            f"{final_score!r} (non-finite or worst-score sentinel); "
            f"refusing to report it."
        )
    result = persist_artifact(
        ArtifactLocation(
            cfg=cfg,
            prepared=prepared,
            winner_algo=winner_algo,
            final_score=final_score,
            final_params=final_params,
            model_path_override=model_path_override,
        ),
        disqualified_algorithms=ctx.disqualified_algorithms,
        pre_trained_trainer=ctx.pre_trained_trainer,
        sanity_gate_sections=ctx.sanity_gate_sections or None,
        complexity_guard_sections=(
            {"parameters": ctx.complexity_guard_records}
            if ctx.complexity_guard_records
            else None
        ),
        n_trials_evaluated=n_trials_evaluated,
        oof_pool=ctx.oof_pool,
        winner_repeat_scores=_winner_repeat_scores(winner_record),
    )
    # Experimental top-K ensemble (general.ensemble.enable): an additional
    # output NEXT TO the winner — the winner, the winner artifact and the
    # terminal selection are not affected. The ensemble model is saved next
    # to the winner artifact, and the report section (members, scores,
    # weights, artifact path) is added to the result dict; a failure of the
    # ensemble step never aborts the run (logged, no section).
    if cfg.general.ensemble.enable:
        _build_and_attach_ensemble(cfg=cfg, prepared=prepared, ctx=ctx, result=result)
    # The instrumented run result: assembled from the same sources as
    # the dict (not from the dict itself), so the optional dict keys stay
    # untouched. The model is returned to the caller (the dict contract is
    # unchanged); ``run_training`` hands it back in ``TrainingRun.experiment``.
    experiment_result = build_experiment_result(
        cfg=cfg,
        prepared=prepared,
        ctx=ctx,
        result=result,
        run_started_at=run_finished.started_at,
        run_finished_at=run_finished.finished_at(),
        run_duration_seconds=run_finished.duration_seconds(),
    )
    return result, experiment_result


class _RunFinish:
    """The run-level timing captured at start and read at finish."""

    def __init__(self, started_at: dt.datetime, started_monotonic: float) -> None:
        self.started_at = started_at
        self._started_monotonic = started_monotonic

    def finished_at(self) -> dt.datetime:
        """The run finish time (UTC)."""
        return dt.datetime.now(dt.UTC)

    def duration_seconds(self) -> float:
        """The total wall-clock duration (monotonic clock)."""
        return time.monotonic() - self._started_monotonic


def _build_and_attach_ensemble(
    *,
    cfg: Config,
    prepared: PreparedData,
    ctx: PhaseContext,
    result: TrainResult,
) -> None:
    """Build the experimental ensemble and attach its report to the result.

    Best-effort by contract: every failure is logged and the result simply
    carries no ``ensemble`` key. The ensemble model is saved next to the
    winner artifact (``<model stem>_ensemble.<ext>``) so the facade and the
    consumers can reload it; the artifact path is recorded in the section.
    """
    built = build_ensemble_from_context(cfg=cfg, prepared=prepared, ctx=ctx)
    if built is None:
        return
    ensemble, section = built
    # Save next to the winner artifact (the ensemble is an additional
    # output: the winner artifact path is never touched). ``model_path``
    # is always present in the result (persist_artifact records it) — a
    # missing key means an unexpected engine/result divergence, and an
    # ensemble placed next to a wrong path would be worse than no
    # ensemble: the step degrades to "no section" with an explicit
    # warning naming the consequence for the facade. The result model
    # additionally rejects an ensemble section without a winner
    # artifact path (``ExperimentResult`` consistency), so a section
    # can never reach the consumers without its artifact path.
    model_path = result.get("model_path")
    if not model_path:
        _LOG.warning(
            "The ensemble could not be attached: the result carries no "
            "'model_path' (unexpected result-assembly divergence); the "
            "result carries no ensemble section and ensemble_model() "
            "will raise."
        )
        return
    ensemble_path = Path(str(model_path)).with_name(
        f"{Path(str(model_path)).stem}_ensemble{Path(str(model_path)).suffix}"
    )
    try:
        ensemble.save(ensemble_path, cfg.general.serialization_format)
    except Exception as err:  # noqa: BLE001 — the ensemble step is best-effort
        _LOG.warning(
            "The ensemble artifact could not be saved: %s; the result "
            "carries no ensemble section and ensemble_model() will raise.",
            err,
        )
        return
    section["artifact_path"] = str(ensemble_path)
    result["ensemble"] = section


def _build_failed_run(
    *,
    cfg: Config,
    prepared: PreparedData | None,
    ctx: PhaseContext | None,
    error_message: str,
    run_finished: _RunFinish,
) -> ExperimentResult | None:
    """Assemble the failed ``ExperimentResult`` of a failed run.

    Returns ``None`` when the assembly itself fails; the caller then
    surfaces the original orchestration error instead of masking it with
    an assembly error.
    """
    try:
        return build_failed_experiment_result(
            cfg=cfg,
            prepared=prepared,
            ctx=ctx,
            error_message=error_message,
            run_started_at=run_finished.started_at,
            run_finished_at=run_finished.finished_at(),
            run_duration_seconds=run_finished.duration_seconds(),
        )
    except Exception:  # noqa: BLE001 — a failed-result assembly error must not shadow the run error
        _LOG.exception("Failed to assemble the failed-run ExperimentResult")
        return None
