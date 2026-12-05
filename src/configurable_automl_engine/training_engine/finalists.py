"""Finalists pool and the training of the finalists (Training Engine).

Selects the winner by the raw CV score (``select_winner``), builds the
corridor-based finalists pool (``select_finalists``) and trains every finalist
on 100% of the data exactly once (``_train_finalists``) — in parallel when
``general.parallel_strategy`` is enabled; the Sanity Gate audit with the
fallback ranking is in :mod:`.robust_winner`. It may import ``state``,
``hpo_phases``, ``artifact`` (the shared trainer assembly) and
``thread_pool`` (the same execution layer as the HPO phases) and must not
import ``select_steps`` or ``component``.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd

from configurable_automl_engine.common.definitions import TargetTransform
from configurable_automl_engine.common.metrics import (
    is_error_metric,
    oof_rmse,
    to_user_value,
    user_direction,
)
from configurable_automl_engine.common.types import Array, BoolArray, Params, Series
from configurable_automl_engine.training_engine.config_parser import (
    AlgoCfg,
    Config,
    CorridorMode,
    ValidationStrategy,
)

if TYPE_CHECKING:
    from configurable_automl_engine.trainer import ModelTrainer

from ..tuner import WORST_SCORE_THRESHOLD
from .artifact import FittedModelSpec, _build_trainer
from .hpo_phases import _algorithms_as_dict
from .state import FinalistCandidate, PhaseResult, PreparedData
from .thread_pool import ParallelTask, run_parallel_outcomes

_LOG = logging.getLogger(__name__)


def is_valid_winner_score(score: object) -> bool:
    """Check that a "raw" score value can qualify as a winning score.

    A valid winner score must be:
    - numeric (int/float/np.floating): None, strings (including numeric ones
      such as ``"0.5"``) and other "garbage" types are rejected;
    - finite (NaN and ±inf signal the absence of a valid metric);
    - strictly above the worst-score sentinel class: any score at or below the
      exact float32 minimum (``WORST_SCORE_THRESHOLD``) is treated as a
      sentinel. The threshold covers both the ``HPO_WORST_SCORE`` constant
      (returned by the tuner for non-finite metrics) and the raw
      ``float(np.finfo(np.float32).min)`` value (possible from numpy-cast
      metrics), which the coarser ``math.isclose(rel_tol=1e-9)``
      filter let through (relative difference ≈ 9.88e-9 > 1e-9). Real metrics
      of such magnitude are practically impossible, so false exclusion is
      ruled out.

    Args:
        score: The raw score value from the HPO phase.

    Returns:
        bool: True if the score may end up in ``result["score"]``.
    """
    if not isinstance(score, (int, float, np.floating)):
        return False
    try:
        value = float(score)
    except (TypeError, ValueError):
        return False
    return math.isfinite(value) and value > WORST_SCORE_THRESHOLD


def select_winner(results: dict[str, PhaseResult]) -> str:
    """Deterministically select the winning algorithm by its "raw" score.

    The algorithm with the maximum score wins (optimizer semantics — "higher
    is better"). Ties are resolved by iteration order over ``results``: ``max``
    is stable, and the dict preserves insertion order — for the sequential path
    this is the configuration order, so on equal scores the first configured
    algorithm wins (documented tie-break).

    Args:
        results: The "algorithm → PhaseResult" map of
            the current phase. Must not be empty.

    Returns:
        str: The name of the winning algorithm.

    Raises:
        ValueError: If ``results`` is empty — no winner exists.
    """
    if not results:
        raise ValueError("Cannot select a winner from empty results")
    return max(results.items(), key=lambda kv: kv[1].score)[0]


# --------------------------------------------------------------------------- #
#  Finalists pool Top-K                                                        #
#  Builds the finalists pool: a δ corridor from the leader in user semantics  #
#  plus a hard cap of top_k_candidates. The ``CorridorMode`` type is defined  #
#  in ``config_parser`` (also used by the ``SanityGateCfg`` config).          #
# --------------------------------------------------------------------------- #
FAMILY_DIVERSITY_MULTIPLIER_DEFAULT = 1.5


# Small relative tolerance for comparisons at the corridor boundary: floating
# point artifacts (e.g. 0.55 - 0.5 = 0.050000000000000044) must not exclude a
# candidate that is mathematically exactly at the boundary (the "boundary
# counts as included" rule, a documented tie-break). The tolerance scales with
# the operand magnitude (float64 relative precision), so for scores on the
# order of 1e-300 it does not "widen" the corridor to 1e-12.
_CORRIDOR_EPS = 1e-12


def _tol_scale(value: float, limit: float) -> float:
    """Tolerance scale: the maximum operand magnitude (0 when both are zero)."""
    scale = max(abs(value), abs(limit))
    return _CORRIDOR_EPS * scale if scale > 0.0 else 0.0


def _le_tol(value: float, limit: float) -> bool:
    """``value <= limit`` with a small relative tolerance (boundary included)."""
    return value <= limit + _tol_scale(value, limit)


def _ge_tol(value: float, limit: float) -> bool:
    """``value >= limit`` with a small relative tolerance (boundary included)."""
    return value >= limit - _tol_scale(value, limit)


def _family_of(algo_name: str, algorithm_families: Mapping[str, str] | None) -> str:
    """Resolve the algorithm family (unmapped algorithms are their own family)."""
    if algorithm_families is None:
        return algo_name
    return algorithm_families.get(algo_name, algo_name)


@dataclass(frozen=True)
class _PoolInputs:
    """The resolved inputs of the finalists pool construction."""

    candidates: dict[str, PhaseResult]
    user_scores: dict[str, float]
    direction: str
    best_name: str
    best_score: float
    score_spread: float
    effective_mode: CorridorMode


def _in_corridor(
    score: float,
    *,
    direction: str,
    mode: CorridorMode,
    best_score: float,
    score_spread: float,
    delta: float,
) -> bool:
    """Check whether a candidate falls inside the corridor of the given form."""
    if mode == "additive":
        limit = delta * score_spread
        return _le_tol(score, best_score + limit) and _ge_tol(score, best_score - limit)
    if direction == "minimize":
        return _le_tol(score, best_score * (1.0 + delta))
    return _ge_tol(score, best_score * (1.0 - delta))


def select_finalists(
    results: dict[str, PhaseResult],
    *,
    metric_user: str,
    top_k_candidates: int = 3,
    corridor_delta: float = 0.15,
    corridor_mode: CorridorMode = "auto",
    enforce_family_diversity: bool = False,
    algorithm_families: Mapping[str, str] | None = None,
    allowed_families: set[str] | None = None,
    family_diversity_multiplier: float = FAMILY_DIVERSITY_MULTIPLIER_DEFAULT,
    disqualified: Iterable[str] = (),
) -> list[str]:
    """Build the deterministic finalists pool.

    Candidates whose CV score falls inside the δ corridor from the leader,
    intersected with the hard ``top_k_candidates`` cap; the corridor is
    expressed in **user** metric semantics (``metrics.user_direction`` /
    ``metrics.to_user_value``). The corridor forms and the ``auto`` selection
    (error → multiplicative, signed score or near-zero best error → additive;
    the additive form also replaces a multiplicative corridor that would
    exclude the leader itself) are documented in API_REFERENCE.md
    ("How the Sanity Gate works").

    Pool = (candidates inside the corridor) ∩ (first ``top_k_candidates`` by
    CV score). The corridor is the main filter; if it yields fewer candidates
    than ``top_k_candidates`` the pool contains exactly those — no topping up
    beyond the corridor, except the optional family-diversity rule: when the
    pool is a single algorithm family permitted by ``allowed_families``, the
    best representative of each missing permitted family is added from the
    extended corridor (``family_diversity_multiplier * δ``), never exceeding
    ``top_k_candidates``.

    Determinism: the pool is ordered by the raw score descending (optimizer
    semantics); ties keep the insertion order of ``results`` (the
    configuration order).

    Args:
        results: HPO phase results "algorithm →
            PhaseResult". Must not be empty after removing the disqualified
            algorithms.
        metric_user: User-facing metric name (``general.comparison_metric``);
            used to convert raw scores to user semantics and to pick the
            corridor direction/form.
        top_k_candidates: Hard cap on the pool size (>= 1, default 3).
        corridor_delta: Relative corridor width δ (>= 0, default 0.15).
        corridor_mode: 'multiplicative' | 'additive' | 'auto'
            (default 'auto').
        enforce_family_diversity: Enable the optional soft family
            top-up (default False).
        algorithm_families: Algorithm → family map
            (e.g. 'linear', 'ensemble', 'kernel'). Algorithms absent from the
            map are treated as their own family.
        allowed_families: Families participating in the
            top-up rule: the pool's single family must be permitted AND only
            these families may be added; None — all families are permitted.
        family_diversity_multiplier: Width multiplier of the extended
            corridor for the top-up (default 1.5, must be > 0).
        disqualified: Algorithms disqualified by the circuit
            breaker; they are excluded from the pool.

    Returns:
        list[str]: Ordered finalist names (best first), length in
            [1, top_k_candidates].

    Raises:
        RuntimeError: If ``results`` is empty (after removing disqualified
            algorithms) — no finalists exist.
        ValueError: If parameters are out of bounds (``top_k_candidates`` < 1,
            ``corridor_delta`` < 0, ``family_diversity_multiplier`` <= 0,
            unknown ``corridor_mode``) or the metric name cannot be resolved.
    """
    _validate_finalists_args(
        results,
        top_k_candidates=top_k_candidates,
        corridor_delta=corridor_delta,
        corridor_mode=corridor_mode,
        family_diversity_multiplier=family_diversity_multiplier,
    )
    inputs = _prepare_pool_inputs(
        results, metric_user, disqualified, corridor_mode=corridor_mode
    )
    base_members, effective_mode = _select_base_members(inputs, corridor_delta)
    return _assemble_pool(
        inputs,
        base_members=base_members,
        effective_mode=effective_mode,
        top_k_candidates=top_k_candidates,
        corridor_delta=corridor_delta,
        family_diversity_multiplier=family_diversity_multiplier,
        enforce_family_diversity=enforce_family_diversity,
        algorithm_families=algorithm_families,
        allowed_families=allowed_families,
    )


def _prepare_pool_inputs(
    results: dict[str, PhaseResult],
    metric_user: str,
    disqualified: Iterable[str],
    *,
    corridor_mode: CorridorMode,
) -> _PoolInputs:
    """Convert scores to user semantics and resolve the corridor leader."""
    # Circuit breaker: disqualified algorithms never enter the pool. The
    # iterable is materialized BEFORE the dict-comprehension: a generator
    # passed as ``disqualified`` would otherwise be consumed by ``set(...)``.
    disqualified_set = set(disqualified)
    candidates = {
        name: value for name, value in results.items() if name not in disqualified_set
    }
    if not candidates:
        raise RuntimeError(
            "Cannot build a finalists pool: no valid results after removing "
            "disqualified algorithms"
        )
    user_scores = {
        name: to_user_value(metric_user, cand.score)
        for name, cand in candidates.items()
    }
    direction = user_direction(metric_user)
    if direction == "minimize":
        best_name = min(user_scores, key=lambda n: user_scores[n])
    else:
        best_name = max(user_scores, key=lambda n: user_scores[n])
    best_score = user_scores[best_name]
    score_spread = max(user_scores.values()) - min(user_scores.values())
    effective_mode = _effective_corridor_mode(corridor_mode, metric_user, best_score)
    return _PoolInputs(
        candidates=candidates,
        user_scores=user_scores,
        direction=direction,
        best_name=best_name,
        best_score=best_score,
        score_spread=score_spread,
        effective_mode=effective_mode,
    )


def _select_base_members(
    inputs: _PoolInputs, corridor_delta: float
) -> tuple[list[str], CorridorMode]:
    """Return the candidates inside the corridor and the applied mode."""
    base_members = [
        name
        for name in inputs.candidates
        if _in_corridor(
            inputs.user_scores[name],
            direction=inputs.direction,
            mode=inputs.effective_mode,
            best_score=inputs.best_score,
            score_spread=inputs.score_spread,
            delta=corridor_delta,
        )
    ]
    if inputs.best_name in base_members:
        return base_members, inputs.effective_mode
    # The multiplicative form excludes the leader itself when best < 0
    # (e.g. R² < 0): switch to the additive form (documented edge case).
    _LOG.warning(
        "Finalists corridor (mode=%s, direction=%s) excludes the leader "
        "%s (best %s); falling back to the additive corridor form",
        inputs.effective_mode,
        inputs.direction,
        inputs.best_name,
        inputs.best_score,
    )
    base_members = [
        name
        for name in inputs.candidates
        if _in_corridor(
            inputs.user_scores[name],
            direction=inputs.direction,
            mode="additive",
            best_score=inputs.best_score,
            score_spread=inputs.score_spread,
            delta=corridor_delta,
        )
    ]
    return base_members, "additive"


def _assemble_pool(
    inputs: _PoolInputs,
    *,
    base_members: list[str],
    effective_mode: CorridorMode,
    top_k_candidates: int,
    corridor_delta: float,
    family_diversity_multiplier: float,
    enforce_family_diversity: bool,
    algorithm_families: Mapping[str, str] | None,
    allowed_families: set[str] | None,
) -> list[str]:
    """Intersect the corridor with the top-K cap and apply the family top-up."""
    candidates = inputs.candidates
    ordered = sorted(candidates, key=lambda n: candidates[n].score, reverse=True)
    base_set = set(base_members)
    pool = [name for name in ordered if name in base_set][:top_k_candidates]

    def _in_corridor_by_name(name: str, delta: float) -> bool:
        return _in_corridor(
            inputs.user_scores[name],
            direction=inputs.direction,
            mode=effective_mode,
            best_score=inputs.best_score,
            score_spread=inputs.score_spread,
            delta=delta,
        )

    if enforce_family_diversity and len(pool) < top_k_candidates:
        _family_diversity_topup(
            pool,
            candidates=list(candidates),
            ordered=ordered,
            top_k_candidates=top_k_candidates,
            extended_delta=corridor_delta * family_diversity_multiplier,
            algorithm_families=algorithm_families,
            allowed_families=allowed_families,
            in_corridor=_in_corridor_by_name,
        )
    pool.sort(key=lambda n: candidates[n].score, reverse=True)
    return pool


def _validate_finalists_args(
    results: dict[str, PhaseResult],
    *,
    top_k_candidates: int,
    corridor_delta: float,
    corridor_mode: CorridorMode,
    family_diversity_multiplier: float,
) -> None:
    """Validate the arguments of ``select_finalists``."""
    if not results:
        raise RuntimeError("Cannot build a finalists pool from empty results")
    if top_k_candidates < 1:
        raise ValueError("top_k_candidates must be >= 1")
    if corridor_delta < 0:
        raise ValueError("corridor_delta must be >= 0")
    if corridor_mode not in ("multiplicative", "additive", "auto"):
        raise ValueError(
            f"corridor_mode must be 'multiplicative', 'additive' or 'auto'; "
            f"got {corridor_mode!r}"
        )
    if family_diversity_multiplier <= 0:
        raise ValueError("family_diversity_multiplier must be > 0")


def _effective_corridor_mode(
    corridor_mode: CorridorMode, metric_user: str, best_score: float
) -> CorridorMode:
    """Resolve the ``auto`` corridor form by the metric type."""
    if corridor_mode == "auto":
        if is_error_metric(metric_user):
            # Error → multiplicative, except the degenerate case best≈0
            # (MAE≈0): the multiplicative form yields a threshold ≈0 and
            # collapses the pool to the leader — switch to the additive form.
            effective_mode: CorridorMode = (
                "additive" if abs(best_score) <= _CORRIDOR_EPS else "multiplicative"
            )
        else:
            effective_mode = "additive"
    else:
        effective_mode = corridor_mode
    return effective_mode


def _family_diversity_topup(
    pool: list[str],
    *,
    candidates: list[str],
    ordered: list[str],
    top_k_candidates: int,
    extended_delta: float,
    algorithm_families: Mapping[str, str] | None,
    allowed_families: set[str] | None,
    in_corridor: Callable[[str, float], bool],
) -> None:
    """Soft family top-up of a single-family finalists pool (in place).

    Args:
        pool: The finalists pool (extended in place).
        candidates: The valid candidates in insertion order.
        ordered: The candidates ordered by the raw score.
        top_k_candidates: The hard cap on the pool size.
        extended_delta: The width of the extended corridor.
        algorithm_families: Algorithm → family map.
        allowed_families: Families permitted by the config.
        in_corridor: Whether a candidate is
            inside the corridor of the given width.
    """
    pool_families = {_family_of(name, algorithm_families) for name in pool}
    single_pool_family = next(iter(pool_families)) if len(pool_families) == 1 else None
    if single_pool_family is not None and (
        allowed_families is None or single_pool_family in allowed_families
    ):
        extended_members = [
            name for name in candidates if in_corridor(name, extended_delta)
        ]
        extended_set = set(extended_members)
        missing_families = {
            _family_of(name, algorithm_families)
            for name in candidates
            if _family_of(name, algorithm_families) != single_pool_family
        }
        if allowed_families is not None:
            missing_families &= allowed_families

        pool_names = set(pool)
        remaining = set(missing_families)
        while len(pool) < top_k_candidates and remaining:
            picked: str | None = None
            for name in ordered:
                family = _family_of(name, algorithm_families)
                if (
                    name not in pool_names
                    and name in extended_set
                    and family in remaining
                ):
                    picked = name
                    break
            if picked is None:
                break
            pool.append(picked)
            pool_names.add(picked)
            remaining.remove(_family_of(picked, algorithm_families))


# --------------------------------------------------------------------------- #
#  Robust winner selection                                                     #
#  Two-stage winner selection: finalists pool → training each finalist on     #
#  100% of the data ONCE → ModelSanityGate audit → ranking of the audited     #
#  candidates by RMSE_oof.                                                    #
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class FinalistFitRequest:
    """The inputs of one finalist training on 100% of the data.

    Attributes:
        algo_name: The algorithm name.
        algo_cfg: The algorithm configuration.
        X: The full feature matrix.
        y: The full target vector.
        best_params: The best hyperparameters from HPO.
        cfg: The root config.
        metric_name_sklearn: The metric name in sklearn semantics.
        validation_strategy: The resolved validation strategy.
        n_folds: The number of folds (for 'k_fold').
        test_size: The hold-out size.
        random_state: The engine seed (``general.random_state``) for the
            finalist's splits and model seeds; ``None`` — a non-reproducible
            fit.
        target_transform: The target transformation of the ``model`` step
            (``general.target_transform``): the same transformation the HPO
            trials trained on, so the finalist — a potential final artifact
            via ``persist_artifact(pre_trained_trainer=...)`` — matches the
            search scale.
        datetime_expansion: The datetime expansion applied upstream
            (``PreparedData.datetime_expansion``); registered on the trainer
            BEFORE fit so that the datetime-derived component columns are
            excluded from winsorization.
    """

    algo_name: str
    algo_cfg: AlgoCfg
    X: pd.DataFrame
    y: Series
    best_params: dict[str, object]
    cfg: Config
    metric_name_sklearn: str
    validation_strategy: ValidationStrategy | str
    n_folds: int
    test_size: float
    random_state: int | None
    target_transform: TargetTransform = TargetTransform.none
    datetime_expansion: dict[str, list[str]] | None = None


def _fit_finalist(request: FinalistFitRequest) -> ModelTrainer:
    """Train a finalist on 100% of the data and return its ``ModelTrainer``.

    Performs exactly one training pass (``ModelTrainer.fit``): validation
    scoring with the OOF channel plus a final fit on the full dataset. The
    result is reused downstream for ``RMSE_full``, the audit, and the report —
    no duplicated training.

    Args:
        request: The finalist fit request (see :class:`FinalistFitRequest`).
    """
    trainer = _build_trainer(
        FittedModelSpec(
            algo_name=request.algo_name,
            algo_cfg=request.algo_cfg,
            best_params=request.best_params,
            cfg=request.cfg,
            metric_name_sklearn=request.metric_name_sklearn,
            validation_strategy=request.validation_strategy,
            n_folds=request.n_folds,
            test_size=request.test_size,
            random_state=request.random_state,
            target_transform=request.target_transform,
        )
    )
    if request.datetime_expansion:
        trainer.register_datetime_expansion(request.datetime_expansion)
    trainer.fit(request.X, request.y)
    return trainer


def _to_candidate(
    algo_name: str,
    trainer: ModelTrainer,
    params: Params,
    cv_score: float,
    X: pd.DataFrame,
    y: Series,
) -> FinalistCandidate:
    """Assemble a ``FinalistCandidate`` from a trained ``ModelTrainer``.

    Computes the derived quantities (``y_pred_full``, ``rmse_full``) exactly
    once from the already-trained trainer; the OOF vector and the aggregated
    ``RMSE_oof`` (with its per-repeat standard deviation) come from the
    trainer's attributes. Only repeats with a finite per-repeat ``RMSE_oof``
    are forwarded to the Sanity Gate: the scoring layer invalidates a
    whole repeat with the ``inf`` sentinel, and the gate must use the same
    repeat set as the ranking aggregate. Without usable score metadata the
    vectors are forwarded as-is."""
    y_pred_full = np.asarray(trainer.predict(X), dtype=float).reshape(-1)
    rmse_full: float | None = None
    try:
        # The full-fit model predicts every row of X, so every row is
        # expected: a non-finite full-fit prediction is a quality defect and
        # raises (caught below → ``rmse_full = None``).
        rmse_full = oof_rmse(
            y, y_pred_full, expected=np.ones(len(y_pred_full), dtype=bool)
        )
    except ValueError:
        rmse_full = None
    vectors_by_repeat = getattr(trainer, "oof_predictions_by_repeat_", None)
    repeat_scores = getattr(trainer, "oof_repeat_scores_", None)
    y_pred_oof_by_repeat: list[Array | Series] | None = None
    has_valid_oof = True
    n_repeats = 1
    if isinstance(vectors_by_repeat, (list, tuple)) and vectors_by_repeat:
        repeat_vectors = list(vectors_by_repeat)
        n_repeats = len(repeat_vectors)
        if isinstance(repeat_scores, (list, tuple)) and len(repeat_scores) == len(
            repeat_vectors
        ):
            finite_mask = [np.isfinite(float(score)) for score in repeat_scores]
            has_valid_oof = any(finite_mask)
            repeat_vectors = [
                vector
                for vector, is_finite in zip(repeat_vectors, finite_mask, strict=True)
                if is_finite
            ]
        if repeat_vectors:
            y_pred_oof_by_repeat = repeat_vectors
    return FinalistCandidate(
        algo_name=algo_name,
        model=trainer.pipeline,
        params=params,
        cv_score=cv_score,
        rmse_oof=trainer.oof_score_,
        y_pred_oof=trainer.oof_predictions_,
        y_pred_full=y_pred_full,
        rmse_full=rmse_full,
        trainer=trainer,
        rmse_oof_std=getattr(trainer, "oof_score_std_", None),
        y_pred_oof_by_repeat=y_pred_oof_by_repeat,
        has_valid_oof=has_valid_oof,
        n_repeats=n_repeats,
    )


@dataclass(frozen=True)
class _FinalistSpec:
    """The immutable inputs of one finalist training task.

    Built once per pool member and passed to ``_train_finalist_worker``. The
    worker is a module-level function so that it can be serialized in the
    ``processes`` mode; the feature matrix ``X`` is NOT part of the spec —
    ``run_parallel`` transfers it through shared memory / the disk cache
    instead of pickling it for every finalist.

    Attributes:
        algo_name (str): The algorithm name.
        algo_cfg (AlgoCfg): The algorithm configuration.
        params (dict[str, object]): The best hyperparameters from HPO.
        cv_score (float): The raw HPO score of the candidate.
        cfg (Config): The root config (trainer assembly settings).
        metric_name_sklearn (str): The metric in sklearn semantics.
        validation_strategy (ValidationStrategy | str): The resolved
            validation strategy.
        n_folds (int): The number of folds (for 'k_fold').
        test_size (float | int): The hold-out size.
        random_state (int | None): The engine seed for splits and model
            seeds; ``None`` — a non-reproducible fit.
        target_transform (TargetTransform): The target transformation of the
            ``model`` step.
        datetime_expansion (dict[str, list[str]] | None): The datetime
            expansion registered on the trainer before fit.
        y (pd.Series): The full target vector.
    """

    algo_name: str
    algo_cfg: AlgoCfg
    params: dict[str, object]
    cv_score: float
    cfg: Config
    metric_name_sklearn: str
    validation_strategy: ValidationStrategy | str
    n_folds: int
    test_size: float | int
    random_state: int | None
    target_transform: TargetTransform
    datetime_expansion: dict[str, list[str]] | None
    y: Series


@dataclass(frozen=True)
class _TrainedFinalist:
    """A fitted finalist trainer and its in-memory per-repeat OOF vectors.

    ``ValidationScores.__getstate__`` deliberately drops
    ``oof_predictions_by_repeat`` from a serialized trainer (an
    ``O(repeats × rows)`` diagnostic that must not grow the artifact), so in
    the ``processes`` mode the trainer alone would arrive in the parent
    without the repeated-validation vectors. The worker returns them
    separately, and the parent reattaches them before assembling the
    ``FinalistCandidate``.

    Attributes:
        trainer (ModelTrainer): The fitted ``ModelTrainer``.
        oof_predictions_by_repeat (list[Array | Series] | None): The per-repeat OOF
            vectors (``None`` when the trainer keeps no such diagnostic, e.g.
            ``n_repeats = 1``).
        oof_expected_by_repeat (list[BoolArray] | None): The matching
            split-design masks (dropped by serialization alongside the
            vectors).
    """

    trainer: ModelTrainer
    oof_predictions_by_repeat: list[Array | Series] | None
    oof_expected_by_repeat: list[BoolArray] | None = None


def _train_finalist_worker(
    spec: _FinalistSpec, X: pd.DataFrame
) -> _TrainedFinalist | None:
    """Train one finalist on 100% of the data (a parallel task).

    A module-level function: serializable in the ``processes`` mode. A
    training failure does not abort the run — the reason is logged (WARNING)
    in the worker (forwarded to the parent's log) and ``None`` is returned,
    so the caller skips this candidate and keeps the others.

    Args:
        spec: The immutable inputs of the finalist training.
        X: The full feature matrix (transferred through shared memory / the
            disk cache by ``run_parallel`` in the processes mode).

    Returns:
        _TrainedFinalist | None: The fitted trainer with its per-repeat OOF
            vectors, or ``None`` if training failed.
    """
    try:
        trainer = _fit_finalist(
            FinalistFitRequest(
                algo_name=spec.algo_name,
                algo_cfg=spec.algo_cfg,
                X=X,
                y=spec.y,
                best_params=spec.params,
                cfg=spec.cfg,
                metric_name_sklearn=spec.metric_name_sklearn,
                validation_strategy=spec.validation_strategy,
                n_folds=spec.n_folds,
                test_size=spec.test_size,
                random_state=spec.random_state,
                target_transform=spec.target_transform,
                datetime_expansion=spec.datetime_expansion,
            )
        )
    except Exception as err:  # noqa: BLE001 — the finalist is excluded
        _LOG.warning(
            "Finalist %s failed to train on the full dataset: %s. "
            "The candidate is skipped.",
            spec.algo_name,
            err,
            exc_info=True,
        )
        return None
    vectors = getattr(trainer, "oof_predictions_by_repeat_", None)
    expected_vectors = getattr(trainer, "oof_expected_by_repeat_", None)
    return _TrainedFinalist(
        trainer=trainer,
        oof_predictions_by_repeat=(
            list(vectors) if isinstance(vectors, (list, tuple)) else None
        ),
        oof_expected_by_repeat=(
            list(expected_vectors)
            if isinstance(expected_vectors, (list, tuple))
            else None
        ),
    )


def _restore_trainer_repeat_vectors(trained: _TrainedFinalist) -> None:
    """Reattach the per-repeat OOF vectors lost by the process pickle.

    In the ``processes`` mode ``ValidationScores.__getstate__`` drops the
    diagnostic ``oof_predictions_by_repeat`` field; the worker carries it in
    ``_TrainedFinalist`` instead. The trainer restores its own state (only
    ``ModelTrainer`` mutates a ``ModelTrainer``); in the ``threads`` mode the
    vectors are already present, so nothing is restored.
    """
    vectors = trained.oof_predictions_by_repeat
    if vectors is None:
        return
    if getattr(trained.trainer, "oof_predictions_by_repeat_", None) is not None:
        return
    trained.trainer._restore_oof_repeat_vectors(vectors, trained.oof_expected_by_repeat)


def _build_finalist_specs(
    pool: list[str],
    phase_results: dict[str, PhaseResult],
    cfg: Config,
    prepared: PreparedData,
    random_state: int | None,
) -> list[_FinalistSpec]:
    """Build the training tasks of the finalists that have HPO results."""
    algos = _algorithms_as_dict(cfg.algorithms)
    return [
        _FinalistSpec(
            algo_name=name,
            algo_cfg=algos[name],
            params=phase_results[name].params,
            cv_score=phase_results[name].score,
            cfg=cfg,
            metric_name_sklearn=prepared.metric_sklearn,
            validation_strategy=prepared.resolved_validation,
            n_folds=prepared.resolved_n_folds,
            test_size=prepared.resolved_test_size,
            random_state=random_state,
            target_transform=cfg.general.target_transform,
            datetime_expansion=prepared.datetime_expansion,
            y=prepared.y,
        )
        for name in pool
        if name in phase_results
    ]


def _train_finalists(
    pool: list[str],
    phase_results: dict[str, PhaseResult],
    cfg: Config,
    prepared: PreparedData,
    random_state: int | None,
) -> dict[str, FinalistCandidate]:
    """Train every finalist in the pool on 100% of the data exactly once.

    When ``general.parallel_strategy`` is ``"algorithms"`` and the pool has
    more than one candidate, the trainings run through the same execution
    layer as the HPO phases: ``general.parallel_mode`` selects threads or
    processes, ``general.max_workers`` bounds the concurrency, and in the
    processes mode the feature matrix is transferred through shared memory.
    A single finalist is trained directly, without pool overhead.

    A training failure of a single finalist does not abort the run: the
    exception is caught, the reason is logged (WARNING), and the candidate is
    skipped (moving on to the next one).

    Args:
        pool: The ordered finalists pool (from ``select_finalists``).
        phase_results: HPO results
            "algorithm → PhaseResult".
        cfg: The root config.
        prepared: The prepared data and settings.
        random_state: The engine seed (``general.random_state``)
            forwarded to every finalist's ``ModelTrainer``.
    """
    specs = _build_finalist_specs(pool, phase_results, cfg, prepared, random_state)
    if not specs:
        return {}
    if cfg.general.parallel_strategy == "algorithms" and len(specs) > 1:
        outcomes = run_parallel_outcomes(
            ParallelTask(
                _train_finalist_worker,
                args_seq=[(spec, prepared.X) for spec in specs],
            ),
            max_workers=cfg.general.max_workers,
            mode=cfg.general.parallel_mode,
            # X is transferred through shared memory (or the disk cache)
            # instead of being pickled for every finalist.
            shared_args_indices=(
                [1] if cfg.general.parallel_mode == "processes" else None
            ),
            # None — the run_parallel default (forkserver, else spawn).
            mp_context=cfg.general.start_method,
        )
        trained_tasks: list[_TrainedFinalist | None] = []
        for spec, outcome in zip(specs, outcomes, strict=True):
            if not outcome.ok:
                _LOG.warning(
                    "Finalist %s failed to train on the full dataset: %s. "
                    "The candidate is skipped.",
                    spec.algo_name,
                    outcome.reason(),
                )
            trained_tasks.append(
                cast(_TrainedFinalist, outcome.value) if outcome.ok else None
            )
    else:
        trained_tasks = [_train_finalist_worker(spec, prepared.X) for spec in specs]

    candidates: dict[str, FinalistCandidate] = {}
    for spec, trained in zip(specs, trained_tasks, strict=True):
        if trained is None:
            continue
        _restore_trainer_repeat_vectors(trained)
        candidates[spec.algo_name] = _to_candidate(
            spec.algo_name,
            trained.trainer,
            spec.params,
            spec.cv_score,
            prepared.X,
            prepared.y,
        )
    return candidates
