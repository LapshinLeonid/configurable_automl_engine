"""Trial evaluation of the HPO runner.

Scores a trial pipeline with the resolved validation strategy
(``score_trial``: hold-out, fold-wise with intermediate reports for the
Optuna pruner, the pooled out-of-fold vector for non-additive metrics, or
the cross-validated fold mean) and returns the out-of-fold predictions for
BBC-CV. It also holds the scorer factory. It may import ``hpo.types`` and
``hpo.plans`` only; it must not import ``hpo.runner`` or
``configurable_automl_engine.tuner``.
"""

from __future__ import annotations

import logging as _logging
from dataclasses import dataclass, replace

import numpy as np
import optuna
from optuna.trial import FrozenTrial, Trial
from sklearn import model_selection
from sklearn.base import clone
from sklearn.model_selection import BaseCrossValidator
from sklearn.utils import _safe_indexing

from configurable_automl_engine.common.bbc_cv import BBC_MAX_OOF_CELLS
from configurable_automl_engine.common.casts import as_scorer
from configurable_automl_engine.common.errors import InvalidPredictionError
from configurable_automl_engine.common.metrics import get_scorer_object
from configurable_automl_engine.common.sklearn_compat import scorer_raw_parts
from configurable_automl_engine.common.types import (
    Array,
    Estimator,
    Frame,
    Scorer,
    Target,
)
from configurable_automl_engine.validation import iter_splits

from .fold_eval import (
    _final_intermediate_estimate,
    _final_pooled_estimate,
    _fit_predict_fold,
    _running_pooled_value,
    _warn_failed_fold,
)
from .plans import TrialScore, ValidationPlan
from .repeats import (
    RepeatScores,
    phase_oof_matrix,
    repeat_cv,
    run_repeat_scores,
    successful_repeat_oof,
)
from .types import (
    HPO_WORST_SCORE,
    HyperoptError,
    InvalidDataError,
)

log = _logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class FoldSplitSettings:
    """The split configuration of a fold-wise evaluation.

    Attributes:
        method: Split strategy (``'k_fold'`` or ``'loo'``).
        n_folds: Number of folds for ``k_fold``.
        test_size: Test fraction (unused for ``k_fold``/``loo``; kept so the
            ``iter_splits`` call stays uniform).
        random_state: The base split seed.
        validation: The resolved validation plan when the caller has one
            (the repeat seeds, the plan's CV splitter and the resolved
            hold-out size). ``None`` for a direct evaluator call.
    """

    method: str
    n_folds: int
    test_size: float | int
    random_state: int | None
    validation: ValidationPlan | None = None


@dataclass(frozen=True, slots=True)
class FoldScoringSettings:
    """The metric configuration of a fold-wise evaluation.

    Attributes:
        scorer: The sklearn scorer of the target metric.
        pool_metric: Whether the metric is non-additive and must be pooled
            over the accumulated OOF predictions.
        algo_name: The algorithm being evaluated (fallback WARNING
            deduplication).
        phase_name: The pipeline phase (fallback WARNING deduplication).
    """

    scorer: Scorer
    pool_metric: bool = False
    algo_name: str = ""
    phase_name: str = ""


@dataclass(frozen=True, slots=True)
class ReportSettings:
    """The Optuna reporting configuration of the fold loop.

    Attributes:
        trial: The current Optuna trial.
        step_offset: The global Optuna step offset of the repeat (the
            intermediate reports of every repeat keep distinct steps).
    """

    trial: Trial
    step_offset: int = 0


@dataclass(frozen=True, slots=True)
class RepeatSettings:
    """The repeat configuration of a trial evaluation.

    Attributes:
        n_repeats: The number of repeats (``1`` — a single split).
        split_aggregation: How the per-repeat scores are combined.
    """

    n_repeats: int = 1
    split_aggregation: str = "median"


@dataclass(frozen=True, slots=True)
class IntermediateFoldOutcome:
    """The fold loop result of the intermediate-report evaluator.

    Attributes:
        fold_scores: The per-fold scores (for additive metrics).
        pooled_y: The pooled target buffer (NaN where not covered).
        pooled_pred: The pooled prediction buffer (NaN where not covered).
        n_folds_total: The total fold count.
        n_failed_folds: The number of failed folds.
    """

    fold_scores: list[float]
    pooled_y: Array
    pooled_pred: Array
    n_folds_total: int
    n_failed_folds: int


@dataclass(frozen=True)
class _PooledFoldState:
    """Accumulated state of the pooled cross-validation fold loop."""

    fold_scores: list[float]
    fold_pairs: list[tuple[Array, Array]]
    pooled_y: Array
    pooled_pred: Array
    poolable: bool
    n_folds_total: int
    n_failed_folds: int


def _build_scorer(name: str) -> Scorer:
    """Create a scorer object from a metric name."""
    try:
        # get_scorer_object returns a scorer callable (a make_scorer or
        # sklearn scorer object)
        return as_scorer(get_scorer_object(name))
    except Exception as err:
        raise HyperoptError(f"Unknown metric name: '{name}'") from err


def _require_validation(split: FoldSplitSettings) -> ValidationPlan:
    """Return the validation plan of ``split`` (the CV paths need it)."""
    validation = split.validation
    if validation is None:
        raise ValueError(
            "A hold-out or fold-mean evaluation requires a validation plan "
            "in FoldSplitSettings.validation"
        )
    return validation


def _evaluate_with_intermediate_reports(
    estimator: Estimator,
    X: Frame,
    y: Target,
    *,
    split: FoldSplitSettings,
    scoring: FoldScoringSettings,
    report: ReportSettings,
    repeats: RepeatSettings,
    oof_out: Array | None = None,
) -> RepeatScores:
    """Evaluate the estimator fold by fold, publishing intermediate results.

    Serves as the early stopping enabler: after each fold the running estimate
    of the metric is published via ``trial.report``, followed by a call to
    ``trial.should_prune()``. A hopeless trial is interrupted by an
    ``optuna.TrialPruned`` exception before the full evaluation completes.

    For non-additive metrics (``pool_metric=True``: RMSE, MSE, R², nRMSE,
    RMSLE, D², explained_variance, max error, median absolute error) the
    published intermediate value is the metric
    computed over the predictions accumulated up to the current step (the
    pooled value over the covered rows), not the cumulative mean of per-fold
    values — each row enters the calculation exactly once, in the same way as
    the final pooled estimate. A fold whose fit/predict
    raises a NON-FATAL exception (e.g. ``TypeError``, ``KeyError``,
    ``IndexError``, ``ValueError``/``numpy.linalg.LinAlgError``) is PENALIZED:
    its rows are
    marked with NaN (they cannot enter the pooled estimate) and a warning is
    logged — a failed fold becomes NaN, i.e. the worst possible outcome; it
    must not abort the trial, and a model that crashes on most folds must not
    win over an honest one. A fold that COMPLETES but returns non-finite
    (NaN/Inf) predictions is penalized the same way (see
    ``_fit_predict_fold``): the model was required to predict these rows, and
    masking them out of the pooled value would reward a model that fails on
    most of the validation rows. Fatal exceptions (``MemoryError``,
    ``RuntimeError``, ``InvalidDataError``) are NOT swallowed — they propagate
    to ``handle_failure`` so the circuit breaker stays active. If EVERY fold
    fails, a ``ValueError`` is raised — the "no valid result" contract. A
    running pooled value that is
    itself non-finite
    (e.g. R² on a single LOO pair, which is undefined) is NOT published to
    ``trial.report``: Optuna pruners cannot handle NaN and would emit
    RuntimeWarnings and compare incorrectly. The step is skipped until the
    accumulated rows admit a finite pooled estimate. Additive metrics (MAE and
    similar per-sample means, ``pool_metric=False``) keep publishing the
    cumulative fold mean (which equals the pooled value); a failed fold is
    penalized with NaN in the cumulative mean, so the trial's FINAL estimate
    is NaN — the worst outcome.

    When the pooled value is impossible FINALLY (the scorer exposes no raw
    metric function, or no finite pair remains by the end of the evaluation),
    a WARNING about the fallback to the per-fold mean is logged once per
    (``algo_name``, ``phase_name``) pair. A TRANSIENT pooled failure inside
    the fold loop (e.g. the first fold predicted all-NaN) is not a metric
    degradation — the final pooled value may still be valid — so no WARNING
    is emitted there.

    Args:
        estimator: The estimator (possibly a pipeline) to evaluate.
        X: Feature matrix.
        y: Target variable vector.
        split: The split configuration (method, folds, seed, plan).
        scoring: The metric configuration (scorer, pooling, names).
        report: The Optuna reporting configuration (trial, step offset).
        repeats: The repeat configuration (count, aggregation).
        oof_out: An optional buffer of length
            ``len(X)``; when given, the out-of-fold predictions of the
            successful folds are written into it by position (the rows of
            failed folds stay untouched).

    Returns:
        RepeatScores: The per-repeat scores and their aggregate. The
            aggregate is the mean metric value across all folds (for additive
            metrics) or the pooled value over all rows (for non-additive
            metrics). NaN whenever at least one fold failed during evaluation
            — the caller turns it into ``HPO_WORST_SCORE`` (the worst
            outcome), so a failing model cannot win over an honest one.
    """
    if repeats.n_repeats > 1:
        # Every repeat is evaluated fold by fold with its own deterministic
        # split seed; its intermediate reports are shifted by the global step
        # offset, so the pruner keeps one comparable intermediate step per
        # (repeat, fold) while the final trial value is the aggregate over the
        # repeats (median by default).
        return run_repeat_scores(
            lambda repeat_index, seed, sub_oof: (
                _evaluate_with_intermediate_reports(
                    estimator,
                    X,
                    y,
                    split=replace(split, random_state=seed),
                    scoring=scoring,
                    report=replace(
                        report,
                        step_offset=report.step_offset + repeat_index * split.n_folds,
                    ),
                    repeats=RepeatSettings(),
                    oof_out=sub_oof,
                ).aggregated
            ),
            validation=split.validation,
            n_repeats=repeats.n_repeats,
            random_state=split.random_state,
            oof_out=oof_out,
            split_aggregation=repeats.split_aggregation,
            all_failed_message=(
                f"All {repeats.n_repeats} repeat(s) failed during evaluation — "
                "the estimate is impossible"
            ),
        )
    outcome = _run_intermediate_folds(
        estimator,
        X,
        y,
        split=split,
        scoring=scoring,
        report=report,
        oof_out=oof_out,
    )
    return RepeatScores(
        aggregated=_final_intermediate_estimate(
            scoring.scorer,
            outcome.fold_scores,
            outcome.pooled_y,
            outcome.pooled_pred,
            pool_metric=scoring.pool_metric,
            n_folds_total=outcome.n_folds_total,
            n_failed_folds=outcome.n_failed_folds,
            algo_name=scoring.algo_name,
            phase_name=scoring.phase_name,
        )
    )


def _run_intermediate_folds(
    estimator: Estimator,
    X: Frame,
    y: Target,
    *,
    split: FoldSplitSettings,
    scoring: FoldScoringSettings,
    report: ReportSettings,
    oof_out: Array | None,
) -> IntermediateFoldOutcome:
    """Evaluate every fold, publishing intermediate results and pruning.

    Returns:
        IntermediateFoldOutcome: The per-fold scores (for additive metrics),
            the pooled target and prediction buffers, the total fold count,
            and the number of failed folds.

    Raises:
        optuna.TrialPruned: If the pruner stops the trial.
    """
    fold_scores: list[float] = []
    # Non-additive metrics are pooled over the rows covered so far; the OOF
    # rows are accumulated in pre-allocated full-size buffers (no repeated
    # array concatenation — O(k·n) instead of O(n²) copies).
    n_rows = len(X)
    pooled_y_buf = np.full(n_rows, np.nan, dtype=float)
    pooled_pred_buf = np.full(n_rows, np.nan, dtype=float)
    n_folds_total = 0
    n_failed_folds = 0
    for fold_idx, (X_tr, X_te, y_tr, y_te, test_idx) in enumerate(
        iter_splits(
            X,
            y,
            method=split.method,
            n_folds=split.n_folds,
            test_size=split.test_size,
            random_state=split.random_state,
            include_indices=True,
        ),
        start=1,
    ):
        n_folds_total += 1
        fitted = _fit_predict_fold(estimator, X_tr, y_tr, X_te, fold_idx)
        if fitted is None:
            n_failed_folds += 1
            continue
        fold_estimator, fold_pred = fitted
        if oof_out is not None:
            oof_out[np.asarray(test_idx)] = fold_pred
        fold_true = np.asarray(y_te, dtype=float).reshape(-1)
        if scoring.pool_metric:
            idx = np.asarray(test_idx)
            pooled_y_buf[idx] = fold_true
            pooled_pred_buf[idx] = fold_pred
            running_value = _running_pooled_value(
                scoring.scorer,
                fold_estimator,
                X_te,
                y_te,
                pooled_y_buf,
                pooled_pred_buf,
                fold_scores,
            )
            # Optuna pruners cannot compare NaN intermediate values, so a
            # non-finite pooled value is not published.
            if np.isfinite(running_value):
                report.trial.report(running_value, step=report.step_offset + fold_idx)
        else:
            try:
                fold_scores.append(float(scoring.scorer(fold_estimator, X_te, y_te)))
            except (MemoryError, RuntimeError, InvalidDataError):
                raise
            except Exception as err:  # noqa: BLE001 — per-fold scoring, NaN semantics
                n_failed_folds += 1
                _warn_failed_fold(fold_idx, err, "score")
                continue
            running_value = float(np.mean(fold_scores))
            report.trial.report(running_value, step=report.step_offset + fold_idx)
        if report.trial.should_prune():
            log.debug(
                "Trial %d pruned by early stopping at step %d",
                report.trial.number,
                fold_idx,
            )
            raise optuna.TrialPruned()
    return IntermediateFoldOutcome(
        fold_scores=fold_scores,
        pooled_y=pooled_y_buf,
        pooled_pred=pooled_pred_buf,
        n_folds_total=n_folds_total,
        n_failed_folds=n_failed_folds,
    )


def _evaluate_pooled_cv(
    estimator: Estimator,
    X: Frame,
    y: Target,
    *,
    split: FoldSplitSettings,
    scoring: FoldScoringSettings,
    repeats: RepeatSettings,
    oof_out: Array | None = None,
) -> RepeatScores:
    """Evaluate a trial pipeline over pooled OOF predictions (non-additive).

    Iterates the folds (the same splits as ``cross_val_score(cv=cv_obj)`` via
    ``iter_splits``), collects the out-of-fold prediction/target vectors, and
    computes the metric over the whole vector at once — the same estimate the
    final ``ModelTrainer`` and the select phase use. This is the required form
    for non-additive metrics (RMSE, MSE, R², nRMSE, RMSLE, D²,
    explained_variance, max error, median absolute error): the pooled value
    differs from the average of per-fold values.

    The per-fold predictions must be finite: the fold's test rows are rows
    the model was REQUIRED to predict, so a completed fold with non-finite
    (NaN/Inf) predictions is a quality defect of the model, not a coverage
    gap — it is PENALIZED exactly like a fold that raised (its rows stay NaN
    in the pooled buffers, the trial's estimate becomes NaN; the values are
    never replaced with zeros). A fold whose fit/predict (or per-fold scoring,
    on the
    non-poolable path)
    raises a NON-FATAL exception (e.g. ``TypeError``, ``KeyError``,
    ``IndexError``, ``ValueError``/``numpy.linalg.LinAlgError``) is PENALIZED:
    the trial's estimate becomes NaN — mirroring
    ``cross_val_score(error_score=np.nan)`` (a failed fold became NaN, i.e.
    the worst possible outcome), so a model that crashes on most folds cannot
    win over an honest one. Fatal exceptions (``MemoryError``,
    ``RuntimeError``, ``InvalidDataError``) are NOT swallowed — they propagate
    to ``handle_failure`` so the circuit breaker stays active. If EVERY fold
    fails at the fit/predict stage, the evaluation is impossible and a
    ``ValueError`` is raised — the "no valid result" contract
    (mirroring ``cross_val_score``, which raises ``ValueError`` when every
    fit fails, and returns an all-NaN array when the fits succeed but every
    score is impossible).

    The per-fold scorer value is computed lazily — only when the pooled value
    cannot be computed — so per-fold scoring noise (e.g. LOO+R², where every
    fold R² is undefined on a single row) does not pollute the logs on the
    common path.

    If the pooled value cannot be computed (no valid pairs, or the scorer does
    not expose a raw metric function), the mean of the available per-fold
    values is returned as a defensive fallback, and a WARNING about the
    fallback is logged once per (``algo_name``, ``phase_name``) pair.

    Args:
        estimator: The estimator (possibly a pipeline) to evaluate.
        X: Feature matrix.
        y: Target variable vector.
        split: The split configuration (method, folds, seed, plan).
        scoring: The metric configuration (scorer, pooling, names).
        repeats: The repeat configuration (count, aggregation).
        oof_out: An optional buffer of length
            ``len(X)``; when given, the out-of-fold predictions of the
            successful folds are written into it by position.

    Returns:
        RepeatScores: The per-repeat scores and their aggregate. The
            aggregate is the pooled metric value over all out-of-fold rows.
            NaN whenever at least one fold failed during evaluation — the
            caller turns it into ``HPO_WORST_SCORE`` (the worst outcome), so
            a failing model cannot win over an honest one.
    """
    if repeats.n_repeats > 1:
        return run_repeat_scores(
            lambda _r, seed, sub_oof: (
                _evaluate_pooled_cv(
                    estimator,
                    X,
                    y,
                    split=replace(split, random_state=seed),
                    scoring=scoring,
                    repeats=RepeatSettings(),
                    oof_out=sub_oof,
                ).aggregated
            ),
            validation=split.validation,
            n_repeats=repeats.n_repeats,
            random_state=split.random_state,
            oof_out=oof_out,
            split_aggregation=repeats.split_aggregation,
            all_failed_message=(
                f"All {repeats.n_repeats} repeat(s) failed during evaluation — "
                "the pooled estimate is impossible"
            ),
        )
    state = _run_pooled_folds(
        estimator,
        X,
        y,
        split=split,
        scoring=scoring,
        oof_out=oof_out,
    )
    return RepeatScores(
        aggregated=_final_pooled_estimate(
            scoring.scorer,
            state.fold_scores,
            state.fold_pairs,
            state.pooled_y,
            state.pooled_pred,
            poolable=state.poolable,
            n_folds_total=state.n_folds_total,
            n_failed_folds=state.n_failed_folds,
            algo_name=scoring.algo_name,
            phase_name=scoring.phase_name,
        )
    )


def _run_pooled_folds(
    estimator: Estimator,
    X: Frame,
    y: Target,
    *,
    split: FoldSplitSettings,
    scoring: FoldScoringSettings,
    oof_out: Array | None,
) -> _PooledFoldState:
    """Accumulate the pooled OOF buffers and the per-fold fallback scores."""
    fold_scores: list[float] = []
    poolable = scorer_raw_parts(scoring.scorer)[0] is not None
    n_rows = len(X)
    pooled_y = np.full(n_rows, np.nan, dtype=float)
    pooled_pred = np.full(n_rows, np.nan, dtype=float)
    fold_pairs: list[tuple[Array, Array]] = []
    n_folds_total = 0
    n_failed_folds = 0
    for X_tr, X_te, y_tr, y_te, test_idx in iter_splits(
        X,
        y,
        method=split.method,
        n_folds=split.n_folds,
        test_size=split.test_size,
        random_state=split.random_state,
        include_indices=True,
    ):
        n_folds_total += 1
        fitted = _fit_predict_fold(estimator, X_tr, y_tr, X_te, n_folds_total)
        if fitted is None:
            n_failed_folds += 1
            continue
        fold_estimator, fold_pred = fitted
        if oof_out is not None:
            oof_out[np.asarray(test_idx)] = fold_pred
        fold_true = np.asarray(y_te, dtype=float).reshape(-1)
        if not poolable:
            try:
                fold_scores.append(float(scoring.scorer(fold_estimator, X_te, y_te)))
            except (MemoryError, RuntimeError, InvalidDataError):
                raise
            except Exception as err:  # noqa: BLE001 — per-fold scoring, NaN semantics
                n_failed_folds += 1
                _warn_failed_fold(n_folds_total, err, "score")
            continue
        idx = np.asarray(test_idx)
        pooled_y[idx] = fold_true
        pooled_pred[idx] = fold_pred
        fold_pairs.append((fold_true, fold_pred))
    return _PooledFoldState(
        fold_scores=fold_scores,
        fold_pairs=fold_pairs,
        pooled_y=pooled_y,
        pooled_pred=pooled_pred,
        poolable=poolable,
        n_folds_total=n_folds_total,
        n_failed_folds=n_failed_folds,
    )


def _phase_oof_matrix(
    phase_trials: list[FrozenTrial], trial_oof: dict[int, Array]
) -> Array | None:
    """Stack the kept OOF vectors of the phase's own COMPLETED trials.

    A multi-split trial stores one OOF vector per repeat — the repeats are
    stacked along the configuration axis (every repeat is a separate BBC-CV
    configuration). The total size is bounded by ``BBC_MAX_OOF_CELLS``: over
    the budget the matrix is not built and ``None`` is returned.

    Returns:
        np.ndarray | None: A ``(n_configurations, n_rows)`` matrix in trial
            (then repeat) order, or ``None`` when no completed trial kept its
            predictions (OOF collection off included) or the budget is
            exceeded.
    """
    return phase_oof_matrix(phase_trials, trial_oof, max_cells=BBC_MAX_OOF_CELLS)


def score_trial(
    estimator: Estimator,
    X: Frame,
    y: Target,
    *,
    trial: Trial,
    split: FoldSplitSettings,
    scoring: FoldScoringSettings,
    repeats: RepeatSettings,
    pruning_active: bool,
    collect_oof: bool = False,
) -> TrialScore:
    """Score the trial pipeline with the selected validation strategy.

    Evaluates ``estimator`` with the validation strategy of the plan; the
    estimator itself is not fitted (every split fits a clone). A non-finite
    result (+inf on an nrmse error or NaN) is replaced with
    ``HPO_WORST_SCORE`` — the "worst outcome" sentinel (the
    ``train_test_split`` hold-out value is returned as is). A model that
    returns non-finite (NaN/Inf) predictions on rows it was REQUIRED to
    predict (the hold-out rows, or a CV fold's test rows) does not get a
    masked estimate: a fold with such predictions is penalized to NaN (the
    worst outcome) and the hold-out path raises ``InvalidPredictionError``
    (a non-fatal ``ValueError`` — the trial is pruned). Hyperparameter
    generation and pipeline assembly happen in ``_objective`` BEFORE this
    function is invoked and outside try/except: errors from a user space
    function or the model constructor must propagate (trial FAIL) rather
    than turn into pruning/disqualification. With ``pruning_active`` the
    intermediate values are reported to ``trial`` for the Optuna pruner.

    Args:
        estimator: The pipeline/model of the current trial.
        X: The feature matrix.
        y: The target vector.
        trial: The current Optuna trial object.
        split: The split configuration (method, folds, seed, plan).
        scoring: The metric configuration (scorer, pooling, names).
        repeats: The repeat configuration (count, aggregation).
        pruning_active: Whether the pruner is applied (fold-wise
            evaluation with intermediate reports).
        collect_oof: Whether the out-of-fold predictions are
            returned.
    Returns:
        TrialScore: The target metric value and, with ``collect_oof``, the
            out-of-fold predictions by row position.
    Raises:
        ValueError: Non-fatal evaluation error (the trial is pruned).
        MemoryError, RuntimeError, InvalidDataError: Fatal failures —
            counted in the ``handle_failure`` counter.
        optuna.TrialPruned: Pruning by the early stopping pruner.
    """
    if collect_oof:
        oof = (
            np.full((repeats.n_repeats, len(X)), np.nan, dtype=float)
            if repeats.n_repeats > 1
            else np.full(len(X), np.nan, dtype=float)
        )
    else:
        oof = None
    if split.method == "train_test_split":
        # The hold-out value is returned as is (a non-finite one fails the
        # trial in Optuna).
        result = _score_holdout(
            estimator,
            X,
            y,
            split=split,
            scoring=scoring,
            repeats=repeats,
            oof_out=oof,
        )
    elif pruning_active:
        # Early stopping: evaluate fold by fold and publish intermediate
        # results for the Optuna pruner. For non-additive metrics the
        # published value is the pooled metric over the predictions
        # accumulated up to the current step.
        result = _evaluate_with_intermediate_reports(
            estimator,
            X,
            y,
            split=split,
            scoring=scoring,
            report=ReportSettings(trial=trial),
            repeats=repeats,
            oof_out=oof,
        )
    elif scoring.pool_metric:
        # Non-additive metrics (RMSE, MSE, R², nRMSE): evaluate over the
        # pooled OOF vector at once (the same estimate the final
        # ModelTrainer and the select phase use) instead of averaging
        # per-fold values. The splits are the same as
        # ``cross_val_score(cv=cv_obj)``.
        result = _evaluate_pooled_cv(
            estimator,
            X,
            y,
            split=split,
            scoring=scoring,
            repeats=repeats,
            oof_out=oof,
        )
    else:
        result = _score_fold_mean(
            estimator,
            X,
            y,
            split=split,
            scoring=scoring,
            repeats=repeats,
            oof_out=oof,
        )
    # If we got +inf (an nrmse error) or NaN, return the worst float
    # (analog of the float32 minimum or float('-inf')).
    selected_oof = successful_repeat_oof(oof, list(result.success), repeats.n_repeats)
    value = result.aggregated if np.isfinite(result.aggregated) else HPO_WORST_SCORE
    return TrialScore(value=value, oof=selected_oof, repeat_scores=result.scores)


def _score_holdout(
    estimator: Estimator,
    X: Frame,
    y: Target,
    *,
    split: FoldSplitSettings,
    scoring: FoldScoringSettings,
    repeats: RepeatSettings,
    oof_out: Array | None = None,
) -> RepeatScores:
    """Score a clone of the estimator on the ``train_test_split`` hold-out.

    If 'auto' was resolved in make_cv, the already computed
    (dataset-dependent) integer test size is used so that ``iter_splits``
    does not recompute the decision; otherwise — the fixed fraction.

    The hold-out rows are rows the model was REQUIRED to predict: a
    non-finite (NaN/Inf) prediction on any of them raises
    ``InvalidPredictionError`` — a quality defect of the model that must not
    be masked out of the estimate (a model that fails on most of the hold-out
    rows must not get a good score from the few rows it predicted; the
    values are never replaced with zeros). The error is a non-fatal
    ``ValueError``: the trial is pruned by the caller's failure contract.

    With several repeats every repeat draws its own hold-out split (the
    deterministic seed of the repeat); a failed repeat is penalized, only all
    failed repeats fail the trial.

    Returns:
        RepeatScores: The raw metric value on the hold-out rows (the
            aggregate over the repeats when ``n_repeats > 1``).

    Raises:
        InvalidPredictionError: If the model returned a non-finite
            prediction for at least one hold-out row (the single-repeat
            path).
    """
    validation = _require_validation(split)
    if repeats.n_repeats > 1:
        return run_repeat_scores(
            lambda _r, seed, sub_oof: (
                _score_holdout(
                    estimator,
                    X,
                    y,
                    split=replace(split, random_state=seed),
                    scoring=scoring,
                    repeats=RepeatSettings(),
                    oof_out=sub_oof,
                ).aggregated
            ),
            validation=validation,
            n_repeats=repeats.n_repeats,
            random_state=split.random_state,
            oof_out=oof_out,
            split_aggregation=repeats.split_aggregation,
            all_failed_message=(
                f"All {repeats.n_repeats} hold-out repeat(s) failed during "
                "evaluation — the estimate is impossible"
            ),
        )
    model = clone(estimator)
    if oof_out is None:
        X_tr, X_te, y_tr, y_te = next(
            iter_splits(
                X,
                y,
                method="train_test_split",
                test_size=validation.split_test_size,
                random_state=split.random_state,
            )
        )
        model.fit(X_tr, y_tr)
        _check_holdout_predictions_finite(model, X_te)
        return RepeatScores(aggregated=float(scoring.scorer(model, X_te, y_te)))
    # OOF collection: the same split, with the test row positions.
    X_tr, X_te, y_tr, y_te, test_idx = next(
        iter_splits(
            X,
            y,
            method="train_test_split",
            test_size=validation.split_test_size,
            random_state=split.random_state,
            include_indices=True,
        )
    )
    model.fit(X_tr, y_tr)
    holdout_pred = np.asarray(model.predict(X_te), dtype=float).reshape(-1)
    # The hold-out rows are rows the model was REQUIRED to predict: a
    # non-finite prediction is a quality defect (see the docstring).
    if not np.isfinite(holdout_pred).all():
        raise InvalidPredictionError(
            "Model returned non-finite predictions for validation samples "
            f"({int((~np.isfinite(holdout_pred)).sum())} of "
            f"{len(holdout_pred)} hold-out rows)"
        )
    oof_out[np.asarray(test_idx)] = holdout_pred
    return RepeatScores(aggregated=float(scoring.scorer(model, X_te, y_te)))


def _check_holdout_predictions_finite(model: Estimator, X_te: Frame) -> None:
    """Raise ``InvalidPredictionError`` on non-finite hold-out predictions."""
    pred = np.asarray(model.predict(X_te), dtype=float).reshape(-1)
    if not np.isfinite(pred).all():
        raise InvalidPredictionError(
            "Model returned non-finite predictions for validation samples "
            f"({int((~np.isfinite(pred)).sum())} of {len(pred)} hold-out rows)"
        )


def _score_fold_mean(
    estimator: Estimator,
    X: Frame,
    y: Target,
    *,
    split: FoldSplitSettings,
    scoring: FoldScoringSettings,
    repeats: RepeatSettings,
    oof_out: Array | None = None,
) -> RepeatScores:
    """The fold-average score of additive metrics (``cross_val_score``).

    With several repeats every repeat is scored on its own deterministic
    k-fold split (the same splits as ``iter_splits``), the per-repeat scores
    are aggregated (median by default). ``validation.cv`` is guaranteed
    non-None here: a non-train_test_split and non-pruning branch means
    k_fold/loo, where make_cv always creates a cv object.
    """
    validation = _require_validation(split)
    if repeats.n_repeats > 1:
        return run_repeat_scores(
            lambda _r, seed, sub_oof: _score_fold_mean_once(
                estimator,
                X,
                y,
                repeat_cv(validation, seed),
                scoring.scorer,
                sub_oof,
            ),
            validation=validation,
            n_repeats=repeats.n_repeats,
            random_state=split.random_state,
            oof_out=oof_out,
            split_aggregation=repeats.split_aggregation,
            all_failed_message=(
                f"All {repeats.n_repeats} repeat(s) failed during evaluation — "
                "the fold-mean estimate is impossible"
            ),
        )
    return RepeatScores(
        aggregated=_score_fold_mean_once(
            estimator, X, y, validation.cv, scoring.scorer, oof_out
        )
    )


def _score_fold_mean_once(
    estimator: Estimator,
    X: Frame,
    y: Target,
    cv: BaseCrossValidator,
    scorer: Scorer,
    oof_out: Array | None,
) -> float:
    """The fold-average score of one repeat."""
    if oof_out is None:
        scores = model_selection.cross_val_score(
            estimator,
            X,
            y,
            cv=cv,
            scoring=scorer,
            n_jobs=1,
        )
        return float(np.mean(scores))
    # Additive metrics with OOF collection: the same fold scores as
    # ``cross_val_score`` (same cv object and scorer), with the fold
    # estimators kept to predict their test rows. The fold-average
    # ``cross_validate`` scoring mirrors the ``cross_val_score`` contract: a
    # fold whose predictions break the metric is set to NaN by sklearn, so a
    # non-finite average already means the per-fold non-finite check below
    # raised (a fold with NaN/Inf predictions cannot coexist with a finite
    # average).
    cv_res = model_selection.cross_validate(
        estimator,
        X,
        y,
        cv=cv,
        scoring=scorer,
        n_jobs=1,
        return_estimator=True,
        return_indices=True,
    )
    avg_score = float(np.mean(cv_res["test_score"]))
    for fold_est, test_idx in zip(
        cv_res["estimator"], cv_res["indices"]["test"], strict=True
    ):
        fold_pred = np.asarray(
            fold_est.predict(_safe_indexing(X, test_idx)), dtype=float
        ).reshape(-1)
        # The fold's test rows are rows the model was REQUIRED to predict: a
        # non-finite prediction is a quality defect (not a coverage gap) —
        # the OOF vector must not carry it as a masked-out row (the value is
        # never replaced with zeros).
        if not np.isfinite(fold_pred).all():
            raise InvalidPredictionError(
                "Model returned non-finite predictions for validation samples "
                f"({int((~np.isfinite(fold_pred)).sum())} of {len(fold_pred)} "
                "rows in one fold)"
            )
        oof_out[test_idx] = fold_pred
    return avg_score
