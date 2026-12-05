"""Building the experimental top-K ensemble (training engine step).

The step runs after the terminal select step, when
``general.ensemble.enable`` is true: the top-K algorithms of the run's
leaderboard (``PhaseContext.leaderboard_snapshot`` — the full last-HPO
phase leaderboard, the same records the result leaderboard is built
from) are retrained on 100% of the data (``finalists._fit_finalist`` —
the shared assembly point), their validation scores in user semantics
are converted into normalized weights
(``experiment.ensemble.compute_weights`` — direction-aware) and the
predictions are averaged (``experiment.ensemble.EnsembleModel``). When
``general.holdout_fraction`` reserves an outer hold-out, the final
members are refit on all rows while a separate train-part fit supplies
the OOF vectors of the winner-vs-ensemble comparison, so the artifact
uses the full dataset and the comparison stays aligned to ``prepared.y``.

The module imports the pure ensemble core from the ``experiment``
package (the building-block layer) and the finalists trainer from the
engine; it must not import ``component`` or ``select_steps``. The
ensemble is an ADDITIONAL experimental output: the winner, the winner
artifact and the terminal selection are not affected. A failure of the
ensemble step never aborts the run: the reason is logged and the result
simply carries no ``ensemble`` section.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from configurable_automl_engine.common.definitions import MetricDirection
from configurable_automl_engine.common.metrics import to_user_value, user_direction
from configurable_automl_engine.common.types import DataFrame, JSONDict, Series, Target
from configurable_automl_engine.experiment.ensemble import (
    EnsembleMember,
    EnsembleModel,
    compute_weights,
    resolve_metric_direction,
    select_top_k,
    winner_vs_ensemble_comparison,
)
from configurable_automl_engine.trainer import ModelTrainer
from configurable_automl_engine.validation import resolved_n_repeats

from .config_parser import Config
from .finalists import FinalistFitRequest, _fit_finalist
from .hpo_phases import _algorithms_as_dict
from .state import PhaseContext, PreparedData

_LOG = logging.getLogger(__name__)

__all__ = ["build_ensemble_from_context", "top_k_from_leaderboard"]


def _full_training_data(
    prepared: PreparedData,
) -> tuple[DataFrame, Series, bool]:
    """Return the final-training data and whether an outer hold-out exists.

    With ``general.holdout_fraction`` set, ``prepared.X``/``prepared.y`` carry
    only the train part of the outer split; the final ensemble members must be
    refit on the concatenation of both parts, exactly like the winner artifact
    in ``persist_artifact``. The hold-out rows are appended in the
    deterministic order produced by ``prepare_dataset``.

    Args:
        prepared: The prepared data of the run.

    Returns:
        tuple[pd.DataFrame, pd.Series, bool]: The feature matrix and target
            for final training (all rows when a hold-out is reserved) and a
            flag telling whether a reserved outer hold-out was concatenated.
    """
    if prepared.holdout_X is None or prepared.holdout_y is None:
        return prepared.X, prepared.y, False
    full_X = pd.concat([prepared.X, prepared.holdout_X], axis=0)
    full_y = pd.concat([prepared.y, prepared.holdout_y], axis=0)
    return full_X, full_y, True


def top_k_from_leaderboard(
    ctx: PhaseContext,
    metric_user: str,
    k: int,
) -> tuple[list[str], dict[str, float]]:
    """Select the top-K leaderboard members and their user-semantic scores.

    Reuses the documented select-step top-K semantics
    (``experiment.ensemble.select_top_k``) over the user-semantic scores
    of the leaderboard snapshot: raw optimizer scores are converted with
    ``to_user_value`` (positive RMSE/MAE, plain R²), so the direction
    handling lives in one place. ``k`` is a strict maximum ensemble size.
    The winner of the terminal select step is always kept in the
    selection: the ensemble must include the best model even when the
    snapshot ordering and the terminal select disagree. When that
    divergence puts the winner outside the top-K, the lowest-ranked
    selected member makes room for it, so the result never grows beyond
    ``k`` members.

    Args:
        ctx: The final phase context (the leaderboard snapshot and the
            terminal winner are read).
        metric_user: The user-facing comparison metric name.
        k: The maximum ensemble size (≥ 1).

    Returns:
        tuple[list[str], dict[str, float]]: The selected member names in
            rank order (best first) and their user-semantic scores. The
            list holds at most ``k`` names.

    Raises:
        ValueError: The leaderboard snapshot is empty (no valid scores —
            "no trained models" for the ensemble) or a score fails the
            winner-score invariant.
    """
    if not ctx.leaderboard_snapshot:
        raise ValueError(
            "Cannot build the ensemble: no trained models available "
            "(no algorithm produced a valid score in the run)"
        )
    user_scores = {
        name: to_user_value(metric_user, record.score)
        for name, record in ctx.leaderboard_snapshot.items()
    }
    selected = select_top_k(user_scores, k, direction=metric_user)
    if ctx.winner_algo and ctx.winner_algo not in selected:
        # The terminal winner usually is rank 1 of the top-K (raw scores
        # are monotone in user semantics for both directions), but a
        # select step may rank it differently (e.g. sanity_gate ranks by
        # the OOF aggregate), so it can legitimately fall outside the
        # top-K. ``k`` is a strict maximum: the lowest-ranked selected
        # member is dropped to make room, and the winner is inserted at
        # its score position among the remaining members so the reported
        # ranks stay best-first. K=1 therefore keeps only the winner.
        if ctx.winner_algo not in user_scores:
            # No record at all: the winner cannot become a member (no
            # score, no retrain source) — the top-K selection stays as is.
            return selected, user_scores
        if selected:
            selected.pop()
        winner_score = user_scores[ctx.winner_algo]
        resolved = resolve_metric_direction(metric_user)
        if resolved is MetricDirection.maximize:
            # Descending order: the first member with a strictly
            # smaller score is the winner's insertion point.
            position = len(selected)
            for idx, name in enumerate(selected):
                if user_scores[name] < winner_score:
                    position = idx
                    break
        else:
            # Ascending order (minimize): the first member with a
            # strictly greater score is the winner's insertion point;
            # ties keep the earlier member ahead (the same tie-break
            # as the top-K ranking).
            position = len(selected)
            for idx, name in enumerate(selected):
                if user_scores[name] > winner_score:
                    position = idx
                    break
        selected.insert(position, ctx.winner_algo)
    return selected, user_scores


def _trainer_oof_by_repeat(
    trainer: ModelTrainer, n_repeats: int
) -> list[Target] | None:
    """Return one OOF prediction vector per repeat (or ``None``).

    With one repeat the representative ``oof_predictions_`` vector is
    wrapped into a one-element list — the value a single-split run reports.
    With several repeats the per-repeat vectors are required: a
    representative vector alone cannot produce the
    "same repeats" comparison.
    """
    if n_repeats > 1:
        vectors = getattr(trainer, "oof_predictions_by_repeat_", None)
        if isinstance(vectors, (list, tuple)) and len(vectors) == n_repeats:
            return list(vectors)
        return None
    vector = getattr(trainer, "oof_predictions_", None)
    return None if vector is None else [vector]


def _build_winner_comparison(
    *,
    prepared: PreparedData,
    selected: list[str],
    predictors: Mapping[str, ModelTrainer],
    weights: Mapping[str, float],
    winner_algo: str | None,
    winner_trainer: ModelTrainer | None,
    n_repeats: int,
    split_aggregation: str,
) -> JSONDict | None:
    """Build the winner-vs-ensemble comparison from the member OOF vectors.

    The ensemble prediction of every repeat is the weighted average of the
    member OOF vectors of that repeat; both the ensemble and the winner are
    scored by RMSE on the same rows of the same repeat, and the per-repeat
    values are aggregated by ``split_aggregation``. Any missing OOF vector
    or uncovered repeat makes the comparison unavailable (``None``) — the
    ensemble itself is still reported; the failure never aborts the step.
    """
    if winner_algo is None:
        _LOG.info("Ensemble comparison skipped: the run has no terminal winner")
        return None
    member_predictions_by_repeat: list[dict[str, Target]] = [
        {} for _ in range(n_repeats)
    ]
    for name in selected:
        vectors = _trainer_oof_by_repeat(predictors[name], n_repeats)
        if vectors is None:
            _LOG.info(
                "Ensemble comparison skipped: member %s has no per-repeat "
                "OOF predictions",
                name,
            )
            return None
        for repeat_index, vector in enumerate(vectors):
            member_predictions_by_repeat[repeat_index][name] = vector

    winner_vectors: list[Target] | None = None
    for trainer in (winner_trainer, predictors.get(winner_algo)):
        if trainer is None:
            continue
        vectors = _trainer_oof_by_repeat(trainer, n_repeats)
        if vectors is not None:
            winner_vectors = vectors
            break
    if winner_vectors is None:
        _LOG.info(
            "Ensemble comparison skipped: the winner has no per-repeat OOF predictions"
        )
        return None
    return winner_vs_ensemble_comparison(
        y_true=prepared.y,
        member_predictions_by_repeat=member_predictions_by_repeat,
        winner_predictions_by_repeat=winner_vectors,
        weights=weights,
        winner_algorithm=winner_algo,
        split_aggregation=split_aggregation,
    )


@dataclass(frozen=True)
class _EnsembleSelection:
    """The selected members, their scores and the resolved weights."""

    selected: list[str]
    user_scores: dict[str, float]
    weights: dict[str, float]
    n_repeats: int


def _select_ensemble_members(
    cfg: Config, prepared: PreparedData, ctx: PhaseContext
) -> _EnsembleSelection | None:
    """Resolve the top-K members and their weights (``None`` on failure)."""
    ensemble_cfg = cfg.general.ensemble
    try:
        n_repeats = resolved_n_repeats(
            cfg.general.n_repeats, prepared.resolved_validation
        )
        selected, user_scores = top_k_from_leaderboard(
            ctx, prepared.metric_user, ensemble_cfg.k
        )
    except (ValueError, RuntimeError) as err:
        _LOG.warning("Ensemble step skipped: %s", err)
        return None
    _LOG.info(
        "Ensemble: top-K selection (k=%d, weight_method=%s) selected %s",
        ensemble_cfg.k,
        ensemble_cfg.weight_method,
        selected,
    )
    try:
        weights = compute_weights(
            {name: user_scores[name] for name in selected},
            direction=prepared.metric_user,
            method=ensemble_cfg.weight_method,
        )
    except (ValueError, RuntimeError) as err:
        _LOG.warning("Ensemble step skipped: %s", err)
        return None
    return _EnsembleSelection(
        selected=selected,
        user_scores=user_scores,
        weights=weights,
        n_repeats=n_repeats,
    )


def _train_ensemble_members(
    cfg: Config,
    prepared: PreparedData,
    ctx: PhaseContext,
    selection: _EnsembleSelection,
    full_X: DataFrame,
    full_y: Series,
    has_holdout: bool,
) -> tuple[dict[str, ModelTrainer], dict[str, ModelTrainer], dict[str, float]] | None:
    """Retrain every selected member on the full (or train-part) data."""
    algos = _algorithms_as_dict(cfg.algorithms)
    predictors: dict[str, ModelTrainer] = {}
    evaluation_predictors: dict[str, ModelTrainer] = {}
    scores: dict[str, float] = {}
    for name in selection.selected:
        if name not in ctx.leaderboard_snapshot:
            _LOG.warning("Ensemble member %s has no leaderboard record", name)
            return None
        record = ctx.leaderboard_snapshot[name]
        if name not in algos:
            _LOG.warning(
                "Ensemble member %s is missing from the algorithms config", name
            )
            return None
        try:
            evaluation_trainer = _fit_finalist(
                FinalistFitRequest(
                    algo_name=name,
                    algo_cfg=algos[name],
                    X=prepared.X,
                    y=prepared.y,
                    best_params=record.params,
                    cfg=cfg,
                    metric_name_sklearn=prepared.metric_sklearn,
                    validation_strategy=prepared.resolved_validation,
                    n_folds=prepared.resolved_n_folds,
                    test_size=prepared.resolved_test_size,
                    random_state=cfg.general.random_state,
                    target_transform=cfg.general.target_transform,
                    datetime_expansion=prepared.datetime_expansion,
                )
            )
            if has_holdout:
                trainer = _fit_finalist(
                    FinalistFitRequest(
                        algo_name=name,
                        algo_cfg=algos[name],
                        X=full_X,
                        y=full_y,
                        best_params=record.params,
                        cfg=cfg,
                        metric_name_sklearn=prepared.metric_sklearn,
                        validation_strategy=prepared.resolved_validation,
                        n_folds=prepared.resolved_n_folds,
                        test_size=prepared.resolved_test_size,
                        random_state=cfg.general.random_state,
                        target_transform=cfg.general.target_transform,
                        datetime_expansion=prepared.datetime_expansion,
                    )
                )
            else:
                trainer = evaluation_trainer
        except Exception as err:  # noqa: BLE001 — the ensemble step is best-effort
            _LOG.warning(
                "Ensemble member %s failed to retrain on the full dataset: %s; "
                "the ensemble step is skipped",
                name,
                err,
            )
            return None
        predictors[name] = trainer
        evaluation_predictors[name] = evaluation_trainer
        scores[name] = selection.user_scores[name]
    return predictors, evaluation_predictors, scores


def _build_ensemble_model(
    prepared: PreparedData,
    selection: _EnsembleSelection,
    scores: dict[str, float],
    predictors: dict[str, ModelTrainer],
) -> EnsembleModel | None:
    """Assemble the weighted-average ensemble model (``None`` on failure)."""
    members = [
        EnsembleMember(
            name=name,
            score=scores[name],
            weight=selection.weights[name],
            rank=idx,
        )
        for idx, name in enumerate(selection.selected, start=1)
    ]
    try:
        return EnsembleModel(
            metric_user=prepared.metric_user,
            metric_direction=user_direction(prepared.metric_user),
            members=members,
            predictors=predictors,
        )
    except (ValueError, TypeError) as err:
        _LOG.warning("Ensemble step skipped: %s", err)
        return None


def build_ensemble_from_context(
    *,
    cfg: Config,
    prepared: PreparedData,
    ctx: PhaseContext,
) -> tuple[EnsembleModel, JSONDict] | None:
    """Build the weighted-average ensemble of the top-K leaderboard models.

    The step is best-effort: any failure (a member failed to retrain, no
    trained models, an invalid score) is logged as a WARNING and the run
    continues without the ensemble section — the ensemble is an
    experimental additional output and must never mask the winner result.

    Args:
        cfg: The resolved root config (``Config``); the
            ``general.ensemble`` section drives the size and the weight
            method.
        prepared: The prepared data and resolved settings. Without a
            reserved outer hold-out, ``X``/``y`` are both the comparison
            and the final-training data; with a hold-out, the members are
            evaluated on the train part for the winner comparison and
            refit on all rows for the ensemble artifact.
        ctx: The final phase context (the leaderboard snapshot, the
            terminal winner).

    Returns:
        tuple[EnsembleModel, JSONDict] | None: The built ensemble
            and its report section (without the artifact path — the
            caller saves the model and adds it), or ``None`` when the
            ensemble could not be built (the failure is logged).
    """
    ensemble_cfg = cfg.general.ensemble
    selection = _select_ensemble_members(cfg, prepared, ctx)
    if selection is None:
        return None

    # Retrain every member on 100% of the data (the shared finalist assembly
    # point; a member that fails to retrain is fatal for the ensemble — a
    # silently degraded ensemble is not allowed — and the whole step degrades
    # to "no ensemble" with a warning). With a reserved outer hold-out the
    # final predictors are refit on all rows, while a separate evaluation fit
    # on the train part supplies OOF vectors aligned to ``prepared.y`` for the
    # winner-vs-ensemble comparison (the winner trainer is also aligned to the
    # train part). Without a hold-out both roles share one fit.
    full_X, full_y, has_holdout = _full_training_data(prepared)
    if has_holdout:
        _LOG.info(
            "Ensemble: reserved outer hold-out detected; members are evaluated "
            "on the train part (%d rows) and refit on ALL data (%d rows) for "
            "the ensemble artifact.",
            len(prepared.X),
            len(full_X),
        )
    trained = _train_ensemble_members(
        cfg, prepared, ctx, selection, full_X, full_y, has_holdout
    )
    if trained is None:
        return None
    predictors, evaluation_predictors, scores = trained
    ensemble = _build_ensemble_model(prepared, selection, scores, predictors)
    if ensemble is None:
        return None
    try:
        comparison = _build_winner_comparison(
            prepared=prepared,
            selected=selection.selected,
            predictors=evaluation_predictors,
            weights=selection.weights,
            winner_algo=ctx.winner_algo,
            winner_trainer=ctx.pre_trained_trainer,
            n_repeats=selection.n_repeats,
            split_aggregation=cfg.general.split_aggregation,
        )
    except Exception as err:  # noqa: BLE001 — the comparison is best-effort
        _LOG.warning("The winner-vs-ensemble comparison could not be computed: %s", err)
        comparison = None
    section = ensemble.report_section(
        k_requested=ensemble_cfg.k,
        weight_method=ensemble_cfg.weight_method,
        comparison=comparison,
    )
    _LOG.info(
        "Ensemble built: %d member(s), weights %s",
        len(ensemble),
        {m.name: round(m.weight, 6) for m in ensemble.members},
    )
    return ensemble, section
