"""Ensemble: weighted averaging of the top-K leaderboard models.

The module is the pure, engine-independent core of the experimental
ensembling feature:

* :func:`select_top_k` reuses the documented select-step top-K semantics
  (the best ``k`` candidates of the ranking, ties by configuration order)
  over user-semantic scores — a new selection mechanism is NOT invented;
* :func:`compute_weights` converts validation scores into ensemble
  weights, respecting the metric direction in user semantics
  (``minimize`` for RMSE/MAE — smaller is better, ``maximize`` for R² —
  larger is better); every score must pass the winner-score invariant
  (finite and above the worst-score sentinel threshold), so invalid or
  sentinel-class scores are rejected before they can poison the weights;
* :class:`EnsembleModel` averages the predictions of the top-K members
  with the computed weights, saves/loads itself through
  ``common.artifact_container`` (a single self-contained file with a
  header that records the payload digest, verified before deserialization)
  and renders the JSON-safe report section consumed by
  ``ExperimentResult.ensemble``;
* :func:`winner_vs_ensemble_comparison` is the pure OOF comparison used by
  the training-engine step: the aggregated RMSE of the weighted ensemble
  and of the winner on the SAME repeats (one RMSE per repeat on the common
  finite rows, combined by ``general.split_aggregation``).

Documented contract and limitations:

* regression only today: the members must predict continuous targets;
  classification support stays future work (the engine's model factory
  is regression-only as well);
* members trained on the SAME target (the engine trains every member on
  the full training data) share the prediction scale, so plain weighted
  averaging is well-defined; predictions on different scales are NOT
  normalized here — that is a documented limitation, and per-member
  standardization is left as a future extension;
* simple stacking (a meta-model on out-of-fold predictions, the raw
  material ``OptimizeResult.oof_predictions`` /
  ``PhaseContext.oof_pool`` already exists in the engine with
  ``collect_oof=True``) is explicitly OUT of the MVP scope and left as a
  future extension of this module;
* the model holds live references to the member predictors (one fitted
  pipeline per member): keeping K members in memory simultaneously is
  the documented memory cost of ensembling;
* a missing predictor for a selected member is an error (``ValueError``):
  a silently degraded ensemble would report numbers it cannot produce.

Error hierarchy: :class:`EnsembleModelError` is the module's base error
for its own usage failures (an invalid metric direction, a foreign or
unsupported artifact on load); the data-validation errors stay
``ValueError`` so the engine callers can keep catching them.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from configurable_automl_engine.common.artifact_container import (
    KIND_ENSEMBLE,
    ArtifactContainerError,
    load_container,
    write_container,
)
from configurable_automl_engine.common.casts import as_float
from configurable_automl_engine.common.definitions import (
    WORST_SCORE_THRESHOLD,
    MetricDirection,
    SerializationFormat,
)
from configurable_automl_engine.common.metrics import user_direction
from configurable_automl_engine.common.types import (
    Array,
    Frame,
    JSONDict,
    Predictor,
)
from configurable_automl_engine.validation import aggregate_split_scores

__all__ = [
    "ENSEMBLE_ARTIFACT_KEY",
    "ENSEMBLE_ARTIFACT_VERSION",
    "EnsembleMember",
    "EnsembleModel",
    "EnsembleModelError",
    "compute_weights",
    "resolve_metric_direction",
    "select_top_k",
    "validate_ensemble_score",
    "winner_vs_ensemble_comparison",
]

_LOG = logging.getLogger(__name__)

#: The marker key of a serialized ensemble artifact: loading a file that
#: does not carry it raises a clear error instead of returning garbage.
ENSEMBLE_ARTIFACT_KEY = "__ensemble_model__"

#: The payload schema version of the serialized ensemble artifact.
ENSEMBLE_ARTIFACT_VERSION = 1

#: The weight floor of the inverse transformation: a perfect error score
#: (``0.0``) would make ``1/score`` infinite; the score is floored at
#: this epsilon so the weight stays finite and the normalization keeps
#: the relative ordering of the members.
_MIN_SCORE_EPS = 1e-12


class EnsembleModelError(Exception):
    """Base error of the ensemble module.

    The module raises this base class for its own usage errors (an
    invalid metric direction, a foreign artifact on load, ...);
    ``ValueError`` keeps the data-validation errors (an invalid member
    score, weights, predictors) that the engine callers catch.
    """


def validate_ensemble_score(score: object) -> float:
    """Validate one member score and return it as a plain ``float``.

    The same invariant the engine applies to winner scores
    (``is_valid_winner_score``): the value must be a real number, finite,
    and strictly above the worst-score sentinel threshold
    (``WORST_SCORE_THRESHOLD``). ``None``, strings, booleans, non-finite
    values and the sentinel class signal the absence of a real metric and
    must never reach the ensemble weights.

    Args:
        score: The raw score value to validate.

    Returns:
        float: The validated score as a plain ``float``.

    Raises:
        ValueError: The score is not a real number, is non-finite, or
            falls into the worst-score sentinel class.
    """
    if isinstance(score, bool) or not isinstance(
        score, (int, float, np.integer, np.floating)
    ):
        # ValueError (not TypeError): the value flows through the weight /
        # top-K validators, where a ValueError surfaces as a clear
        # "invalid member score" message instead of an unrelated
        # "error converting" text.
        raise ValueError(
            f"Ensemble member score must be a real number, got "
            f"{type(score).__name__}: {score!r}"
        )
    value = as_float(score)
    if not math.isfinite(value):
        raise ValueError(f"Ensemble member score must be finite, got {value!r}")
    if value <= WORST_SCORE_THRESHOLD:
        raise ValueError(
            f"Ensemble member score {value!r} falls into the worst-score "
            f"sentinel class (<= {WORST_SCORE_THRESHOLD!r}) and must never "
            "reach the ensemble weights"
        )
    return value


def _normalize(raw: Mapping[str, float]) -> dict[str, float]:
    """Normalize a positive weight mapping so the weights sum to 1."""
    total = sum(raw.values())
    return {name: weight / total for name, weight in raw.items()}


def resolve_metric_direction(direction: MetricDirection | str) -> MetricDirection:
    """Resolve a metric-direction argument: an enum value, or a metric name.

    The single, public direction-resolution helper of the ensemble
    components (the experiment core and the training-engine step both
    consume it, so the semantics cannot drift between the two copies).
    A plain string is accepted in two forms: the direction value itself
    (``"minimize"`` / ``"maximize"``) or the user-facing metric name
    (``"rmse"``, ``"r2"``, ...), resolved through
    ``common.metrics.user_direction`` — so the engine can pass
    ``prepared.metric_user`` without a pre-resolution step.

    Args:
        direction: A ``MetricDirection`` or a plain string (a direction
            value or a user-facing metric name).

    Returns:
        MetricDirection: The resolved direction.

    Raises:
        ValueError: The string is neither a direction value nor a
            resolvable metric name.
    """
    if isinstance(direction, MetricDirection):
        return direction
    text = str(direction).strip().lower()
    if text == MetricDirection.minimize.value:
        return MetricDirection.minimize
    if text == MetricDirection.maximize.value:
        return MetricDirection.maximize
    try:
        return MetricDirection(user_direction(text))
    except ValueError:
        raise EnsembleModelError(
            f"Invalid ensemble metric direction {direction!r}: expected "
            "'minimize'/'maximize' or a resolvable metric name"
        ) from None


def _resolve_direction(direction: MetricDirection | str) -> MetricDirection:
    """Alias of :func:`resolve_metric_direction`."""
    return resolve_metric_direction(direction)


def compute_weights(
    scores: Mapping[str, float],
    direction: MetricDirection | str,
    *,
    method: str = "score_weighted",
) -> dict[str, float]:
    """Convert member validation scores into normalized ensemble weights.

    The conversion respects the metric direction in user semantics:

    * ``minimize`` (RMSE, MAE and every other error metric): the score is
      a natural positive error value, so smaller is better and the weight
      is inversely proportional to the score (``1 / max(score, eps)``);
    * ``maximize`` (R² and similar): larger is better and the weight is
      proportional to the score (negative scores are clipped to zero —
      a negative R² member must not get a negative weight). When every
      clipped score is zero (all members worse than the mean predictor),
      the weights fall back to uniform with a warning: a zero-weight
      ensemble is meaningless.

    The ``"equal"`` method ignores the scores (they are still validated)
    and assigns the uniform weight — the baseline the score-weighted
    variant must beat.

    Args:
        scores: The member scores in user semantics, "name → score".
            Every score must pass :func:`validate_ensemble_score`.
        direction: The metric direction in user semantics (``minimize``
            or ``maximize``; a plain string is accepted).
        method: The conversion method: ``"score_weighted"`` (default,
            direction-aware) or ``"equal"``.

    Returns:
        dict[str, float]: The normalized weights, "name → weight"; the
            weights are positive and sum to 1.

    Raises:
        ValueError: A score is invalid, the method is unknown, the score
            mapping is empty, or (``maximize``) every score is
            non-positive.
    """
    if not scores:
        raise ValueError("Ensemble weights require at least one member score")
    if method not in ("score_weighted", "equal"):
        raise ValueError(
            f"Unknown ensemble weight method {method!r}: "
            "expected 'score_weighted' or 'equal'"
        )
    validated = {name: validate_ensemble_score(score) for name, score in scores.items()}
    if method == "equal":
        uniform = 1.0 / len(validated)
        return dict.fromkeys(validated, uniform)
    resolved = _resolve_direction(direction)
    if resolved is MetricDirection.minimize:
        # Inverse weighting on the natural error values: the best (smallest)
        # score gets the largest weight. abs() guards against a negative
        # error value (never expected in user semantics), the epsilon floor
        # keeps a perfect 0.0 score finite.
        return _normalize(
            {
                name: 1.0 / max(abs(value), _MIN_SCORE_EPS)
                for name, value in validated.items()
            }
        )
    proportional = {name: max(value, 0.0) for name, value in validated.items()}
    if all(weight <= 0.0 for weight in proportional.values()):
        warnings.warn(
            "All ensemble member scores are non-positive for the 'maximize' "
            f"metric; falling back to uniform weights (scores: {validated})",
            RuntimeWarning,
            stacklevel=2,
        )
        return _normalize(dict.fromkeys(validated, 1.0))
    return _normalize(proportional)


def select_top_k(
    scores: Mapping[str, float],
    k: int,
    direction: MetricDirection | str,
) -> list[str]:
    """Select the top-K members by score (the select-step top-K semantics).

    Reuses the documented ``output: top_k`` selection semantics over
    user-semantic scores: the candidates are ranked by their score in the
    metric direction (``minimize`` — ascending: the smallest error first;
    ``maximize`` — descending: the largest score first) and the first
    ``k`` names are returned in rank order. Ties keep the mapping
    insertion order (the configuration order of the algorithms — the same
    deterministic tie-break as ``select_winner`` and the leaderboard).

    When ``k`` exceeds the number of available candidates, ``min(k, n)``
    candidates are used and a ``RuntimeWarning`` is emitted (the caller
    sees the effective size both in the warning and in the returned list
    length).

    Args:
        scores: The candidate scores in user semantics, "name → score".
            Every score must pass :func:`validate_ensemble_score`.
        k: The requested ensemble size (≥ 1).
        direction: The metric direction in user semantics.

    Returns:
        list[str]: The selected member names in rank order (best first),
            ``min(k, n)`` of them.

    Raises:
        ValueError: The score mapping is empty, ``k`` is not a positive
            integer, or a score is invalid.
    """
    if not scores:
        raise ValueError("Top-K selection requires at least one candidate score")
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"Ensemble size k must be a positive integer, got {k!r}")
    validated = {name: validate_ensemble_score(score) for name, score in scores.items()}
    n = len(validated)
    if k > n:
        warnings.warn(
            f"Ensemble size k={k} exceeds the number of available "
            f"candidates ({n}); using min(k, n) = {n} member(s)",
            RuntimeWarning,
            stacklevel=2,
        )
    resolved = _resolve_direction(direction)
    reverse = resolved is MetricDirection.maximize
    # sorted() is stable: equal scores keep the mapping insertion order
    # (the configuration order — the documented deterministic tie-break).
    ranked = sorted(validated, key=lambda name: validated[name], reverse=reverse)
    return ranked[: min(k, n)]


def _finite_vector(value: object) -> NDArray[np.float64] | None:
    """Convert an OOF prediction vector to a flat float array (or ``None``)."""
    if value is None:
        return None
    try:
        return np.asarray(cast(ArrayLike, value), dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return None


def _finite_or_none(value: float) -> float | None:
    """Return a JSON-safe value: the float itself or ``None`` when non-finite."""
    return float(value) if math.isfinite(value) else None


def _comparison_repeat_rmse(
    *,
    y: Array,
    names: list[str],
    normalized_weights: Mapping[str, float],
    repeat_predictions: Mapping[str, object],
    winner_vector: object,
) -> tuple[float, float] | None:
    """One repeat's ensemble and winner RMSE on the same finite rows.

    Returns ``(nan, nan)`` when the repeat covers no common finite row;
    ``None`` signals a structural problem (a missing member or a shape
    mismatch) that makes the whole comparison unavailable.
    """
    if any(name not in repeat_predictions for name in names):
        return None
    member_vectors: list[NDArray[np.float64]] = []
    for name in names:
        vector = _finite_vector(repeat_predictions[name])
        if vector is None or vector.shape != y.shape:
            return None
        member_vectors.append(vector)
    winner_array = _finite_vector(winner_vector)
    if winner_array is None or winner_array.shape != y.shape:
        return None

    # The same rows for both estimates: a row without a finite true value,
    # without every member prediction or without the winner prediction
    # cannot contribute to either RMSE (the OOF vectors may leave the train
    # part / failed folds uncovered).
    mask = np.isfinite(y)
    for vector in member_vectors:
        mask &= np.isfinite(vector)
    mask &= np.isfinite(winner_array)
    if not np.any(mask):
        return float("nan"), float("nan")
    y_valid = y[mask]
    ensemble_prediction: NDArray[np.float64] = np.zeros_like(y_valid, dtype=float)
    for name, vector in zip(names, member_vectors, strict=True):
        ensemble_prediction += normalized_weights[name] * vector[mask]
    ensemble_rmse = float(np.sqrt(np.mean((y_valid - ensemble_prediction) ** 2)))
    winner_rmse = float(np.sqrt(np.mean((y_valid - winner_array[mask]) ** 2)))
    return ensemble_rmse, winner_rmse


def _normalized_ensemble_weights(
    weights: Mapping[str, float],
) -> tuple[list[str], dict[str, float]] | None:
    """Validate and normalize the member weights, or return ``None``."""
    names = list(weights)
    try:
        weight_values = [float(weights[name]) for name in names]
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(value) or value <= 0.0 for value in weight_values):
        return None
    total_weight = sum(weight_values)
    if not math.isfinite(total_weight) or total_weight <= 0.0:
        return None
    normalized = {
        name: weight / total_weight
        for name, weight in zip(names, weight_values, strict=True)
    }
    return names, normalized


def _comparison_repeat_scores(
    *,
    y: Array,
    names: list[str],
    normalized: Mapping[str, float],
    member_predictions_by_repeat: Sequence[Mapping[str, object]],
    winner_predictions_by_repeat: Sequence[object],
) -> tuple[list[float], list[float]] | None:
    """Compute the per-repeat ensemble and winner RMSE lists."""
    ensemble_repeat_rmse: list[float] = []
    winner_repeat_rmse: list[float] = []
    for repeat_index, repeat_predictions in enumerate(member_predictions_by_repeat):
        repeat_scores = _comparison_repeat_rmse(
            y=y,
            names=names,
            normalized_weights=normalized,
            repeat_predictions=repeat_predictions,
            winner_vector=winner_predictions_by_repeat[repeat_index],
        )
        if repeat_scores is None:
            return None
        ensemble_repeat_rmse.append(repeat_scores[0])
        winner_repeat_rmse.append(repeat_scores[1])
    return ensemble_repeat_rmse, winner_repeat_rmse


def _comparison_verdict(winner_rmse: float, ensemble_rmse: float) -> str:
    """Return the comparison verdict from the two aggregated RMSE values."""
    if winner_rmse < ensemble_rmse:
        return "winner"
    if ensemble_rmse < winner_rmse:
        return "ensemble"
    return "tie"


def _count_used_repeats(
    ensemble_repeat_rmse: Sequence[float],
    winner_repeat_rmse: Sequence[float],
) -> int:
    """Count the repeats whose pair of RMSE values is finite."""
    return sum(
        1
        for ensemble_value, winner_value in zip(
            ensemble_repeat_rmse, winner_repeat_rmse, strict=True
        )
        if math.isfinite(ensemble_value) and math.isfinite(winner_value)
    )


def winner_vs_ensemble_comparison(
    *,
    y_true: object,
    member_predictions_by_repeat: Sequence[Mapping[str, object]],
    winner_predictions_by_repeat: Sequence[object],
    weights: Mapping[str, float],
    winner_algorithm: str,
    split_aggregation: str = "median",
) -> JSONDict | None:
    """Compare the weighted ensemble against the winner on identical OOF rows.

    The comparison is a pure function of the OOF prediction vectors: every
    repeat ``r`` contributes one RMSE for the weighted-average ensemble
    prediction and one for the winner prediction, computed on the SAME rows
    (the common finite mask of the true target, every member vector and the
    winner vector). The per-repeat values are then combined with
    ``split_aggregation`` (``general.split_aggregation``).

    The function never invents a comparison: a missing repeat, a member
    without an OOF vector, a shape mismatch or an aggregate without a finite
    repeat returns ``None``. The caller treats that as "comparison not
    available" (the ensemble itself is still reported).

    The payload reports ``n_repeats`` (the number of input repeats) and
    ``n_repeats_used`` (the repeats that produced a finite RMSE and actually
    entered the aggregate); ``better`` is ``"winner"``, ``"ensemble"`` or
    ``"tie"``, and ``winner_better`` is true only for a strictly smaller
    winner RMSE (a tie is reported by ``better`` alone).

    Args:
        y_true: The true target vector aligned with the OOF prediction rows.
        member_predictions_by_repeat: One mapping per repeat
            ("member name → OOF prediction vector").
        winner_predictions_by_repeat: The winner's OOF prediction vector per
            repeat (same repeats and row order as the members).
        weights: The member weights (positive; normalized internally).
        winner_algorithm: The reported winner name.
        split_aggregation: ``'median'`` or ``'mean'`` — how the per-repeat
            RMSE values are combined.

    Returns:
        JSONDict | None: The JSON-safe comparison payload, or ``None``
            when the comparison cannot be computed. The payload carries the
            metric name, the input/used repeat counts, the aggregation
            policy, the winner name, both aggregated RMSE values, their
            delta, the verdict, and the per-repeat RMSE lists (``None`` for
            a repeat without a finite estimate).
    """
    if not member_predictions_by_repeat or not weights:
        return None
    if len(winner_predictions_by_repeat) != len(member_predictions_by_repeat):
        return None
    normalized_members = _normalized_ensemble_weights(weights)
    if normalized_members is None:
        return None
    names, normalized = normalized_members

    y = _finite_vector(y_true)
    if y is None:
        return None

    repeat_scores = _comparison_repeat_scores(
        y=y,
        names=names,
        normalized=normalized,
        member_predictions_by_repeat=member_predictions_by_repeat,
        winner_predictions_by_repeat=winner_predictions_by_repeat,
    )
    if repeat_scores is None:
        return None
    ensemble_repeat_rmse, winner_repeat_rmse = repeat_scores

    ensemble_rmse = float(
        aggregate_split_scores(ensemble_repeat_rmse, split_aggregation)
    )
    winner_rmse = float(aggregate_split_scores(winner_repeat_rmse, split_aggregation))
    if not math.isfinite(ensemble_rmse) or not math.isfinite(winner_rmse):
        return None
    return {
        "metric": "rmse",
        "n_repeats": len(member_predictions_by_repeat),
        "n_repeats_used": _count_used_repeats(ensemble_repeat_rmse, winner_repeat_rmse),
        "split_aggregation": split_aggregation,
        "winner_algorithm": winner_algorithm,
        "winner_rmse": winner_rmse,
        "ensemble_rmse": ensemble_rmse,
        "delta_rmse": ensemble_rmse - winner_rmse,
        "better": _comparison_verdict(winner_rmse, ensemble_rmse),
        "winner_better": winner_rmse < ensemble_rmse,
        "winner_repeat_rmse": [_finite_or_none(value) for value in winner_repeat_rmse],
        "ensemble_repeat_rmse": [
            _finite_or_none(value) for value in ensemble_repeat_rmse
        ],
    }


@dataclass(frozen=True)
class EnsembleMember:
    """One member of an ensemble.

    Attributes:
        name: The member's algorithm name (as configured in ``algorithms``).
        score: The member's validation score in user semantics (positive
            RMSE/MAE, plain R²).
        weight: The member's normalized weight (positive; the weights of
            all members sum to 1).
        rank: The member's 1-based rank in the top-K selection.
    """

    name: str
    score: float
    weight: float
    rank: int


class EnsembleModel:
    """A weighted-average ensemble of the top-K trained models.

    The model holds the live member predictors (any object exposing a
    sklearn-style ``predict(X)`` — in the engine, a fitted
    ``ModelTrainer``) and averages their predictions with the member
    weights: ``prediction = Σᵢ weightᵢ · predictᵢ(X)``. ``K = 1`` is the
    valid boundary case: the ensemble with a single member of weight 1
    predicts exactly like that member.

    Args:
        metric_user: The user-facing comparison metric name the member
            scores are expressed in.
        metric_direction: The metric direction in user semantics
            (``minimize`` for errors, ``maximize`` for score metrics).
        members: The ensemble members in rank order (best first); the
            weights must be positive and are normalized to sum to 1.
        predictors: The fitted member models, "member name → predictor".
            Every member must have a predictor: a missing one is an error,
            not a silent degradation.

    Raises:
        ValueError: No members, a non-positive/non-finite weight, or a
            member without a predictor.
    """

    def __init__(
        self,
        *,
        metric_user: str,
        metric_direction: MetricDirection | str,
        members: Sequence[EnsembleMember],
        predictors: Mapping[str, Predictor],
    ) -> None:
        if not members:
            raise ValueError(
                "An ensemble requires at least one member "
                "(K=1 — the single-model boundary case — is valid)"
            )
        names = [member.name for member in members]
        if len(set(names)) != len(names):
            raise ValueError(f"Ensemble member names must be unique, got {names}")
        # Per-member weight validation BEFORE the sum check: the sum is
        # insensitive to the sign structure (weights like [2.0, -1.0] sum
        # to 1.0), so a negative or non-finite member weight could slip
        # into the members, the report section and the serialized
        # artifact unnoticed.
        bad = [
            (member.name, member.weight)
            for member in members
            if not math.isfinite(member.weight) or member.weight <= 0.0
        ]
        if bad:
            raise ValueError(
                f"Ensemble member weights must be positive and finite, got {bad}"
            )
        total = sum(member.weight for member in members)
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(
                f"Ensemble member weights must be positive and finite (sum={total!r})"
            )
        missing = [member.name for member in members if member.name not in predictors]
        if missing:
            raise ValueError(
                "No trained model for ensemble member(s) "
                f"{missing}: a failed member cannot be silently dropped "
                "from the ensemble — build the ensemble from members with "
                "available trained models"
            )
        self.metric_user = metric_user
        self.metric_direction = _resolve_direction(metric_direction)
        # Normalized weights: the caller may pass unnormalized positive
        # weights; the stored members always sum to 1.
        self.members: tuple[EnsembleMember, ...] = tuple(
            EnsembleMember(
                name=member.name,
                score=member.score,
                weight=member.weight / total,
                rank=idx,
            )
            for idx, member in enumerate(members, start=1)
        )
        # Live fitted predictors of the members (the documented memory
        # cost: K models are held simultaneously).
        self.predictors: dict[str, Predictor] = dict(predictors)

    def __len__(self) -> int:
        """The number of members (the effective ensemble size ``K``)."""
        return len(self.members)

    def predict(self, X: Frame) -> Array:
        """Predict with the weighted average of the member predictions.

        Args:
            X: The feature frame every member predictor accepts (the raw
                input schema — each member applies its own preprocessing).

        Returns:
            np.ndarray: The weighted-average prediction vector, shape
                ``(n_rows,)``.

        Raises:
            ValueError: The members produced differently shaped
                predictions for the same input.
        """
        result: NDArray[np.float64] | None = None
        for member in self.members:
            pred = np.asarray(
                self.predictors[member.name].predict(X), dtype=float
            ).reshape(-1)
            if result is None:
                result = member.weight * pred
            elif result.shape != pred.shape:
                raise ValueError(
                    "Ensemble members produced differently shaped predictions "
                    f"for the same input: expected {result.shape[0]} rows, "
                    f"member '{member.name}' produced {pred.shape[0]}"
                )
            else:
                result = result + member.weight * pred
        if result is None:
            raise ValueError("The ensemble has no members to predict with.")
        return result

    # ─────────────────────── report & persistence ─────────────────────── #

    def report_section(
        self,
        *,
        artifact_path: str | Path | None = None,
        k_requested: int | None = None,
        weight_method: str | None = None,
        comparison: Mapping[str, object] | None = None,
    ) -> JSONDict:
        """Build the JSON-safe report section of the ensemble.

        The section is the value of ``ExperimentResult.ensemble``: the
        reporters render it, the JSON reporter serializes it as is, and
        the facade reads ``artifact_path`` from it to reload the model.

        Args:
            artifact_path: The path the ensemble artifact was saved to
                (``None`` when the ensemble was not persisted).
            k_requested: The requested ensemble size (``None`` when the
                caller did not track it; the effective size is
                ``len(self.members)``).
            weight_method: The weight conversion method used
                (``"score_weighted"`` / ``"equal"``).
            comparison: The optional winner-vs-ensemble comparison payload
                (aggregated RMSE on identical repeats, see
                :func:`winner_vs_ensemble_comparison`); ``None`` — the
                comparison is not available for this run.

        Returns:
            JSONDict: The JSON-serializable report section.
        """
        section: JSONDict = {
            "enabled": True,
            "strategy": "weighted_average",
            "weight_method": weight_method,
            "k_requested": k_requested,
            "k_used": len(self.members),
            "metric_user": self.metric_user,
            "metric_direction": self.metric_direction.value,
            "members": [
                {
                    "rank": member.rank,
                    "algorithm": member.name,
                    "score": member.score,
                    "weight": member.weight,
                }
                for member in self.members
            ],
        }
        if artifact_path is not None:
            section["artifact_path"] = str(artifact_path)
        if comparison is not None:
            section["comparison"] = dict(comparison)
        return section

    def save(
        self,
        path: str | Path,
        fmt: SerializationFormat = SerializationFormat.pickle,
        hmac_key: bytes | None = None,
    ) -> Path:
        """Serialize the ensemble (members + weights + live predictors).

        The payload is a single self-contained artifact container written
        through ``common.artifact_container.write_container``: the member
        records (weights, scores, ranks), the metric semantics and the fitted
        predictors travel together, so :meth:`load` restores a fully
        functional model without the training configuration. The file is
        written atomically and carries its own header with the payload digest.
        With a signing key (``hmac_key`` or ``AUTOML_ARTIFACT_HMAC_KEY``) the
        header also carries an HMAC-SHA256 tag.

        Args:
            path: The artifact path (the extension is a convention; the
                header records the actual serialization format).
            fmt: The serialization format (pickle by default; the engine
                passes ``general.serialization_format``).
            hmac_key: The HMAC-SHA256 signing key, or ``None`` to use
                ``AUTOML_ARTIFACT_HMAC_KEY`` (and to write an unsigned
                artifact when that is unset).

        Returns:
            Path: The path the artifact was written to.
        """
        payload = {
            ENSEMBLE_ARTIFACT_KEY: True,
            "version": ENSEMBLE_ARTIFACT_VERSION,
            "metric_user": self.metric_user,
            "metric_direction": self.metric_direction.value,
            "members": [
                {
                    "name": member.name,
                    "score": member.score,
                    "weight": member.weight,
                    "rank": member.rank,
                }
                for member in self.members
            ],
            "predictors": dict(self.predictors),
        }
        resolved_path = Path(path)
        write_container(
            payload,
            resolved_path,
            fmt=fmt,
            kind=KIND_ENSEMBLE,
            artifact_format_version=ENSEMBLE_ARTIFACT_VERSION,
            hmac_key=hmac_key,
        )
        return resolved_path

    @classmethod
    def load(cls, path: str | Path, hmac_key: bytes | None = None) -> EnsembleModel:
        """Load a serialized ensemble (the :meth:`save` inverse).

        The container signature and header are read first: the payload kind
        and artifact format version are checked, a WARNING is logged on an
        engine / scikit-learn ``major.minor`` mismatch, and the payload
        digest is verified before the payload is deserialized. The
        serialization format is recorded in the header, so it is not guessed.
        A signing key (``hmac_key`` or ``AUTOML_ARTIFACT_HMAC_KEY``) requires
        a signed artifact and verifies its HMAC tag; a signed artifact loaded
        without a key is refused.

        Args:
            path: The artifact path.
            hmac_key: The HMAC-SHA256 signing key, or ``None`` to use
                ``AUTOML_ARTIFACT_HMAC_KEY``.

        Returns:
            EnsembleModel: The restored ensemble.

        Raises:
            FileNotFoundError: The artifact file does not exist.
            EnsembleModelError: The file is not a valid ensemble artifact
                container (the signature or header is missing or malformed,
                the kind or version is unexpected, the payload marker is
                missing), or its payload digest does not match the header.
        """
        resolved_path = Path(path)
        try:
            payload = load_container(
                resolved_path,
                expected_kind=KIND_ENSEMBLE,
                expected_format_version=ENSEMBLE_ARTIFACT_VERSION,
                hmac_key=hmac_key,
            )
        except FileNotFoundError:
            raise
        except ArtifactContainerError as err:
            raise EnsembleModelError(
                f"{resolved_path} is not an ensemble artifact: {err}"
            ) from err
        if not isinstance(payload, dict) or ENSEMBLE_ARTIFACT_KEY not in payload:
            raise EnsembleModelError(
                f"{resolved_path} is not an ensemble artifact: the "
                f"payload does not carry the {ENSEMBLE_ARTIFACT_KEY!r} "
                "marker (was it saved by EnsembleModel.save?)"
            )
        version = payload.get("version")
        if version != ENSEMBLE_ARTIFACT_VERSION:
            raise EnsembleModelError(
                f"Unsupported ensemble artifact version {version!r} "
                f"in {resolved_path} (expected {ENSEMBLE_ARTIFACT_VERSION})"
            )
        members = [
            EnsembleMember(
                name=member["name"],
                score=member["score"],
                weight=member["weight"],
                rank=member["rank"],
            )
            for member in payload["members"]
        ]
        return cls(
            metric_user=payload["metric_user"],
            metric_direction=MetricDirection(payload["metric_direction"]),
            members=members,
            predictors=payload["predictors"],
        )
