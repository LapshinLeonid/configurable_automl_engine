"""ModelSanityGate: module for auditing model degeneracy.

Protects the final winner selection of the AutoML engine from "degenerate"
models — constant/flat predictions, step functions, unused features and
overfit learners. The module is standalone: it depends only on numpy, pandas,
scikit-learn and the public contract, and knows nothing about the rest of the
engine.

The gate (:class:`ModelSanityGate`) holds the settings, runs the enabled
circuits (:mod:`.sanity_circuits` — the four circuits A–D, their thresholds,
NaN handling and determinism are described there), routes the circuit D
violations by ``generalization_gap_mode`` and logs the audit; the result
record is :class:`~.sanity_result.SanityCheckResult`.

``warn_only`` mode: the gate still computes every statistic and fills
``reasons`` with the would-be disqualifications, but ``is_valid`` is forced to
True and ``severity`` is capped at the "warning" level. NOTE: this is a
low-level diagnostic option of the audit object itself; the pipeline does NOT
use it — select steps with ``strategy: sanity_gate`` always apply the
disqualifications.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from automl_contracts.config.sanity_gate import GeneralizationGapMode

from configurable_automl_engine.common.types import Array, BoolArray, Frame, Predictor
from configurable_automl_engine.training_engine.sanity_circuits import (
    DeadFeatureSettings,
    check_dead_features,
    check_diversity,
    check_generalization_gap,
    check_generalization_gap_repeats,
    check_unique,
)
from configurable_automl_engine.training_engine.sanity_repeats import (
    check_diversity_repeats,
    check_unique_repeats,
)
from configurable_automl_engine.training_engine.sanity_result import (
    Circuit,
    SanityCheckResult,
    _compute_severity,
    _validate_check_inputs,
    _validate_repeat_vectors,
)

logger = logging.getLogger(__name__)

__all__ = [
    "Circuit",
    "DeadFeatureThresholds",
    "DiversityThresholds",
    "GeneralizationGapMode",
    "GeneralizationGapSettings",
    "ModelSanityGate",
    "PermutationSettings",
    "SanityCheckResult",
]


@dataclass
class _CircuitsOutcome:
    """Metrics and messages collected by ``ModelSanityGate._run_circuits``."""

    diversity_ratio: float = float("nan")
    unique_ratio: float = float("nan")
    dead_features_count: int = 0
    generalization_gap: float = float("nan")
    n_repeats: int = 1
    n_valid_repeats: int = 1
    reasons: list[str] = field(default_factory=list)
    reason_circuits: list[Circuit | None] = field(default_factory=list)
    soft_warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DiversityThresholds:
    """Circuit A/B thresholds of the sanity gate.

    Attributes:
        min_prediction_diversity: Circuit A threshold — ``Var(y_pred_oof) /
            Var(y)`` (default 0.15, soft). Applied only in the non-adaptive
            mode.
        adaptive_diversity: Adaptive mode of circuit A relative to the
            constant model (default True).
        min_unique_count: Absolute lower bound for nunique (circuit B).
        min_unique_ratio: Lower bound for the share of unique predictions,
            in (0, 1].
    """

    min_prediction_diversity: float = 0.15
    adaptive_diversity: bool = True
    min_unique_count: int = 5
    min_unique_ratio: float = 0.05

    def __post_init__(self) -> None:
        if not 0 < self.min_prediction_diversity <= 1:
            raise ValueError("min_prediction_diversity must be in (0, 1]")
        if self.min_unique_count < 1:
            raise ValueError("min_unique_count must be >= 1")
        if not 0 < self.min_unique_ratio <= 1:
            raise ValueError("min_unique_ratio must be in (0, 1]")


@dataclass(frozen=True)
class DeadFeatureThresholds:
    """Circuit C thresholds of the sanity gate.

    Attributes:
        max_dead_feature_ratio: Dead-feature share threshold (circuit C);
            above it — a soft signal, and combined with a circuit A failure
            (when ``dead_features_require_low_diversity``) — a
            disqualification.
        dead_features_require_low_diversity: Allow the combined
            disqualification "many dead features AND low diversity".
        zero_coef_tolerance: Coefficients with ``abs(coef) <=`` this value
            count as zero (linear path of circuit C).
    """

    max_dead_feature_ratio: float = 0.4
    dead_features_require_low_diversity: bool = True
    zero_coef_tolerance: float = 1e-12

    def __post_init__(self) -> None:
        if not 0 <= self.max_dead_feature_ratio <= 1:
            raise ValueError("max_dead_feature_ratio must be in [0, 1]")
        if self.zero_coef_tolerance < 0:
            raise ValueError("zero_coef_tolerance must be >= 0")


@dataclass(frozen=True)
class GeneralizationGapSettings:
    """Circuit D settings of the sanity gate.

    Attributes:
        max_generalization_gap: Circuit D threshold — ``RMSE_oof /
            RMSE_full`` (default 1.5, ``>= 1``).
        generalization_gap_mode: Circuit D routing of a gap violation:
            ``"warn"`` (default) — ``soft_warnings``; ``"reject"`` — a reason
            and disqualification.
    """

    max_generalization_gap: float = 1.5
    generalization_gap_mode: GeneralizationGapMode = "warn"

    def __post_init__(self) -> None:
        if self.max_generalization_gap < 1:
            raise ValueError("max_generalization_gap must be >= 1")
        if self.generalization_gap_mode not in ("warn", "reject"):
            raise ValueError(
                "generalization_gap_mode must be 'warn' or 'reject'; "
                f"got {self.generalization_gap_mode!r}"
            )


@dataclass(frozen=True)
class PermutationSettings:
    """The permutation-sensitivity settings of circuit C.

    Attributes:
        check_permutation_sensitivity: Enable the permutation sensitivity
            audit of circuit C for nonlinear models (cost control).
        permutation_max_rows: Row subsampling cap for the permutation path.
        permutation_max_features: Cap on checked columns in the permutation
            path.
        permutation_repeats: Shuffle repeats per column.
        permutation_seed: Fixed seed for permutation determinism.
        permutation_tolerance: Relative "deadness" threshold of a feature in
            the permutation path.
    """

    check_permutation_sensitivity: bool = True
    permutation_max_rows: int = 5000
    permutation_max_features: int = 100
    permutation_repeats: int = 3
    permutation_seed: int = 42
    permutation_tolerance: float = 1e-3

    def __post_init__(self) -> None:
        if self.permutation_repeats < 1:
            raise ValueError("permutation_repeats must be >= 1")
        if self.permutation_max_rows < 1:
            raise ValueError("permutation_max_rows must be >= 1")
        if self.permutation_max_features < 1:
            raise ValueError("permutation_max_features must be >= 1")
        if self.permutation_tolerance < 0:
            raise ValueError("permutation_tolerance must be >= 0")


class ModelSanityGate:
    """Audit a model for degeneracy through four optional circuits.

        Standalone auditor: it depends only on numpy, pandas and scikit-learn and
        knows nothing about the rest of the engine. Each circuit is optional and
        disabled with a ``check_*`` flag. Errors and NaN are treated as a failure
        of the corresponding circuit with a clear reason (except partial NaN in
        predictions — such pairs are masked, as in ``metrics.oof_rmse``). Default
        thresholds are deliberately soft, so honest models on noisy/wide data are
        not disqualified.

        Attributes:
            min_prediction_diversity: Circuit A threshold — ``Var(y_pred_oof) /
                Var(y)`` (default 0.15, soft). Applied only in the
                non-adaptive mode.
            adaptive_diversity: Adaptive mode of circuit A relative to the
                constant model (default True): fails only for a zero
                prediction spread (the absolute threshold is not applied) and
                for models worse than the constant prediction (``R²_oof < 0``);
                ``min_prediction_diversity`` is ignored.
            min_unique_count: Absolute lower bound for nunique (circuit B).
            min_unique_ratio: Lower bound for the share of unique predictions,
                in (0, 1]. Applied as ``min_unique_ratio * N`` capped by the
                number of distinct target values ``nunique(y)`` (at the
                rounding granularity applied to predictions); the final
                threshold never exceeds that ceiling — a perfect model always
                reaches it.
            max_dead_feature_ratio: Dead-feature share threshold (circuit C);
                above it — a soft signal, and combined with a circuit A failure
                (when ``dead_features_require_low_diversity``) — a disqualification.
            dead_features_require_low_diversity: Allow the combined
                disqualification "many dead features AND low diversity".
            zero_coef_tolerance: Coefficients with ``abs(coef) <=`` this value
                count as zero (linear path of circuit C).
            max_generalization_gap: Circuit D threshold — ``RMSE_oof / RMSE_full``
                (default 1.5).
    generalization_gap_mode: Circuit D routing of a gap violation: ``"warn"``
                (default) — ``soft_warnings``, no
                disqualification (including an infinite gap);
                ``"reject"`` — a reason and disqualification. Contract
                violations and non-computability stay reasons in both modes.
            check_permutation_sensitivity: Enable the permutation sensitivity
                audit of circuit C for nonlinear models (cost control).
            permutation_max_rows: Row subsampling cap for the permutation path.
            permutation_max_features: Cap on checked columns in the permutation
                path.
            permutation_repeats: Shuffle repeats per column.
            permutation_seed: Fixed seed for permutation determinism.
            permutation_tolerance: Relative "deadness" threshold of a feature in
                the permutation path.
            check_diversity: Enable circuit A.
            check_unique: Enable circuit B.
            check_dead_features: Enable circuit C.
            check_generalization_gap: Enable circuit D.
            warn_only: Mode without the right to disqualify (statistics are
                computed, ``is_valid`` is always True).
    """

    def __init__(
        self,
        *,
        diversity: DiversityThresholds | None = None,
        dead_features: DeadFeatureThresholds | None = None,
        generalization_gap: GeneralizationGapSettings | None = None,
        permutation: PermutationSettings | None = None,
        check_diversity: bool = True,
        check_unique: bool = True,
        check_dead_features: bool = True,
        check_generalization_gap: bool = True,
        warn_only: bool = False,
    ) -> None:
        """Initialize the gate with grouped thresholds and circuit flags.

        The thresholds are grouped by circuit into frozen dataclasses, each
        validating its own fields on construction.

        Args:
            diversity: Circuit A/B thresholds (see
                :class:`DiversityThresholds`).
            dead_features: Circuit C thresholds (see
                :class:`DeadFeatureThresholds`).
            generalization_gap: Circuit D settings (see
                :class:`GeneralizationGapSettings`).
            permutation: The permutation-sensitivity settings of circuit C
                (see :class:`PermutationSettings`).
            check_diversity: Enable circuit A.
            check_unique: Enable circuit B.
            check_dead_features: Enable circuit C.
            check_generalization_gap: Enable circuit D.
            warn_only: Mode without the right to disqualify (statistics are
                computed, ``is_valid`` is always True).

        Raises:
            ValueError: for invalid thresholds or parameter combinations.
        """
        if diversity is None:
            diversity = DiversityThresholds()
        if dead_features is None:
            dead_features = DeadFeatureThresholds()
        if generalization_gap is None:
            generalization_gap = GeneralizationGapSettings()
        if permutation is None:
            permutation = PermutationSettings()

        self.min_prediction_diversity = diversity.min_prediction_diversity
        self.adaptive_diversity = diversity.adaptive_diversity
        self.min_unique_count = diversity.min_unique_count
        self.min_unique_ratio = diversity.min_unique_ratio
        self.max_dead_feature_ratio = dead_features.max_dead_feature_ratio
        self.dead_features_require_low_diversity = (
            dead_features.dead_features_require_low_diversity
        )
        self.zero_coef_tolerance = dead_features.zero_coef_tolerance
        self.max_generalization_gap = generalization_gap.max_generalization_gap
        self.generalization_gap_mode = generalization_gap.generalization_gap_mode
        self.check_permutation_sensitivity = permutation.check_permutation_sensitivity
        self.permutation_max_rows = permutation.permutation_max_rows
        self.permutation_max_features = permutation.permutation_max_features
        self.permutation_repeats = permutation.permutation_repeats
        self.permutation_seed = permutation.permutation_seed
        self.permutation_tolerance = permutation.permutation_tolerance
        self.check_diversity = check_diversity
        self.check_unique = check_unique
        self.check_dead_features = check_dead_features
        self.check_generalization_gap = check_generalization_gap
        self.warn_only = warn_only

    # ──────────────────────────────────────────────────────────────────────── #
    #  Public API
    # ──────────────────────────────────────────────────────────────────────── #
    def check(
        self,
        *,
        y: object,
        y_pred_oof: object,
        y_pred_full: object | None = None,
        X: Frame | None = None,
        model: Predictor | None = None,
        candidate_name: str | None = None,
        y_pred_oof_by_repeat: Sequence[object] | None = None,
    ) -> SanityCheckResult:
        """Run the model through every enabled audit circuit.

        Args:
            y: the true target (1-D; may contain NaN — pairs are masked).
            y_pred_oof: OOF predictions aligned with ``y`` by rows (NaN for
                uncovered rows is masked). With repeated validation this is
                the representative repeat's vector; circuits A/B use
                ``y_pred_oof_by_repeat`` when it is provided.
            y_pred_full: full-fit predictions on the same rows (needed by
                circuit D); None with circuit D enabled → fail with a reason.
            X: feature matrix in the form accepted by ``model.predict`` (needed
                by the permutation path of circuit C for nonlinear models).
            model: the fitted model (needed by circuit C); pipelines are
                unwrapped to the final estimator.
            candidate_name: Name of the audited candidate. When provided, every
                audit log line is prefixed with it, so a warning (e.g. about
                dead features) is unambiguously attributed to a candidate.
            y_pred_oof_by_repeat: The OOF vector of every repeat of the
                multi-split validation (aligned to ``y``). When more than one
                vector is passed, circuits A/B are computed per repeat and
                aggregated by the median, and circuit D uses the median of the
                per-repeat ``RMSE_oof / RMSE_full`` ratios. ``None`` or a
                single vector follows the single-split path.

        Returns:
            SanityCheckResult: the full audit result (``n_valid_repeats``
            states how many valid vectors were aggregated; ``n_repeats``
            mirrors it because a direct gate caller knows no trainer total).

        Raises:
            ValueError: when the input contract is violated (None arguments,
                length mismatch between y/y_pred_oof/X or between ``y`` and a
                repeat vector).
        """
        y_arr, oof_arr = _validate_check_inputs(y, y_pred_oof, X)
        repeat_vectors = _validate_repeat_vectors(y_arr, y_pred_oof_by_repeat)
        outcome = self._run_circuits(
            y_arr=y_arr,
            oof_arr=oof_arr,
            repeat_vectors=repeat_vectors,
            y_pred_full=y_pred_full,
            X=X,
            model=model,
        )
        reasons, soft_warnings = outcome.reasons, outcome.soft_warnings

        is_valid = not reasons
        if self.warn_only:
            is_valid = True
        severity = _compute_severity(reasons, soft_warnings, self.warn_only)

        # Candidate attribution: when a candidate name is supplied, every audit
        # log line is prefixed with it so that soft warnings (e.g. about dead
        # features) are unambiguously tied to the candidate they concern.
        prefix = f"{candidate_name}: " if candidate_name else ""
        self._log_audit(prefix, reasons, soft_warnings, is_valid)

        return SanityCheckResult(
            is_valid=is_valid,
            reasons=reasons,
            reason_circuits=tuple(outcome.reason_circuits),
            soft_warnings=soft_warnings,
            diversity_ratio=outcome.diversity_ratio,
            unique_ratio=outcome.unique_ratio,
            dead_features_count=outcome.dead_features_count,
            generalization_gap=outcome.generalization_gap,
            severity=severity,
            n_repeats=outcome.n_repeats,
            n_valid_repeats=outcome.n_valid_repeats,
        )

    def _run_circuits(
        self,
        *,
        y_arr: Array,
        oof_arr: Array,
        repeat_vectors: list[Array] | None,
        y_pred_full: object | None,
        X: Frame | None,
        model: Predictor | None,
    ) -> _CircuitsOutcome:
        """Run every enabled circuit and collect the metrics and messages.

        With more than one repeat vector circuits A/B are evaluated per repeat
        and aggregated by the median, while circuit D reports the median
        per-repeat gap ratio. A single repeat follows the single-vector path.
        """
        outcome = _CircuitsOutcome()
        reasons, soft_warnings = outcome.reasons, outcome.soft_warnings
        reason_circuits = outcome.reason_circuits
        diversity_failed = False

        n_repeats = len(repeat_vectors) if repeat_vectors else 1
        outcome.n_repeats = n_repeats
        outcome.n_valid_repeats = n_repeats
        # With exactly one valid repeat the single-split circuits must audit
        # that repeat, not the representative vector (which may belong to an
        # invalidated repeat).
        single_oof = repeat_vectors[0] if repeat_vectors else oof_arr
        valid_pairs = np.isfinite(y_arr) & np.isfinite(single_oof)

        if self.check_diversity:
            (
                outcome.diversity_ratio,
                d_reasons,
                d_warnings,
            ) = self._run_diversity(y_arr, single_oof, valid_pairs, repeat_vectors)
            reasons.extend(d_reasons)
            reason_circuits.extend([Circuit.A] * len(d_reasons))
            soft_warnings.extend(d_warnings)
            diversity_failed = bool(d_reasons)

        if self.check_unique:
            outcome.unique_ratio, u_reasons, u_warnings = self._run_unique(
                y_arr, single_oof, valid_pairs, repeat_vectors
            )
            reasons.extend(u_reasons)
            reason_circuits.extend([Circuit.B] * len(u_reasons))
            soft_warnings.extend(u_warnings)

        if self.check_dead_features:
            (
                outcome.dead_features_count,
                c_reasons,
                c_warnings,
            ) = self._run_dead_features(model, X, y_arr, diversity_failed)
            reasons.extend(c_reasons)
            reason_circuits.extend([Circuit.C] * len(c_reasons))
            soft_warnings.extend(c_warnings)

        if self.check_generalization_gap:
            (
                outcome.generalization_gap,
                g_reasons,
                g_soft_warnings,
            ) = self._run_generalization_gap(
                y_arr, single_oof, repeat_vectors, y_pred_full
            )
            reasons.extend(g_reasons)
            reason_circuits.extend([Circuit.D] * len(g_reasons))
            soft_warnings.extend(g_soft_warnings)
        return outcome

    def _run_diversity(
        self,
        y_arr: Array,
        single_oof: Array,
        valid_pairs: BoolArray,
        repeat_vectors: list[Array] | None,
    ) -> tuple[float, list[str], list[str]]:
        """Run circuit A on the repeat vectors or the single-vector path."""
        if repeat_vectors is not None and len(repeat_vectors) > 1:
            return check_diversity_repeats(
                y_arr,
                repeat_vectors,
                adaptive=self.adaptive_diversity,
                min_prediction_diversity=self.min_prediction_diversity,
            )
        return check_diversity(
            y_arr,
            single_oof,
            valid_pairs,
            adaptive=self.adaptive_diversity,
            min_prediction_diversity=self.min_prediction_diversity,
        )

    def _run_unique(
        self,
        y_arr: Array,
        single_oof: Array,
        valid_pairs: BoolArray,
        repeat_vectors: list[Array] | None,
    ) -> tuple[float, list[str], list[str]]:
        """Run circuit B on the repeat vectors or the single-vector path."""
        if repeat_vectors is not None and len(repeat_vectors) > 1:
            return check_unique_repeats(
                y_arr,
                repeat_vectors,
                min_unique_count=self.min_unique_count,
                min_unique_ratio=self.min_unique_ratio,
            )
        return check_unique(
            y_arr,
            single_oof,
            valid_pairs,
            min_unique_count=self.min_unique_count,
            min_unique_ratio=self.min_unique_ratio,
        )

    def _run_dead_features(
        self,
        model: Predictor | None,
        X: Frame | None,
        y_arr: Array,
        diversity_failed: bool,
    ) -> tuple[int, list[str], list[str]]:
        """Run circuit C with the gate settings."""
        return check_dead_features(
            model=model,
            X=X,
            y=y_arr,
            diversity_failed=diversity_failed,
            settings=self._dead_feature_settings(),
        )

    def _run_generalization_gap(
        self,
        y_arr: Array,
        single_oof: Array,
        repeat_vectors: list[Array] | None,
        y_pred_full: object | None,
    ) -> tuple[float, list[str], list[str]]:
        """Run circuit D and route its warnings by the configured mode.

        In ``warn`` mode a violation is a soft warning; in ``reject`` mode it
        becomes a reason. Contract violations and non-computability are always
        reasons. In the repeated path the target-leakage signal stays
        informational (a single repeat must not override the median decision).
        """
        if repeat_vectors is not None and len(repeat_vectors) > 1:
            gap, g_reasons, g_warnings = check_generalization_gap_repeats(
                y_arr,
                repeat_vectors,
                y_pred_full,
                max_generalization_gap=self.max_generalization_gap,
            )
        else:
            gap, g_reasons, g_warnings = check_generalization_gap(
                y_arr,
                single_oof,
                y_pred_full,
                max_generalization_gap=self.max_generalization_gap,
            )
        if self.generalization_gap_mode != "reject":
            return gap, g_reasons, g_warnings
        if repeat_vectors is not None and len(repeat_vectors) > 1:
            rejected = [
                warning
                for warning in g_warnings
                if "possible target leakage" not in warning
            ]
            soft = [
                warning
                for warning in g_warnings
                if "possible target leakage" in warning
            ]
            return gap, g_reasons + rejected, soft
        return gap, g_reasons + g_warnings, []

    def _dead_feature_settings(self) -> DeadFeatureSettings:
        """The circuit-C settings of this gate (read at check time)."""
        return DeadFeatureSettings(
            check_diversity=self.check_diversity,
            check_permutation_sensitivity=self.check_permutation_sensitivity,
            zero_coef_tolerance=self.zero_coef_tolerance,
            max_dead_feature_ratio=self.max_dead_feature_ratio,
            dead_features_require_low_diversity=(
                self.dead_features_require_low_diversity
            ),
            permutation_max_rows=self.permutation_max_rows,
            permutation_max_features=self.permutation_max_features,
            permutation_repeats=self.permutation_repeats,
            permutation_seed=self.permutation_seed,
            permutation_tolerance=self.permutation_tolerance,
        )

    def _log_audit(
        self,
        prefix: str,
        reasons: list[str],
        soft_warnings: list[str],
        is_valid: bool,
    ) -> None:
        """Log the audit reasons and soft warnings.

        Args:
            prefix: the candidate prefix of every line (may be empty).
            reasons: disqualification reasons.
            soft_warnings: soft signals.
            is_valid: the audit verdict.
        """
        if reasons:
            logger.info(
                "%sSanity gate%s: %d reason(s): %s",
                prefix,
                " (warn_only)" if self.warn_only else "",
                len(reasons),
                reasons,
            )
        if not soft_warnings:
            return
        # Soft warnings (dead features in linear models, "false-dead"
        # features on correlation, circuit D violations in the warn mode)
        # are logged at DEBUG/INFO level — they do not disqualify on
        # their own and must never be raised to WARNING. A deliberate
        # exception: a suspected target leakage (RMSE_oof ≈ 0) is logged at
        # the WARNING level in the warn mode and in the repeated reject path
        # (where it stays informational) — a silent disqualification would
        # swap the winner and hide the leak, so a noticeable signal is needed.
        logger.info(
            "%sSanity gate: %s with %d soft warning(s) (non-disqualifying signals)",
            prefix,
            "valid" if is_valid else "disqualified",
            len(soft_warnings),
        )
        for warning in soft_warnings:
            if "possible target leakage" in warning:
                logger.warning("%sSanity gate soft warning: %s", prefix, warning)
            else:
                logger.debug("%sSanity gate soft warning: %s", prefix, warning)
