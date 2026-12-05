"""Hyperparameter Optimisation Module: an engine for automated hyperparameter search.

A high-level wrapper around Optuna for automatic model configuration tuning
with support for dynamic search spaces, cross-validation and integrated
oversampling (see the ``optimize()`` docstring for the contract).

This module is the public facade: ``optimize()`` takes a prepared
``hpo.request.HpoRequest`` and delegates the run to
``hpo.runner.run_optimization``; the exceptions, ``OptimizeResult``, its
aggregated trial statistics ``TrialStats`` and the sentinel constants are
re-exported from ``hpo.types``. The implementation lives in the ``hpo``
package.
"""

from __future__ import annotations

from configurable_automl_engine.common.definitions import WORST_SCORE_THRESHOLD
from configurable_automl_engine.common.types import Frame, TargetInput

from .hpo.request import HpoRequest
from .hpo.runner import run_optimization
from .hpo.types import (
    HPO_WORST_SCORE,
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
]


# ═════════════════════ PUBLIC: optimize() ═════════════════════
def optimize(
    algo_name: str,
    X: Frame,
    y: TargetInput,
    request: HpoRequest,
) -> OptimizeResult | None:
    """Run a hyperparameter-optimisation phase from a prepared request.

    This is the single public entry point of the tuner. The complete settings
    of the run are collected into an
    :class:`~configurable_automl_engine.hpo.request.HpoRequest`, whose
    defaults are the canonical ones, so a request passed here is used as-is.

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
