"""Deterministic ``ExperimentResult`` fixtures for the Markdown golden files.

Each case exercises one report feature area (a bare result, the Sanity Gate,
the ensemble, the explanations, repeated splits and an aggregated audit).
The values, timestamps and identifiers are fixed, so ``MarkdownReporter``
produces the same document on every run. The golden files next to this
module (``golden/markdown/*.md``) pin the byte-for-byte rendering.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

from configurable_automl_engine.common.definitions import (
    MetricDirection,
    RunPhaseAction,
    RunStatus,
    RunStepStatus,
)
from configurable_automl_engine.experiment import AlgorithmRun, ExperimentResult

UTC = dt.UTC

#: A fixed run identifier: the metadata block prints it as-is.
RUN_ID = uuid.UUID("12345678-1234-5678-1234-567812345678")

#: A fixed start time; all other timestamps are offsets from it.
_START = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=UTC)


def _ts(seconds: float = 0.0) -> dt.datetime:
    """Return the fixed start time shifted by ``seconds``."""
    return _START + dt.timedelta(seconds=seconds)


def _run(algorithm: str, score: float, **overrides: Any) -> AlgorithmRun:
    """Build one completed record with the given display name and score."""
    values: dict[str, Any] = {
        "algorithm": algorithm,
        "phase_name": "search",
        "phase_action": RunPhaseAction.all_algorithms,
        "status": RunStepStatus.completed,
        "score_raw": -score,
        "score": score,
        "params": {"alpha": 0.1},
        "n_trials_requested": 10,
        "n_trials_evaluated": 10,
        "n_trials_completed": 9,
        "n_trials_pruned": 1,
        "n_trials_failed": 0,
        "duration_seconds": 12.5,
    }
    values.update(overrides)
    return AlgorithmRun(**values)


_RUNS = [
    _run("Ridge", 0.774),
    _run("Random Forest", 0.842, params={"n_estimators": 100}),
    _run(
        "XGBoost",
        0.831,
        params={"max_depth": 3},
        phase_name="refine",
        phase_action=RunPhaseAction.refine,
    ),
]


def _base_kwargs(**overrides: Any) -> dict[str, Any]:
    """Return the shared required fields of a completed experiment."""
    values: dict[str, Any] = {
        "run_id": RUN_ID,
        "label": "golden run",
        "engine_version": "0.0.0",
        "started_at": _ts(),
        "finished_at": _ts(90.0),
        "duration_seconds": 90.0,
        "status": RunStatus.completed,
        "config": {},
        "resolved_validation": "k_fold",
        "resolved_n_folds": 5,
        "resolved_test_size": 0.2,
        "random_state": 42,
        "metric_user": "rmse",
        "metric_sklearn": "neg_root_mean_squared_error",
        "metric_direction": MetricDirection.minimize,
        "runs": list(_RUNS),
        "winner": "Ridge",
        "winner_score": 0.774,
        "winner_params": {"alpha": 0.1},
        "holdout_score": 0.781,
        "bbc_score": 0.776,
        "oof_score": 0.768,
    }
    values.update(overrides)
    return values


def minimal_result() -> ExperimentResult:
    """A failed run with no records and no winner."""
    return ExperimentResult(
        run_id=RUN_ID,
        label=None,
        started_at=_ts(),
        finished_at=_ts(5.0),
        duration_seconds=5.0,
        status=RunStatus.failed,
        config={},
        resolved_validation="k_fold",
        resolved_n_folds=5,
        resolved_test_size=0.2,
        metric_user="rmse",
        metric_sklearn="neg_root_mean_squared_error",
        metric_direction=MetricDirection.minimize,
        error="training failed",
    )


def sanity_gate_result() -> ExperimentResult:
    """A repeated run with a representative-repeat Sanity Gate section."""
    return ExperimentResult(
        **_base_kwargs(
            config={"general": {"split_aggregation": "median"}},
            n_repeats=3,
            score_std=0.0067,
            oof_score_std=0.0102,
            sanity_gate={
                "gate": {
                    "strategy": "sanity_gate",
                    "n_repeats": 3,
                    "split_aggregation": "median",
                    "pool": ["Ridge", "Random Forest"],
                    "audit": {
                        "Ridge": {
                            "is_valid": True,
                            "reasons": [],
                            "soft_warnings": ["Circuit D warning"],
                            "diversity_ratio": 0.9,
                            "unique_ratio": 0.95,
                            "dead_features_count": 0,
                            "generalization_gap": 2.5,
                            "generalization_gap_infinite": False,
                            "n_repeats": 3,
                            "n_valid_repeats": 1,
                        }
                    },
                    "disqualified": {},
                    "fallback_used": False,
                    "winner_rmse_oof": 0.0802,
                    "winner_rmse_oof_std": 0.0102,
                    "overhead_seconds": 0.5,
                }
            },
        )
    )


def ensemble_result() -> ExperimentResult:
    """A run with the experimental ensemble section."""
    return ExperimentResult(
        **_base_kwargs(
            model_path="artifacts/model.pkl",
            ensemble={
                "strategy": "weighted_average",
                "weight_method": "inverse_rmse",
                "k_requested": 5,
                "k_used": 3,
                "members": [
                    {"rank": 1, "algorithm": "Ridge", "score": 0.774, "weight": 0.5},
                    {
                        "rank": 2,
                        "algorithm": "Random Forest",
                        "score": 0.842,
                        "weight": 0.3,
                    },
                    {"rank": 3, "algorithm": "XGBoost", "score": 0.831, "weight": 0.2},
                ],
                "comparison": {
                    "winner_rmse": 0.08,
                    "ensemble_rmse": 0.075,
                    "better": "ensemble",
                    "metric": "rmse",
                    "n_repeats": 3,
                    "n_repeats_used": 3,
                    "split_aggregation": "median",
                },
                "artifact_path": "artifacts/ensemble.pkl",
            }
        )
    )


def explanations_result() -> ExperimentResult:
    """A run with the stored explain() payload."""
    return ExperimentResult(
        **_base_kwargs(
            explanations={
                "method": "permutation",
                "importances": [
                    {"feature": "f1", "importance_mean": 0.25, "importance_std": 0.01},
                    {"feature": "f2", "importance_mean": -0.02},
                    {"feature": "f3", "importance_mean": 0.003},
                ],
                "baseline_score": 0.774,
                "metric_user": "rmse",
                "n_rows": 40,
                "n_features": 3,
                "data_semantics": "train",
            }
        )
    )


def repeated_result() -> ExperimentResult:
    """A repeated run without Sanity Gate or ensemble sections."""
    return ExperimentResult(
        **_base_kwargs(
            config={"general": {"split_aggregation": "mean"}},
            n_repeats=3,
            score_std=0.0067,
            oof_score_std=0.0102,
            additional_metrics={"mae": 0.05, "r2": 0.9},
        )
    )


def aggregated_audit_result() -> ExperimentResult:
    """A repeated run whose Sanity Gate audit recorded per-repeat aggregates."""
    return ExperimentResult(
        **_base_kwargs(
            config={"general": {"split_aggregation": "median"}},
            n_repeats=3,
            score_std=0.0067,
            oof_score_std=0.0102,
            sanity_gate={
                "gate": {
                    "strategy": "sanity_gate",
                    "n_repeats": 3,
                    "split_aggregation": "median",
                    "pool": ["Ridge"],
                    "audit": {
                        "Ridge": {
                            "is_valid": True,
                            "reasons": [],
                            "soft_warnings": [],
                            "diversity_ratio_median": 0.9,
                            "diversity_ratio_std": 0.02,
                            "unique_ratio_median": 0.95,
                            "unique_ratio_std": 0.0,
                            "dead_features_count": 0,
                            "generalization_gap_median": 2.5,
                            "generalization_gap_std": 0.4,
                            "generalization_gap_infinite": False,
                            "n_repeats": 3,
                            "n_valid_repeats": 3,
                        }
                    },
                    "disqualified": {},
                    "fallback_used": False,
                    "winner_rmse_oof": 0.0802,
                    "winner_rmse_oof_std": 0.0102,
                    "overhead_seconds": 0.5,
                }
            },
        )
    )


#: Golden case name → result builder. The order defines the report list.
CASES = {
    "minimal": minimal_result,
    "sanity_gate": sanity_gate_result,
    "ensemble": ensemble_result,
    "explanations": explanations_result,
    "repeated": repeated_result,
    "aggregated_audit": aggregated_audit_result,
}
