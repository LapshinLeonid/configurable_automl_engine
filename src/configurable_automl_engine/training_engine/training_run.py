"""The explicit, caller-owned result of one training run.

``TrainingRun`` bundles the outcome of ``run_training``: the dict summary
(``TrainResult``), the full instrumented ``ExperimentResult`` (per-algorithm
records, the winner, its params, timings, the resolved settings) and the
orchestration error, if the run failed. The object is returned to the caller,
so a concurrent or sequential run of another experiment never leaks into it.
"""

from __future__ import annotations

from dataclasses import dataclass

from configurable_automl_engine.common.types import TrainResult
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["TrainingRun"]


@dataclass(frozen=True)
class TrainingRun:
    """The outcome of a single ``run_training`` call.

    Attributes:
        summary: The dict result of a completed run (the ``TrainResult`` the
            functional API returns), or ``None`` when the orchestration
            failed.
        experiment: The assembled ``ExperimentResult`` of the run; a failed
            run carries ``status: "failed"`` and the error message.
        error: The orchestration error of a failed run, or ``None`` on
            success.
    """

    summary: TrainResult | None
    experiment: ExperimentResult
    error: BaseException | None
