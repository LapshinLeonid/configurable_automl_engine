"""
training_engine package
~~~~~~~~~~~~~~~~~~~~~~~
AutoML orchestrator and more.
"""

from __future__ import annotations

from typing import Protocol, cast

from configurable_automl_engine.common.types import TrainResult

from .training_run import TrainingRun

__all__ = ["TrainResult", "TrainingRun", "run_training", "train_best_model"]


class _TrainBestModel(Protocol):
    """The proxied component entry point."""

    def __call__(self, *args: object, **kwargs: object) -> TrainResult:
        """Train a model and return the result payload."""
        ...  # pragma: no cover - protocol definition


def train_best_model(*args: object, **kwargs: object) -> TrainResult:
    """Lazy proxy: import the component only when the function is actually called."""
    from .component import train_best_model as _tbm

    return cast(_TrainBestModel, _tbm)(*args, **kwargs)


class _RunTraining(Protocol):
    """The proxied ``run_training`` entry point."""

    def __call__(self, *args: object, **kwargs: object) -> TrainingRun:
        """Run training and return the caller-owned outcome."""
        ...  # pragma: no cover - protocol definition


def run_training(*args: object, **kwargs: object) -> TrainingRun:
    """Lazy proxy: import the component only when the function is actually called."""
    from .component import run_training as _rt

    return cast(_RunTraining, _rt)(*args, **kwargs)
