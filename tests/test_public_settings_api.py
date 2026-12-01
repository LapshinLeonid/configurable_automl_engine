"""Tests for the object-based public tuner and trainer entry points."""

from __future__ import annotations

import typing
import warnings

import numpy as np
import pytest

import configurable_automl_engine as caml
from configurable_automl_engine.common.errors import TrainingError
from configurable_automl_engine.hpo.request import HpoRequest
from configurable_automl_engine.trainer import ModelTrainer, TrainerSettings
from configurable_automl_engine.tuner import optimize, optimize_request


def _xy(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.05 * rng.normal(size=n)
    return X, y


def test_new_public_names_are_exported() -> None:
    assert callable(caml.optimize_request)
    assert caml.optimize_request is optimize_request
    assert caml.HpoRequest is HpoRequest
    assert caml.TrainerSettings is TrainerSettings
    assert ModelTrainer.from_settings.__self__ is ModelTrainer


def test_optimize_request_annotations_are_resolvable() -> None:
    """The lazy export is the real function, so its type hints resolve."""
    from configurable_automl_engine.hpo.types import OptimizeResult

    hints = typing.get_type_hints(caml.optimize_request)

    assert hints["return"] == OptimizeResult | None


def test_optimize_request_runs_from_request() -> None:
    X, y = _xy()
    request = HpoRequest(
        algo_name="ridge",
        validation_strategy="k_fold",
        n_folds=3,
        n_trials=2,
        random_state=0,
        fit_best_model=False,
    )

    result = optimize_request("ridge", X, y, request)

    assert result is not None
    assert result.model is None
    assert set(result.params) == {"alpha"}


def test_optimize_request_rejects_algorithm_mismatch() -> None:
    X, y = _xy()
    request = HpoRequest(algo_name="ridge", n_trials=1)

    with pytest.raises(ValueError, match="does not match request.algo_name"):
        optimize_request("random_forest", X, y, request)


def test_optimize_rejects_removed_val_method_alias() -> None:
    """The deprecated ``val_method`` alias is gone; only the canonical name works."""
    X, y = _xy()

    with pytest.raises(TypeError, match="val_method"):
        optimize(
            "ridge",
            X,
            y,
            val_method="k_fold",  # type: ignore[call-arg]
        )


def test_optimize_canonical_strategy_does_not_warn() -> None:
    X, y = _xy()

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        optimize(
            "ridge",
            X,
            y,
            validation_strategy="k_fold",
            n_folds=3,
            n_trials=1,
            random_state=0,
            fit_best_model=False,
        )

    assert not [
        warning
        for warning in recorded
        if issubclass(warning.category, DeprecationWarning)
    ]


def test_model_trainer_from_settings_uses_the_same_settings_object() -> None:
    trainer = ModelTrainer(
        algorithm="ridge", metric="r2", validation_strategy="k_fold"
    )

    restored = ModelTrainer.from_settings(trainer.settings)

    assert restored.settings is trainer.settings
    assert restored.algorithm == "ridge"
    assert restored.validation_strategy == "k_fold"
    assert restored.pipeline is None


def test_model_trainer_from_settings_rejects_plain_object() -> None:
    with pytest.raises(TrainingError, match="TrainerSettings"):
        ModelTrainer.from_settings(object())  # type: ignore[arg-type]
