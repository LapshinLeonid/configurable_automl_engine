"""Tests for the object-based public tuner and trainer entry points."""

from __future__ import annotations

import inspect
import typing
import warnings

import numpy as np
import pytest

import configurable_automl_engine as caml
from configurable_automl_engine.hpo.request import HpoRequest
from configurable_automl_engine.trainer import ModelTrainer, TrainerSettings
from configurable_automl_engine.tuner import optimize
from tests.trainer_factory import make_trainer


def _xy(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 2.0 * X[:, 0] - X[:, 1] + 0.05 * rng.normal(size=n)
    return X, y


def test_new_public_names_are_exported() -> None:
    assert callable(caml.optimize)
    assert caml.optimize is optimize
    assert caml.HpoRequest is HpoRequest
    assert caml.TrainerSettings is TrainerSettings


def test_optimize_annotations_are_resolvable() -> None:
    """The lazy export is the real function, so its type hints resolve."""
    from configurable_automl_engine.hpo.types import OptimizeResult

    hints = typing.get_type_hints(caml.optimize)

    assert hints["return"] == OptimizeResult | None


def test_optimize_runs_from_request() -> None:
    X, y = _xy()
    request = HpoRequest(
        algo_name="ridge",
        validation_strategy="k_fold",
        n_folds=3,
        n_trials=2,
        random_state=0,
        fit_best_model=False,
    )

    result = optimize("ridge", X, y, request)

    assert result is not None
    assert result.model is None
    assert set(result.params) == {"alpha"}


def test_optimize_rejects_algorithm_mismatch() -> None:
    X, y = _xy()
    request = HpoRequest(algo_name="ridge", n_trials=1)

    with pytest.raises(ValueError, match="does not match request.algo_name"):
        optimize("random_forest", X, y, request)


def test_optimize_public_signature_has_no_legacy_alias() -> None:
    """``optimize`` accepts settings only through the request object.

    The public entry point has no ``**kwargs`` catch-all, so a removed alias
    is rejected with ``TypeError`` instead of being silently accepted.
    """
    parameters = inspect.signature(optimize).parameters
    assert "validation_strategy" not in parameters
    assert not any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )

    alias = "val" + "_method"
    X, y = _xy()
    request = HpoRequest(algo_name="ridge", n_trials=1)
    with pytest.raises(TypeError):
        optimize("ridge", X, y, request, **{alias: "k_fold"})


def test_optimize_canonical_strategy_does_not_warn() -> None:
    X, y = _xy()
    request = HpoRequest(
        algo_name="ridge",
        validation_strategy="k_fold",
        n_folds=3,
        n_trials=1,
        random_state=0,
        fit_best_model=False,
    )

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        optimize("ridge", X, y, request)

    assert not [
        warning
        for warning in recorded
        if issubclass(warning.category, DeprecationWarning)
    ]


def test_model_trainer_uses_the_given_settings_object() -> None:
    settings = make_trainer(
        algorithm="ridge", metric="r2", validation_strategy="k_fold"
    )

    trainer = ModelTrainer(settings)

    assert trainer.settings is settings
    assert trainer.algorithm == "ridge"
    assert trainer.validation_strategy == "k_fold"
    assert trainer.pipeline is None


def test_model_trainer_flat_call_is_impossible() -> None:
    """The flat ``ModelTrainer(...)`` keyword form no longer exists."""
    with pytest.raises(TypeError):
        ModelTrainer(algorithm="ridge")  # type: ignore[call-arg]
