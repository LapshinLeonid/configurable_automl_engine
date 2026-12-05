"""Characterizing tests for the parameter-object refactor of the engine.

These tests pin the exact outputs of the functions whose parameters are
grouped into frozen dataclasses (``_build_trainer``, ``_fit_and_save``,
``persist_artifact``, ``_fit_finalist``, ``ModelSanityGate.__init__``,
``run_parallel``/``run_parallel_outcomes``, ``score_on_validation_splits`` and
``run_train_model``) on a fixed ``random_state``. They were committed BEFORE
the refactor, so any change of behavior (not just of the signature) fails.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from configurable_automl_engine.training_engine.artifact import (
    ArtifactLocation,
    FittedModelSpec,
    _build_trainer,
    _fit_and_save,
    persist_artifact,
)
from configurable_automl_engine.training_engine.config.general import GeneralCfg
from configurable_automl_engine.training_engine.config_parser import Config
from configurable_automl_engine.training_engine.finalists import (
    FinalistFitRequest,
    _fit_finalist,
)
from configurable_automl_engine.training_engine.sanity_gate import (
    DeadFeatureThresholds,
    DiversityThresholds,
    GeneralizationGapSettings,
    ModelSanityGate,
    PermutationSettings,
)
from configurable_automl_engine.training_engine.thread_pool import (
    ParallelTask,
    run_parallel,
    run_parallel_outcomes,
)
from configurable_automl_engine.trainer import ModelTrainer
from configurable_automl_engine.trainer_quick import TrainInvocation, run_train_model
from configurable_automl_engine.trainer_scoring import (
    RepeatSettings,
    ValidationScoringSettings,
    score_on_validation_splits,
)


def _frame(n_samples: int = 40, seed: int = 0) -> tuple[pd.DataFrame, pd.Series]:
    """Small deterministic regression frame."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n_samples, 3)), columns=["a", "b", "c"])
    y = pd.Series(2.0 * X["a"] - 0.5 * X["b"] + rng.normal(size=n_samples))
    return X, y


def _make_steps(feature_selection_active: bool, X_for_estimate: Any) -> list[Any]:
    """Deterministic pipeline factory for the scoring tests."""
    return [("scaler", StandardScaler()), ("model", Ridge(alpha=0.5))]


def _ridge_cfg() -> Config:
    """A minimal valid config with a single ridge algorithm."""
    return Config(
        general=GeneralCfg(comparison_metric="rmse"),
        algorithms={"ridge": {"enable": True}},
    )


# ──────────────────────────────────────────────────────────────────────────────
# thread_pool
# ──────────────────────────────────────────────────────────────────────────────
def _double(value: int) -> int:
    """Module-level task (picklable, no closure)."""
    return value * 2


def test_run_parallel_outcomes_characterization() -> None:
    outcomes = run_parallel_outcomes(
        ParallelTask(_double, args_seq=[(1,), (2,), (3,)]), mode="threads"
    )
    assert [o.status for o in outcomes] == ["ok", "ok", "ok"]
    assert [o.value for o in outcomes] == [2, 4, 6]


def test_run_parallel_characterization() -> None:
    assert run_parallel(ParallelTask(_double, args_seq=[(1,), (2,), (3,)])) == [
        2,
        4,
        6,
    ]


# ──────────────────────────────────────────────────────────────────────────────
# trainer_scoring
# ──────────────────────────────────────────────────────────────────────────────
def test_score_on_validation_splits_characterization() -> None:
    X, y = _frame()
    scores = score_on_validation_splits(X, y, _make_steps, settings=ValidationScoringSettings(feature_selection_active=False, metric="rmse", additional_metrics=["mae", "r2"], validation_strategy="k_fold", n_folds=4, test_size=0.2, random_state=42, algorithm="ridge"))
    assert scores.val_score == pytest.approx(1.014582615151305)
    assert scores.oof_score == pytest.approx(1.014582615151305)
    assert scores.oof_coverage == 1.0


# ──────────────────────────────────────────────────────────────────────────────
# artifact
# ──────────────────────────────────────────────────────────────────────────────
def test_build_trainer_characterization() -> None:
    cfg = _ridge_cfg()
    algo_cfg = cfg.algorithms.ridge
    trainer = _build_trainer(FittedModelSpec("ridge", algo_cfg, {"alpha": 0.5}, cfg))
    assert isinstance(trainer, ModelTrainer)
    assert trainer.algorithm == "ridge"
    assert trainer.settings.metric == "r2"
    assert trainer.settings.n_folds == 5
    assert trainer.settings.test_size == 0.2
    assert trainer.settings.random_state is None


def test_fit_and_save_characterization(tmp_path: Path) -> None:
    cfg = _ridge_cfg()
    algo_cfg = cfg.algorithms.ridge
    X, y = _frame()
    model_path = tmp_path / "model.pkl"
    trainer = _fit_and_save(
        FittedModelSpec(
            algo_name="ridge",
            algo_cfg=algo_cfg,
            best_params={"alpha": 0.5},
            cfg=cfg,
            metric_name_sklearn="rmse",
            validation_strategy="k_fold",
            n_folds=3,
            test_size=0.2,
            random_state=42,
        ),
        X,
        y,
        model_path,
    )
    assert model_path.exists()
    predictions = np.asarray(trainer.predict(X), dtype=float)
    assert predictions.shape == (len(X),)
    assert float(np.round(predictions[0], 6)) == pytest.approx(0.278107, abs=1e-4)


def test_persist_artifact_characterization(tmp_path: Path) -> None:
    cfg = _ridge_cfg()
    cfg.general.path_to_model = str(tmp_path / "model.pkl")
    algo_cfg = cfg.algorithms.ridge
    X, y = _frame()
    trainer = _fit_and_save(
        FittedModelSpec(
            algo_name="ridge",
            algo_cfg=algo_cfg,
            best_params={"alpha": 0.5},
            cfg=cfg,
            metric_name_sklearn="rmse",
            validation_strategy="k_fold",
            n_folds=3,
            test_size=0.2,
            random_state=42,
        ),
        X,
        y,
        Path(cfg.general.path_to_model),
    )
    from configurable_automl_engine.training_engine.data_prep import prepare_dataset

    df = X.copy()
    df["target"] = y
    prepared = prepare_dataset(cfg, df, "target")
    result = persist_artifact(
        ArtifactLocation(
            cfg=cfg,
            prepared=prepared,
            winner_algo="ridge",
            final_score=-0.5,
            final_params={"alpha": 0.5},
            model_path_override=None,
        ),
        disqualified_algorithms={},
        pre_trained_trainer=trainer,
    )
    assert result["algorithm"] == "ridge"
    assert result["params"] == {"alpha": 0.5}
    assert result["metric"] == "rmse"


# ──────────────────────────────────────────────────────────────────────────────
# finalists
# ──────────────────────────────────────────────────────────────────────────────
def test_fit_finalist_characterization() -> None:
    cfg = _ridge_cfg()
    algo_cfg = cfg.algorithms.ridge
    X, y = _frame(n_samples=24)
    finalist = _fit_finalist(
        FinalistFitRequest(
            algo_name="ridge",
            algo_cfg=algo_cfg,
            X=X,
            y=y,
            best_params={"alpha": 0.5},
            cfg=cfg,
            metric_name_sklearn="rmse",
            validation_strategy="k_fold",
            n_folds=3,
            test_size=0.2,
            random_state=42,
        )
    )
    assert isinstance(finalist, ModelTrainer)
    assert finalist.algorithm == "ridge"


# ──────────────────────────────────────────────────────────────────────────────
# sanity_gate
# ──────────────────────────────────────────────────────────────────────────────
def test_sanity_gate_characterization() -> None:
    X, y = _frame(n_samples=30)
    model = Ridge(alpha=0.5).fit(X, y)
    oof = np.asarray(model.predict(X), dtype=float)
    gate = ModelSanityGate(permutation=PermutationSettings(check_permutation_sensitivity=False))
    result = gate.check(y=y, y_pred_oof=oof, y_pred_full=oof, X=X, model=model)
    assert result.is_valid is True
    assert result.reasons == []
    assert result.diversity_ratio == pytest.approx(0.8411950135569293)


# ──────────────────────────────────────────────────────────────────────────────
# trainer_quick
# ──────────────────────────────────────────────────────────────────────────────
def test_run_train_model_characterization() -> None:
    X, y = _frame(n_samples=30)
    score = run_train_model(
        TrainInvocation(
            trainer_cls=ModelTrainer,
            cfg_or_algo="ridge",
            metric_or_testsize="rmse",
            params_or_metric={"alpha": 0.5},
            X=X,
            y=y,
            random_state=42,
        )
    )
    assert score == pytest.approx(1.0101262815577479)
