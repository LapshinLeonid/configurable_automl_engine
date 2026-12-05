"""The functional training API: the body of ``train_model``.

Holds :func:`run_train_model`, the logic of the ``train_model`` facade
(``trainer.train_model`` keeps the documented signature and passes
``ModelTrainer`` in). The module must not import ``trainer``: the facade is
re-exported from there, and ``trainer`` imports this module.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from configurable_automl_engine.common.casts import as_float
from configurable_automl_engine.common.errors import TrainingError
from configurable_automl_engine.common.log_setup import setup_logging
from configurable_automl_engine.common.metrics import is_error_metric
from configurable_automl_engine.common.types import (
    Frame,
    FrameInput,
    Params,
    ParamsInput,
    Target,
    TargetInput,
)
from configurable_automl_engine.feature_selection import FeatureSelectionCfg
from configurable_automl_engine.trainer_params import (
    TrainerConfig,
    build_trainer_settings,
)
from configurable_automl_engine.trainer_state import TrainerSettings


class _Trainer(Protocol):
    """Minimal fitted-trainer interface used by the facade."""

    @property
    def val_score(self) -> float | None:
        """The validation score of the fitted trainer."""
        ...  # pragma: no cover - protocol definition

    @property
    def validation_strategy(self) -> str:
        """The resolved validation strategy of the fitted trainer."""
        ...  # pragma: no cover - protocol definition

    def fit(self, X: FrameInput, y: TargetInput | str) -> object:
        """Fit the trainer on ``X`` and ``y``."""
        ...  # pragma: no cover - protocol definition


class _TrainerFactory(Protocol):
    """Constructor interface of the trainer class used by the facade."""

    def __call__(self, settings: TrainerSettings) -> _Trainer:
        """Build a trainer from validated settings."""
        ...  # pragma: no cover - protocol definition


def _facade_trainer_settings(
    *,
    algorithm: str,
    hyperparams: Params,
    metric: str,
    random_state: int | None,
    data_oversampling: bool,
    data_oversampling_multiplier: float,
    data_oversampling_algorithm: str,
    feature_selection_cfg: FeatureSelectionCfg | ParamsInput | None,
    feature_selection_active: bool | None,
) -> TrainerSettings:
    """Validate the facade's arguments into the trainer settings."""
    return build_trainer_settings(
        TrainerConfig(
            algorithm=algorithm,
            hyperparams=hyperparams,
            metric=metric,
            random_state=random_state,
            data_oversampling=data_oversampling,
            data_oversampling_multiplier=data_oversampling_multiplier,
            data_oversampling_algorithm=data_oversampling_algorithm,
            feature_selection_cfg=feature_selection_cfg,
            feature_selection_active=feature_selection_active,
        )
    )


def _log_training_finished(
    *,
    enable_logging: bool,
    log_path: str | Path | None,
    algo_key: str,
    metric: str,
    val_score: float,
    trainer: _Trainer,
) -> None:
    """Write the "Training finished" message when logging is enabled.

    ``setup_logging`` attaches a file handler only once per process: when one
    is already registered, the first path wins and this argument does not
    re-route existing output (see the docstring of ``run_train_model``).
    """
    if not enable_logging:
        return
    if log_path is not None:
        setup_logging(logfile=Path(log_path))
    logger = logging.getLogger(__name__)
    # Metric type follows the user-facing representation: errors (RMSE/MAE,
    # including neg_ metrics whose value is inverted back) are labeled as
    # "Error (Natural)", while score metrics (R² and similar) are labeled
    # as "Score".
    metric_type = "Error (Natural)" if is_error_metric(metric) else "Score"
    logger.info(
        f"Training finished: Algorithm={algo_key}, "
        f"Metric={metric.upper()} ({metric_type}), "
        f"Value={val_score:.4f} "
        f"(validation={trainer.validation_strategy})"
    )


@dataclass(frozen=True, slots=True)
class TrainInvocation:
    """The full input of the ``train_model`` facade.

    Groups the facade arguments so that :func:`run_train_model` takes a
    single object; ``trainer.train_model`` keeps the documented positional
    signature and builds this object.

    Attributes:
        trainer_cls: The trainer class to instantiate (``ModelTrainer``).
        cfg_or_algo: Configuration dict or algorithm name.
        metric_or_testsize: Metric or test sample size.
        params_or_metric: Hyperparameters or metric name.
        X: Feature matrix.
        y: Target variable vector.
        enable_logging: Flag enabling logging.
        random_state: Random seed.
        log_path: Path to the log file (see :func:`run_train_model`).
        feature_selection_cfg: Feature selection configuration.
        feature_selection_active: Explicit feature-selection flag.
    """

    trainer_cls: _TrainerFactory
    cfg_or_algo: ParamsInput | str
    metric_or_testsize: str | float
    params_or_metric: ParamsInput | str
    X: FrameInput | None = None
    y: TargetInput | str | None = None
    enable_logging: bool = False
    random_state: int | None = 42
    log_path: str | Path | None = None
    feature_selection_cfg: FeatureSelectionCfg | ParamsInput | None = None
    feature_selection_active: bool | None = None


@dataclass(frozen=True, slots=True)
class _ResolvedInvocation:
    """The facade arguments after the config-dict/simple-API resolution."""

    algo: str
    metric: str
    hyperparams: Params
    random_state: int | None
    enable_logging: bool
    log_path: str | Path | None
    data_os: bool
    data_os_multiplier: float
    data_os_algorithm: str
    feature_selection_cfg: FeatureSelectionCfg | ParamsInput | None
    feature_selection_active: bool | None


def _resolve_config_invocation(
    cfg: Params, invocation: TrainInvocation
) -> _ResolvedInvocation:
    """Resolve the "config dict" branch of the facade arguments.

    Config keys take precedence over the explicit arguments; a key present
    with the value ``None`` is treated as "value not set" and falls back to
    the explicit argument (see :class:`TrainInvocation`).
    """
    log_path = invocation.log_path
    if "log_path" in cfg and cfg["log_path"] is not None:
        log_path = cast(str | Path | None, cfg["log_path"])
    fs_cfg: FeatureSelectionCfg | ParamsInput | None
    if "feature_selection_cfg" in cfg and cfg["feature_selection_cfg"] is not None:
        fs_cfg = cast(
            FeatureSelectionCfg | ParamsInput | None, cfg["feature_selection_cfg"]
        )
    else:
        fs_cfg = invocation.feature_selection_cfg
    fs_active: bool | None
    if (
        "feature_selection_active" in cfg
        and cfg["feature_selection_active"] is not None
    ):
        fs_active = cast(bool | None, cfg["feature_selection_active"])
    else:
        fs_active = invocation.feature_selection_active
    return _ResolvedInvocation(
        algo=str(cfg.get("algorithm", "")),
        metric=str(cfg.get("metric", "")),
        hyperparams=cast(Params, cfg.get("hyperparams", {})),
        random_state=cast(int | None, cfg.get("random_state", 42)),
        enable_logging=bool(cfg.get("enable_logging", False)),
        log_path=log_path,
        data_os=bool(cfg.get("data_oversampling", False)),
        data_os_multiplier=as_float(cfg.get("data_oversampling_multiplier", 1.0)),
        data_os_algorithm=str(cfg.get("data_oversampling_algorithm", "random")),
        feature_selection_cfg=fs_cfg,
        feature_selection_active=fs_active,
    )


def _resolve_simple_invocation(invocation: TrainInvocation) -> _ResolvedInvocation:
    """Resolve the positional "simple API" branch of the facade arguments."""
    cfg_or_algo = invocation.cfg_or_algo
    return _ResolvedInvocation(
        # A None algorithm stays empty here; the type check in
        # ``run_train_model`` raises "Invalid algorithm" for any
        # non-string/non-dict input.
        algo=cfg_or_algo if isinstance(cfg_or_algo, str) else "",
        metric=str(invocation.metric_or_testsize),
        hyperparams=cast(Params, invocation.params_or_metric),
        random_state=invocation.random_state,
        enable_logging=invocation.enable_logging,
        log_path=invocation.log_path,
        data_os=False,
        data_os_multiplier=1.0,
        data_os_algorithm="random",
        feature_selection_cfg=invocation.feature_selection_cfg,
        feature_selection_active=invocation.feature_selection_active,
    )


def _resolve_invocation(invocation: TrainInvocation) -> _ResolvedInvocation:
    """Resolve the facade arguments (config dict or simple API)."""
    cfg_or_algo = invocation.cfg_or_algo
    if isinstance(cfg_or_algo, dict):
        return _resolve_config_invocation(cfg_or_algo, invocation)
    return _resolve_simple_invocation(invocation)


def run_train_model(invocation: TrainInvocation) -> float:
    """Run the ``train_model`` facade with the given trainer class.

    ``trainer.train_model`` calls this with ``ModelTrainer`` (passing the
    class keeps this module independent of ``trainer``, which re-exports the
    facade). The full argument table lives in API_REFERENCE.md
    ("train_model(cfg_or_algo, metric_or_testsize, ...)"); the arguments are
    grouped into a :class:`TrainInvocation`.

    Accepts both a config dict and the positional argument form; returns the
    metric value computed on held-out data (the same validation method used
    in ``ModelTrainer.fit()`` — not a train score).

    The feature selection parameters (``feature_selection_cfg`` /
    ``feature_selection_active``) follow the config-key precedence rule
    described in :class:`TrainInvocation`.

    Args:
        invocation: The grouped facade arguments (see
            :class:`TrainInvocation`).

    Raises:
        TrainingError: For an invalid algorithm, missing hyperparameters,
            or a trainer that returned no score.
    """
    resolved = _resolve_invocation(invocation)
    cfg_or_algo = invocation.cfg_or_algo

    # Validate the algorithm
    if not isinstance(cfg_or_algo, (str, dict)):
        raise TrainingError("Invalid algorithm")
    algo_key = resolved.algo.lower()

    if not resolved.hyperparams and algo_key not in (
        "isotonic",
        "isotonic_regression",
    ):
        raise TrainingError("Model parameters are not specified")

    # Create and train the ModelTrainer
    trainer = invocation.trainer_cls(
        _facade_trainer_settings(
            algorithm=resolved.algo,
            hyperparams=resolved.hyperparams,
            metric=resolved.metric,
            random_state=resolved.random_state,
            data_oversampling=resolved.data_os,
            data_oversampling_multiplier=resolved.data_os_multiplier,
            data_oversampling_algorithm=resolved.data_os_algorithm,
            feature_selection_cfg=resolved.feature_selection_cfg,
            feature_selection_active=resolved.feature_selection_active,
        )
    )
    trainer.fit(cast(Frame, invocation.X), cast(Target | str, invocation.y))
    val_score = trainer.val_score
    if val_score is None:
        raise TrainingError("Model did not return a metric value")

    _log_training_finished(
        enable_logging=resolved.enable_logging,
        log_path=resolved.log_path,
        algo_key=algo_key,
        metric=resolved.metric,
        val_score=val_score,
        trainer=trainer,
    )

    return float(val_score)
