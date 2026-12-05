"""Test helper: a validated ``TrainerSettings`` with neutral defaults."""

from __future__ import annotations

from typing import Any

from configurable_automl_engine.trainer_params import (
    TrainerConfig,
    build_trainer_settings,
)
from configurable_automl_engine.trainer_state import TrainerSettings


def make_trainer(**overrides: Any) -> TrainerSettings:
    """Build validated trainer settings; keyword arguments override defaults."""
    return build_trainer_settings(TrainerConfig(**overrides))


__all__ = ["TrainerSettings", "make_trainer"]
