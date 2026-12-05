"""Engine-facing re-exports of the Sanity Gate configuration models."""

from __future__ import annotations

from typing import Literal

from automl_contracts.config.sanity_gate import (
    CorridorMode,
    GeneralizationGapMode,
    SanityGateCfg,
)

#: Internal mode of the robust select step (not a configuration field).
SanityGateMode = Literal["off", "active"]

__all__ = [
    "CorridorMode",
    "GeneralizationGapMode",
    "SanityGateCfg",
    "SanityGateMode",
]
