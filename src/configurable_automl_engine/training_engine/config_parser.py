"""
AutoML Config Engine: Validation and parsing of hierarchical YAML configs.
The module implements a strictly typed configuration object model
based on Pydantic v2, ensuring integrity checks of experiment parameters,
validation strategies, and hyperparameter search spaces
before the AutoML pipeline is launched.
Key features:
    1. Multi-Stage Pipeline: Configuring a sequence of steps
       (HPO phases 'all_algorithms' / 'refine' and explicit 'select' steps
       with cv_best / sanity_gate strategies) with phase cross-validation.
    2. Intelligent Validation Logic: Automatic consistency checks for
       settings, including the number of folds for the k-fold strategy
       and validation of numeric range boundaries.
    3. Flexible Search Space DSL: Support for a compact YAML syntax
       for defining search spaces (Categorical, Float, Int, Log)
       with automatic type coercion from list-like structures.
    4. Runtime Validation: ``read_config`` applies structural validation
       through the contract ``Config`` and then calls
       ``validate_runtime_config`` to verify installed algorithm packages,
       estimator hyperparameter compatibility, platform settings and
       custom-metric callables.
    5. Data Balancing Schema: Management of oversampling strategies
       (SMOTE, ADASYN) with field aliasing support
       for a cleaner YAML-file structure.

The schema lives in the :mod:`training_engine.config` package, one module
per config section; this module re-exports its names, so the import path
``training_engine.config_parser`` stays the same.
"""

from __future__ import annotations

# The names outside ``__all__`` that callers import from this module are
# re-exported with explicit ``X as X`` aliases.
from configurable_automl_engine.common.definitions import ValidationStrategy
from configurable_automl_engine.feature_selection import (
    FeatureSelectionCfg,
    FeatureSelectionMethod,
    FeatureSelectionMode,
)
from configurable_automl_engine.hpo.default_spaces import (
    SearchSpaceEntry as SearchSpaceEntry,
)
from configurable_automl_engine.training_engine.config.algorithms import (
    ERR_REMOVED_PLUGIN_KEY as ERR_REMOVED_PLUGIN_KEY,
    REMOVED_ALGORITHM_KEYS as REMOVED_ALGORITHM_KEYS,
    AlgoCfg,
    AlgorithmsConfig as AlgorithmsConfig,
    OversamplingAlgorithm as OversamplingAlgorithm,
    OversamplingCfg as OversamplingCfg,
)
from configurable_automl_engine.training_engine.config.complexity_guard import (
    ComplexityGuardCfg,
    ComplexityGuardMode,
    ComplexityGuardSizeBasis,
    ComplexityGuardUserRangePolicy,
)
from configurable_automl_engine.training_engine.config.ensemble import (
    EnsembleCfg,
)
from configurable_automl_engine.training_engine.config.general import (
    AUTO_HOLDOUT_FRACTION as AUTO_HOLDOUT_FRACTION,
    AUTO_HOLDOUT_MIN_ROWS as AUTO_HOLDOUT_MIN_ROWS,
    ComparisonMetric as ComparisonMetric,
    DatetimePolicy as DatetimePolicy,
    GeneralCfg as GeneralCfg,
    InfPolicy as InfPolicy,
)
from configurable_automl_engine.training_engine.config.phases import (
    DEFAULT_PHASE_N_TRIALS as DEFAULT_PHASE_N_TRIALS,
    ERR_REMOVED_REFINE_WINNER as ERR_REMOVED_REFINE_WINNER,
    HPOPhaseAction,
    HPOPhaseCfg,
    PruningCfg as PruningCfg,
    PruningStrategy as PruningStrategy,
    SelectOutput,
    SelectStrategy,
)
from configurable_automl_engine.training_engine.config.root import (
    Config,
    read_config,
)
from configurable_automl_engine.training_engine.config.sanity_gate import (
    ERR_REMOVED_SANITY_GATE_MODE as ERR_REMOVED_SANITY_GATE_MODE,
    CorridorMode,
    GeneralizationGapMode,
    SanityGateCfg,
    SanityGateMode as SanityGateMode,
)

__all__ = [
    "AlgoCfg",
    "ComplexityGuardCfg",
    "ComplexityGuardMode",
    "ComplexityGuardSizeBasis",
    "ComplexityGuardUserRangePolicy",
    "Config",
    "CorridorMode",
    "EnsembleCfg",
    "FeatureSelectionCfg",
    "FeatureSelectionMethod",
    "FeatureSelectionMode",
    "GeneralizationGapMode",
    "HPOPhaseAction",
    "HPOPhaseCfg",
    "SanityGateCfg",
    "SelectOutput",
    "SelectStrategy",
    "ValidationStrategy",
    "read_config",
]
