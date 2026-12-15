"""Shared fixtures of the engine test suite.

The contract tests are collected from the same repository and must run in an
environment that has only ``configurable-automl-contracts`` installed. Engine imports are
therefore performed inside the fixtures; an environment without the engine
simply never uses them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

# The property-based suite runs under a fixed Hypothesis profile so that the
# example budget and the per-example deadline are identical locally and in CI
# (a deadline of ``None`` keeps slow-but-valid folds from flaking). Hypothesis
# is a test-only dependency: the contracts-only test environment may not have
# it installed, so the registration is skipped when the import fails.
try:
    from hypothesis import HealthCheck, settings as _hypothesis_settings
except ImportError:  # pragma: no cover - contracts-only environment
    pass
else:
    _hypothesis_settings.register_profile(
        "automl-ci",
        max_examples=100,
        deadline=None,
        suppress_health_check=[HealthCheck.too_slow],
    )
    _hypothesis_settings.load_profile("automl-ci")

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
SCOPE_PATH = REPOSITORY_ROOT / "scripts" / "mutation_scope.json"


def _mutation_scope_tests(module: str) -> set[str] | None:
    """Return the test paths recorded for ``module`` in the scope map.

    Args:
        module: Repository-relative path of the mutated module.

    Returns:
        The set of repository-relative test paths, or ``None`` when the scope
        map or the module is missing.
    """
    scope_path = Path(os.environ.get("MUTATION_SCOPE_PATH", SCOPE_PATH))
    try:
        data = json.loads(scope_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    entry = data.get("modules", {}).get(module)
    if not isinstance(entry, dict):
        return None
    tests = entry.get("tests")
    if not isinstance(tests, list):
        return None
    return {str(Path(test).as_posix()) for test in tests}


def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    """Restrict the mutation run to the tests recorded for one module.

    The mutation runner exports ``MUTATION_MODULE_SCOPE`` with the module it is
    mutating. When it is set, only the tests recorded for that module in
    ``scripts/mutation_scope.json`` are kept; every other collected item is
    deselected. Without the variable (the regular suite) this hook is a no-op.
    """
    module = os.environ.get("MUTATION_MODULE_SCOPE")
    if not module:
        return
    allowed = _mutation_scope_tests(module)
    if allowed is None:
        raise pytest.UsageError(
            f"MUTATION_MODULE_SCOPE={module!r} is not defined in scripts/mutation_scope.json"
        )
    kept: list[pytest.Item] = []
    deselected: list[pytest.Item] = []
    for item in items:
        try:
            relative = item.path.resolve().relative_to(REPOSITORY_ROOT)
        except ValueError:
            relative = item.path
        if relative.as_posix() in allowed:
            kept.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


@pytest.fixture
def test_config(tmp_path: Path) -> Any:
    """Create a Config object with isolated paths in a temporary directory."""
    from configurable_automl_engine.training_engine.config.general import GeneralCfg
    from configurable_automl_engine.training_engine.config_parser import (
        Config,
        HPOPhaseCfg,
    )

    model_dir = tmp_path / "models"
    log_dir = tmp_path / "logs"
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    return Config(
        general=GeneralCfg(
            comparison_metric="rmse",
            path_to_model=str(model_dir / "best_model.pkl"),
            log_to_file=str(log_dir / "test_run.log"),
            phases=[
                HPOPhaseCfg(name="Test Phase", n_trials=2, action="all_algorithms")
            ],
        ),
        algorithms={
            "random_forest": {
                "enable": True,
                "limit_hyperparameters": True,
                "hyperparameters": {"n_estimators": [10, 20]},
            },
            "ridge": {
                "enable": True,
                "limit_hyperparameters": True,
                "hyperparameters": {"alpha": [0.1, 1.0]},
            },
        },
    )


@pytest.fixture
def small_dataset() -> Any:
    """Create a minimal dataset: 10 rows, 3 features."""
    from .data_factory import create_mock_df

    return create_mock_df(rows=10, cols=3, target="target")


@pytest.fixture
def regression_dataset() -> Any:
    """Create an expanded synthetic dataset: 200 rows, 10 features."""
    from .data_factory import create_mock_df

    return create_mock_df(rows=200, cols=10, target="yield_score")


@pytest.fixture(autouse=True)
def _reset_oversampling_experimental_warnings() -> Any:
    """Reset the warn-once state of the oversampling warning around each test."""
    try:
        from configurable_automl_engine.oversampling import (
            reset_experimental_warnings,
        )
    except ImportError:
        yield
        return
    reset_experimental_warnings()
    yield
    reset_experimental_warnings()


@pytest.fixture(autouse=True)
def _reset_allowed_hyperparameters_cache() -> Any:
    """Clear ``get_allowed_hyperparameters`` cache around each engine test."""
    try:
        from configurable_automl_engine.models import get_allowed_hyperparameters
    except ImportError:
        yield
        return
    get_allowed_hyperparameters.cache_clear()
    yield
    get_allowed_hyperparameters.cache_clear()
