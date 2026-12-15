"""Property-based tests for the metric direction and user-value semantics.

The engine exposes metrics through two representations: the "raw" optimizer
value (higher is better, errors are inverted into ``neg_`` scorers) and the
user-facing value. The invariants that must hold for any metric name:

1. ``to_user_value`` flips the sign of a raw value exactly when the metric is
   an error metric — the two helpers are derived from the same scorer sign;
2. the optimizer direction (``is_greater_better``) and the user direction
   (``user_direction``) agree with the built-in registry for the stable names;
3. ``to_sklearn_name`` only lower-cases and applies the documented alias, so
   it is idempotent;
4. unknown metric names are rejected with a predictable ``ValueError`` rather
   than an internal error.
"""

from __future__ import annotations

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from configurable_automl_engine.common.metrics import (
    is_error_metric,
    is_greater_better,
    to_sklearn_name,
    to_user_value,
    user_direction,
)

#: Stable names resolved by the engine's private scorer registry plus the
#: engine-only dynamic ``global_nrmse`` scorer.
_REGISTRY_METRICS = [
    "rmse",
    "nrmse",
    "neg_root_mean_squared_error",
    "mae",
    "mse",
    "r2",
    "global_nrmse",
]


# ──────────────────────────────────────────────────────────────────────────────
#  to_user_value <-> is_error_metric
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(
    name=st.sampled_from(_REGISTRY_METRICS),
    raw=st.floats(allow_nan=False, allow_infinity=False, min_value=-1e9, max_value=1e9),
)
def test_to_user_value_flips_sign_for_errors(name: str, raw: float) -> None:
    """The user value flips the raw sign exactly for error metrics."""
    expected = -raw if is_error_metric(name) else raw

    assert to_user_value(name, raw) == expected


@settings(max_examples=50)
@given(raw=st.floats(allow_nan=False, allow_infinity=False, min_value=-1e6, max_value=1e6))
def test_to_user_value_is_sign_consistent_across_casing(raw: float) -> None:
    """Metric-name casing does not change the sign semantics."""
    for name in _REGISTRY_METRICS:
        assert to_user_value(name, raw) == to_user_value(name.upper(), raw)


def test_registry_directions_are_stable() -> None:
    """The built-in metrics keep their documented direction."""
    assert is_error_metric("rmse")
    assert is_error_metric("mae")
    assert is_error_metric("mse")
    assert is_error_metric("nrmse")
    assert is_error_metric("global_nrmse")
    assert is_error_metric("neg_root_mean_squared_error")
    assert not is_error_metric("r2")

    assert not is_greater_better("rmse")
    assert not is_greater_better("mae")
    assert is_greater_better("r2")
    # neg_ metrics are inverted for the optimizer: higher (less negative) is
    # better, even though the user-facing value is an error.
    assert is_greater_better("neg_root_mean_squared_error")

    assert user_direction("rmse") == "minimize"
    assert user_direction("r2") == "maximize"


@settings(max_examples=100)
@given(name=st.sampled_from(_REGISTRY_METRICS))
def test_user_direction_consistent_with_error_flag(name: str) -> None:
    """The user direction is 'minimize' exactly for error metrics."""
    assert user_direction(name) == ("minimize" if is_error_metric(name) else "maximize")


# ──────────────────────────────────────────────────────────────────────────────
#  to_sklearn_name
# ──────────────────────────────────────────────────────────────────────────────


def test_to_sklearn_name_applies_documented_alias() -> None:
    """``rmse`` maps onto the sklearn negative-RMSE scorer name."""
    assert to_sklearn_name("rmse") == "neg_root_mean_squared_error"
    assert to_sklearn_name("RMSE") == "neg_root_mean_squared_error"


@settings(max_examples=200)
@given(name=st.text())
def test_to_sklearn_name_is_idempotent(name: str) -> None:
    """The mapping lower-cases and is idempotent for names without an alias."""
    once = to_sklearn_name(name)
    twice = to_sklearn_name(once)

    assert once == twice
    assert once == once.lower()


@settings(max_examples=100)
@given(name=st.text())
def test_to_sklearn_name_preserves_non_alias_names(name: str) -> None:
    """Names other than ``rmse`` are only lower-cased."""
    if name.lower() != "rmse":
        assert to_sklearn_name(name) == name.lower()


# ──────────────────────────────────────────────────────────────────────────────
#  Negative scenarios
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(name=st.text(min_size=1))
def test_unknown_metric_is_rejected(name: str) -> None:
    """An unknown metric name raises ``ValueError`` from every lookup helper."""
    assume(name.lower() not in _REGISTRY_METRICS)
    try:
        is_error_metric(name)
    except ValueError:
        pass
    else:
        # A name that resolves to a real sklearn scorer is not "unknown":
        # discard this example instead of skipping the whole test.
        assume(False)

    with pytest.raises(ValueError):
        is_greater_better(name)
    with pytest.raises(ValueError):
        to_user_value(name, 1.0)
