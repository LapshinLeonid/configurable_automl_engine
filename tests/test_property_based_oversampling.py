"""Property-based tests for the oversampling strategy and dtype restoration.

The oversampling strategy decides how many rows each class must reach before a
resample. For any class-count vector and ``multiplier >= 1``:

1. no class is ever reduced (the target count is at least the original one);
2. the per-class targets sum to ``sum(ceil(count * multiplier))`` when
   balancing is off;
3. with ``balance=True`` every class is raised to the same target
   (``ceil(max_count * multiplier)``);
4. the reserved missing-target pseudo-class ``-1`` is never resampled;
5. ``_restore_dtypes`` returns the original dtypes for integer, float, object
   and categorical columns.

The negative scenarios cover the parameter guards (``multiplier < 1``,
unsupported algorithm, too few target bins) which must raise ``ValueError``.
"""

from __future__ import annotations

import math
from collections import Counter

import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from configurable_automl_engine.oversampling.columns import _restore_dtypes
from configurable_automl_engine.oversampling.sampler import DataOversampler


@st.composite
def _class_counts(draw: st.DrawFn) -> tuple[pd.Series, list[int]]:
    """Draw a classification target with ``1..5`` classes and their counts."""
    n_classes = draw(st.integers(min_value=1, max_value=5))
    counts = draw(
        st.lists(st.integers(min_value=1, max_value=30), min_size=n_classes, max_size=n_classes)
    )
    labels = [f"c{index}" for index in range(n_classes)]
    y = pd.Series([label for label, count in zip(labels, counts) for _ in range(count)])
    return y, counts


# ──────────────────────────────────────────────────────────────────────────────
#  _strategy
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=150)
@given(
    case=_class_counts(),
    multiplier=st.floats(
        min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
)
def test_strategy_never_reduces_a_class(
    case: tuple[pd.Series, list[int]], multiplier: float
) -> None:
    """Every class is scaled up (or kept); the target is never below the count."""
    y, _counts = case
    sampler = DataOversampler()
    original = Counter(y)

    strategy = sampler._strategy(y, multiplier)

    for label, count in original.items():
        assert strategy[label] >= count
        assert strategy[label] == math.ceil(count * multiplier)


@settings(max_examples=150)
@given(
    case=_class_counts(),
    multiplier=st.floats(
        min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
)
def test_strategy_total_matches_formula(
    case: tuple[pd.Series, list[int]], multiplier: float
) -> None:
    """The per-class targets sum to ``sum(ceil(count * multiplier))``."""
    y, _counts = case
    sampler = DataOversampler()
    original = Counter(y)

    strategy = sampler._strategy(y, multiplier)

    assert sum(strategy.values()) == sum(
        math.ceil(count * multiplier) for count in original.values()
    )


@settings(max_examples=150)
@given(
    case=_class_counts(),
    multiplier=st.floats(
        min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
)
def test_strategy_balance_equates_all_classes(
    case: tuple[pd.Series, list[int]], multiplier: float
) -> None:
    """With ``balance=True`` every class reaches ``ceil(max_count * multiplier)``."""
    y, _counts = case
    sampler = DataOversampler(balance=True)
    original = Counter(y)
    base = max(original.values())
    expected = math.ceil(base * multiplier)

    strategy = sampler._strategy(y, multiplier)

    assert set(strategy) == set(original)
    assert all(target == expected for target in strategy.values())
    assert all(strategy[label] >= count for label, count in original.items())


@settings(max_examples=100)
@given(
    case=_class_counts(),
    multiplier=st.floats(
        min_value=1.0, max_value=20.0, allow_nan=False, allow_infinity=False
    ),
)
def test_strategy_skips_missing_code(
    case: tuple[pd.Series, list[int]], multiplier: float
) -> None:
    """The reserved ``-1`` pseudo-class is excluded from the strategy."""
    y, _counts = case
    y_with_missing = pd.concat([y, pd.Series([-1, -1])], ignore_index=True)
    sampler = DataOversampler()

    strategy = sampler._strategy(y_with_missing, multiplier, skip_missing_code=True)

    assert -1 not in strategy
    for label in Counter(y):
        assert label in strategy


@settings(max_examples=50)
@given(case=_class_counts())
def test_strategy_multiplier_one_keeps_counts(
    case: tuple[pd.Series, list[int]],
) -> None:
    """At ``multiplier == 1`` the strategy is exactly the original counts."""
    y, _counts = case
    sampler = DataOversampler()

    strategy = sampler._strategy(y, 1.0)

    assert strategy == dict(Counter(y))


# ──────────────────────────────────────────────────────────────────────────────
#  Parameter guards
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=50)
@given(
    multiplier=st.floats(
        max_value=0.999, allow_nan=False, allow_infinity=False, min_value=-100.0
    )
)
def test_validated_params_reject_small_multiplier(multiplier: float) -> None:
    """A multiplier below 1 is rejected with ``ValueError``."""
    sampler = DataOversampler(multiplier=multiplier)

    with pytest.raises(ValueError, match="multiplier must be >= 1"):
        sampler._validated_params()


@settings(max_examples=50)
@given(algorithm=st.text(min_size=1).filter(lambda value: value.lower() not in {
    "random", "smote", "adasyn",
}))
def test_validated_params_reject_unknown_algorithm(algorithm: str) -> None:
    """An unsupported algorithm name is rejected with ``ValueError``."""
    sampler = DataOversampler(algorithm=algorithm)

    with pytest.raises(ValueError, match="Unsupported algorithm"):
        sampler._validated_params()


@settings(max_examples=50)
@given(target_bins=st.integers(min_value=-10, max_value=1))
def test_validated_params_reject_too_few_bins(target_bins: int) -> None:
    """A target-bin count below the minimum is rejected with ``ValueError``."""
    sampler = DataOversampler(target_bins=target_bins)

    with pytest.raises(ValueError, match="target_bins must be >= 2"):
        sampler._validated_params()


# ──────────────────────────────────────────────────────────────────────────────
#  _restore_dtypes
# ──────────────────────────────────────────────────────────────────────────────


@st.composite
def _typed_frame(draw: st.DrawFn) -> pd.DataFrame:
    """Draw a frame with int, float, object and categorical columns."""
    n_rows = draw(st.integers(min_value=1, max_value=8))
    ints = draw(
        st.lists(st.integers(min_value=-100, max_value=100), min_size=n_rows, max_size=n_rows)
    )
    floats = draw(
        st.lists(
            st.floats(min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False),
            min_size=n_rows,
            max_size=n_rows,
        )
    )
    objects = draw(
        st.lists(st.sampled_from(["a", "b", "c"]), min_size=n_rows, max_size=n_rows)
    )
    categories = draw(
        st.lists(st.sampled_from(["x", "y"]), min_size=n_rows, max_size=n_rows)
    )
    return pd.DataFrame(
        {
            "i": pd.Series(ints, dtype="int64"),
            "f": pd.Series(floats, dtype="float64"),
            "o": pd.Series(objects, dtype=object),
            "c": pd.Series(categories, dtype="category"),
        }
    )


@settings(max_examples=100)
@given(frame=_typed_frame())
def test_restore_dtypes_round_trips(frame: pd.DataFrame) -> None:
    """After a numeric corruption the original dtypes are restored exactly."""
    original_dtypes = frame.dtypes
    corrupted = pd.DataFrame(
        {
            "i": frame["i"].astype("float64"),
            "f": frame["f"].astype("float64"),
            "o": frame["o"].astype(object),
            "c": frame["c"].astype(object),
        }
    )

    restored = _restore_dtypes(corrupted, original_dtypes, add_noise=False)

    for column in frame.columns:
        assert restored[column].dtype == original_dtypes[column]
    # The integer column keeps its exact values through the float round trip.
    assert list(restored["i"]) == list(frame["i"])
