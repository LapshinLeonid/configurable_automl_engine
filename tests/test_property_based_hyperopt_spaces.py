"""Property-based tests for the search-space models and ``clip_search_space``.

The clipping helper is used on every HPO iteration, so its properties must
hold for any ``(space, n_samples)`` pair:

1. the input space is never mutated (a deep copy is returned);
2. clipping is idempotent — applying it twice equals applying it once;
3. the distribution type (int / float / categorical) is preserved;
4. the clipped numeric range always satisfies ``low <= high`` and never
   exceeds the physical row limit;
5. parameters without a data-dependent constraint are passed through
   unchanged;
6. the distribution models reject invalid ranges (``low > high``, non-positive
   step, non-positive log lower bound) instead of building a broken range.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from configurable_automl_engine.hpo.default_spaces import (
    DATA_DEPENDENT_CONSTRAINTS,
    CategoricalSpace,
    FloatSpace,
    IntSpace,
    NumericSpace,
    SearchSpaceEntry,
    align_entry_bounds,
    clip_search_space,
)


def _make_space() -> dict[str, object]:
    """Build a mixed space with every data-dependent and a few free params."""
    return {
        "n_neighbors": SearchSpaceEntry.model_validate([1, 100, "int"]),
        "min_samples_leaf": SearchSpaceEntry.model_validate([1, 50, "int"]),
        "min_samples_split": SearchSpaceEntry.model_validate([2, 40, "int", 2]),
        "alpha": SearchSpaceEntry.model_validate([1e-4, 10.0, "float_log"]),
        "l1_ratio": SearchSpaceEntry.model_validate([0.0, 1.0, "float"]),
        "fit_intercept": SearchSpaceEntry.model_validate([[True, False], "categorical"]),
    }


def _dump(space: dict[str, object]) -> dict[str, object]:
    """Serialize a space into plain dicts for structural comparison."""
    return {
        key: entry.model_dump() if isinstance(entry, SearchSpaceEntry) else entry
        for key, entry in space.items()
    }


# ──────────────────────────────────────────────────────────────────────────────
#  clip_search_space
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=50)
@given(n_samples=st.integers(max_value=0))
def test_clip_search_space_rejects_non_positive_samples(n_samples: int) -> None:
    """A non-positive row count is rejected with ``ValueError``."""
    with pytest.raises(ValueError, match="n_samples must be positive"):
        clip_search_space(_make_space(), n_samples)


@settings(max_examples=100)
@given(n_samples=st.integers(min_value=1, max_value=5000))
def test_clip_search_space_does_not_mutate_input(n_samples: int) -> None:
    """Clipping returns a deep copy; the input space is left untouched."""
    space = _make_space()
    before = _dump(space)

    clip_search_space(space, n_samples)

    assert _dump(space) == before


@settings(max_examples=100)
@given(n_samples=st.integers(min_value=1, max_value=5000))
def test_clip_search_space_is_idempotent(n_samples: int) -> None:
    """Applying clipping twice is equivalent to applying it once."""
    once = clip_search_space(_make_space(), n_samples)
    twice = clip_search_space(once, n_samples)

    assert _dump(once) == _dump(twice)


@settings(max_examples=100)
@given(n_samples=st.integers(min_value=1, max_value=5000))
def test_clip_search_space_preserves_types_and_bounds(n_samples: int) -> None:
    """Clipping keeps the distribution type and guarantees ``low <= high``."""
    space = _make_space()
    clipped = clip_search_space(space, n_samples)

    for param, original in space.items():
        assert isinstance(original, SearchSpaceEntry)
        result = clipped[param]
        assert isinstance(result, SearchSpaceEntry)
        # The distribution subtype is preserved (int stays int, etc.).
        assert type(result.config) is type(original.config)
        if isinstance(result.config, NumericSpace):
            assert result.config.low <= result.config.high


@settings(max_examples=100)
@given(n_samples=st.integers(min_value=1, max_value=5000))
def test_clip_search_space_respects_physical_limit(n_samples: int) -> None:
    """The clipped high never exceeds the data-dependent physical limit."""
    clipped = clip_search_space(_make_space(), n_samples)

    for param, strategy in DATA_DEPENDENT_CONSTRAINTS.items():
        config = clipped[param].config
        assert isinstance(config, NumericSpace)
        raw_limit = n_samples - 1 if strategy == "n_samples_minus_one" else n_samples
        limit = max(1, raw_limit)
        assert config.high <= limit


@settings(max_examples=100)
@given(n_samples=st.integers(min_value=1, max_value=5000))
def test_clip_search_space_passes_free_params_through(n_samples: int) -> None:
    """Parameters without a data-dependent constraint are copied unchanged."""
    space = _make_space()
    clipped = clip_search_space(space, n_samples)

    for param in ("alpha", "l1_ratio", "fit_intercept"):
        assert param not in DATA_DEPENDENT_CONSTRAINTS
        assert _dump({param: clipped[param]}) == _dump({param: space[param]})


@settings(max_examples=50)
@given(n_samples=st.integers(min_value=1, max_value=1000))
def test_clip_search_space_passes_non_entries_through(n_samples: int) -> None:
    """Non-``SearchSpaceEntry`` values are returned as-is (identity)."""
    sentinel = object()
    space: dict[str, object] = {"n_neighbors": sentinel, "min_samples_leaf": 7}

    clipped = clip_search_space(space, n_samples)

    assert clipped["n_neighbors"] is sentinel
    assert clipped["min_samples_leaf"] == 7


# ──────────────────────────────────────────────────────────────────────────────
#  Distribution-model validation
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(
    low=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    delta=st.floats(min_value=1e-6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_numeric_space_rejects_low_above_high(low: float, delta: float) -> None:
    """``low > high`` is rejected for every numeric distribution."""
    with pytest.raises(ValidationError):
        FloatSpace(type="float", low=low, high=low - delta)
    with pytest.raises(ValidationError):
        IntSpace(type="int", low=int(low) + 10, high=int(low))


@settings(max_examples=100)
@given(low=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False))
def test_float_log_requires_positive_low(low: float) -> None:
    """A log-scale float distribution rejects a non-positive lower bound."""
    if low <= 0:
        with pytest.raises(ValidationError):
            FloatSpace(type="float_log", low=low, high=abs(low) + 1.0)
    else:
        FloatSpace(type="float_log", low=low, high=low + 1.0)


@settings(max_examples=100)
@given(step=st.floats(max_value=0.0, allow_nan=False, allow_infinity=False))
def test_numeric_space_rejects_non_positive_step(step: float) -> None:
    """A non-positive step is rejected for float and int ranges."""
    with pytest.raises(ValidationError):
        FloatSpace(type="float", low=0.0, high=1.0, step=step)
    with pytest.raises(ValidationError):
        IntSpace(type="int", low=0, high=10, step=int(step))


@settings(max_examples=50)
@given(low=st.floats(min_value=1e-3, max_value=1e3, allow_nan=False, allow_infinity=False))
def test_float_log_rejects_step(low: float) -> None:
    """A log-scale range cannot carry a step."""
    with pytest.raises(ValidationError):
        FloatSpace(type="float_log", low=low, high=low * 10, step=1.0)


@settings(max_examples=100)
@given(
    low=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
    high=st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
)
def test_numeric_space_accepts_ordered_ranges(low: float, high: float) -> None:
    """An ordered float range validates and keeps its bounds."""
    lo, hi = min(low, high), max(low, high)
    space = FloatSpace(type="float", low=lo, high=hi)

    assert space.low == lo
    assert space.high == hi


# ──────────────────────────────────────────────────────────────────────────────
#  SearchSpaceEntry parsing
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(option=st.integers(min_value=-1000, max_value=1000))
def test_search_space_entry_single_value_is_singleton_categorical(option: int) -> None:
    """A single-value entry becomes a categorical distribution with one option."""
    entry = SearchSpaceEntry.model_validate([option])

    assert isinstance(entry.config, CategoricalSpace)
    assert entry.config.options == [option]
    assert entry.dist_type == "categorical"


@settings(max_examples=100)
@given(
    low=st.integers(min_value=-1000, max_value=1000),
    delta=st.integers(min_value=0, max_value=1000),
)
def test_search_space_entry_infers_int_for_integer_bounds(
    low: int, delta: int
) -> None:
    """A two-element integer list is parsed as an integer range."""
    entry = SearchSpaceEntry.model_validate([low, low + delta])

    assert isinstance(entry.config, IntSpace)
    assert entry.config.low == low
    assert entry.config.high == low + delta


@settings(max_examples=100)
@given(options=st.lists(st.integers(), min_size=1, max_size=8))
def test_search_space_entry_categorical_options_round_trip(
    options: list[int],
) -> None:
    """Categorical options survive a shorthand round trip unchanged."""
    entry = SearchSpaceEntry.model_validate([options, "categorical"])

    assert isinstance(entry.config, CategoricalSpace)
    assert entry.config.options == options


# ──────────────────────────────────────────────────────────────────────────────
#  align_entry_bounds
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(
    low=st.integers(min_value=0, max_value=1000),
    delta=st.integers(min_value=0, max_value=1000),
    step=st.integers(min_value=1, max_value=50),
)
def test_align_entry_bounds_is_idempotent_and_keeps_bounds(
    low: int, delta: int, step: int
) -> None:
    """Aligning a stepped range is idempotent and never yields ``low > high``."""
    entry = SearchSpaceEntry.model_validate([low, low + delta, "int", step])

    aligned_once = align_entry_bounds(entry)
    aligned_twice = align_entry_bounds(aligned_once)

    assert isinstance(aligned_once.config, IntSpace)
    assert aligned_once.config.low <= aligned_once.config.high
    assert _dump({"e": aligned_once}) == _dump({"e": aligned_twice})
    # The input entry is never mutated.
    assert entry.config.low == low
    assert entry.config.high == low + delta


@settings(max_examples=50)
@given(
    low=st.integers(min_value=0, max_value=1000),
    delta=st.integers(min_value=0, max_value=1000),
)
def test_align_entry_bounds_ignores_stepless_ranges(low: int, delta: int) -> None:
    """A stepless numeric range is returned as an unchanged deep copy."""
    entry = SearchSpaceEntry.model_validate([low, low + delta, "int"])

    aligned = align_entry_bounds(entry)

    assert aligned is not entry
    assert _dump({"e": aligned}) == _dump({"e": entry})


@settings(max_examples=50)
@given(
    n_samples=st.integers(min_value=1, max_value=5000),
    step=st.integers(min_value=1, max_value=100),
)
def test_clipped_stepped_range_stays_on_grid(n_samples: int, step: int) -> None:
    """After clipping, a stepped range's high stays on the grid anchored at low."""
    space = {"n_neighbors": SearchSpaceEntry.model_validate([1, 100000, "int", step])}

    clipped = clip_search_space(space, n_samples)
    config = clipped["n_neighbors"].config

    assert isinstance(config, IntSpace)
    assert config.low <= config.high
    # The upper bound is on the grid low + m * step (or collapsed to low).
    assert (config.high - config.low) % step == 0 or config.high == config.low
    assert config.high <= max(1, n_samples - 1)
    assert not np.isnan(config.high)
