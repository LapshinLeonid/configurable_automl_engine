"""Property-based tests for the feature-selection top-k guard.

The selector must never return an empty feature set even when the base
selector drops every column:

1. ``_top_indices`` returns exactly ``min(k, P)`` distinct indices of the
   highest-scoring features, treating ``NaN`` as ``-inf`` and resolving ties
   stably by the lowest index;
2. ``FeatureSelector`` with the ``min_features`` guard activates exactly
   ``min(min_features, P)`` features when the base selector keeps none, and
   passes through unchanged when ``P <= min_features``.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from configurable_automl_engine.feature_selection import (
    FeatureSelector,
    _top_indices,
)


@st.composite
def _scores_case(draw: st.DrawFn) -> tuple[np.ndarray, int]:
    """Draw a score vector (with occasional ``NaN``) and a top-k count."""
    n_features = draw(st.integers(min_value=1, max_value=12))
    scores = np.asarray(
        draw(
            st.lists(
                st.one_of(
                    st.floats(
                        min_value=-1e6,
                        max_value=1e6,
                        allow_nan=False,
                        allow_infinity=False,
                    ),
                    st.just(float("nan")),
                ),
                min_size=n_features,
                max_size=n_features,
            )
        ),
        dtype=float,
    )
    k = draw(st.integers(min_value=0, max_value=n_features))
    return scores, k


@settings(max_examples=200)
@given(case=_scores_case())
def test_top_indices_length_and_uniqueness(case: tuple[np.ndarray, int]) -> None:
    """The result holds exactly ``min(k, P)`` distinct valid indices."""
    scores, k = case
    result = _top_indices(scores, k)

    assert len(result) == min(k, scores.shape[0])
    assert len(set(int(index) for index in result)) == len(result)
    assert all(0 <= int(index) < scores.shape[0] for index in result)


@settings(max_examples=200)
@given(case=_scores_case())
def test_top_indices_selects_highest(case: tuple[np.ndarray, int]) -> None:
    """No unselected score exceeds any selected one (NaN treated as ``-inf``)."""
    scores, k = case
    safe = np.where(np.isfinite(scores), scores, -np.inf)
    result = _top_indices(scores, k)
    selected = set(int(index) for index in result)

    if selected and len(selected) < scores.shape[0]:
        min_selected = min(safe[index] for index in selected)
        max_unselected = max(
            safe[index] for index in range(scores.shape[0]) if index not in selected
        )
        assert min_selected >= max_unselected


@settings(max_examples=100)
@given(n_features=st.integers(min_value=1, max_value=20))
def test_top_indices_ties_use_lowest_indices(n_features: int) -> None:
    """Fully equal scores resolve to the lowest indices (stable argsort)."""
    scores = np.ones(n_features, dtype=float)

    for k in range(n_features + 1):
        result = _top_indices(scores, k)
        np.testing.assert_array_equal(result, np.arange(min(k, n_features)))


@settings(max_examples=100)
@given(n_features=st.integers(min_value=1, max_value=20))
def test_top_indices_returns_all_when_k_covers(n_features: int) -> None:
    """When ``k >= P`` every feature index is returned."""
    scores = np.arange(n_features, dtype=float)

    for k in (n_features, n_features + 5):
        result = _top_indices(scores, k)
        np.testing.assert_array_equal(result, np.arange(n_features))


# ──────────────────────────────────────────────────────────────────────────────
#  min_features guard
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(
    n_features=st.integers(min_value=1, max_value=15),
    min_features=st.integers(min_value=1, max_value=15),
)
def test_min_features_guard_activates_min_features(
    n_features: int, min_features: int
) -> None:
    """All-constant columns force the guard to keep ``min(min_features, P)``."""
    # Constant columns have zero variance: the variance backend keeps none and
    # the guard must activate the top ``min(min_features, P)`` features.
    X = np.ones((10, n_features), dtype=float)
    y = np.arange(10, dtype=float)

    selector = FeatureSelector(
        method="variance", variance_threshold=0.0, min_features=min_features
    ).fit(X, y)

    assert selector.n_selected_ == min(min_features, n_features)
    assert int(np.count_nonzero(selector.support_)) == min(min_features, n_features)


@settings(max_examples=100)
@given(
    n_features=st.integers(min_value=1, max_value=10),
    min_features=st.integers(min_value=1, max_value=10),
)
def test_passthrough_when_features_not_above_min(
    n_features: int, min_features: int
) -> None:
    """With ``P <= min_features`` every feature is kept (passthrough mode)."""
    X = np.random.default_rng(0).normal(size=(10, n_features))
    y = np.arange(10, dtype=float)

    selector = FeatureSelector(
        method="variance", min_features=min_features
    ).fit(X, y)

    if n_features <= min_features:
        assert selector.n_selected_ == n_features
        assert np.all(selector.support_)
    else:
        assert 1 <= selector.n_selected_ <= n_features
