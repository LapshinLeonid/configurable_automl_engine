"""Property-based tests for winner selection and winner-score validation.

The finalist selection must be deterministic and must never let a sentinel
score win:

1. ``is_valid_winner_score`` accepts exactly the finite numeric values strictly
   above the worst-score threshold and rejects ``None``, strings, ``NaN`` and
   ``±inf``;
2. ``select_winner`` returns the algorithm with the maximum score and, on a
   tie, the first one in insertion order (the documented tie-break);
3. an empty result map is rejected with ``ValueError``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from configurable_automl_engine.common.definitions import WORST_SCORE_THRESHOLD
from configurable_automl_engine.training_engine.finalists import (
    is_valid_winner_score,
    select_winner,
)
from configurable_automl_engine.training_engine.state import PhaseResult


# ──────────────────────────────────────────────────────────────────────────────
#  is_valid_winner_score
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=200)
@given(
    value=st.floats(
        min_value=-1e30, max_value=1e30, allow_nan=False, allow_infinity=False
    )
)
def test_is_valid_winner_score_matches_threshold(value: float) -> None:
    """A finite value is valid exactly when it is above the sentinel threshold."""
    assert is_valid_winner_score(value) == (value > WORST_SCORE_THRESHOLD)


@settings(max_examples=100)
@given(value=st.integers(min_value=-10**6, max_value=10**6))
def test_is_valid_winner_score_accepts_integers(value: int) -> None:
    """Integers are accepted as scores (they are converted to float)."""
    assert is_valid_winner_score(value) is True


@settings(max_examples=100)
@given(value=st.floats(min_value=-1e30, max_value=1e30, allow_nan=False, allow_infinity=False))
def test_is_valid_winner_score_accepts_numpy_floats(value: float) -> None:
    """``np.floating`` values follow the same rule as Python floats."""
    assert is_valid_winner_score(np.float64(value)) == (value > WORST_SCORE_THRESHOLD)
    assert is_valid_winner_score(np.float32(value)) == (
        float(np.float32(value)) > WORST_SCORE_THRESHOLD
    )


def test_is_valid_winner_score_rejects_sentinels_and_garbage() -> None:
    """``None``, strings, ``NaN`` and ``±inf`` are never valid winner scores."""
    assert not is_valid_winner_score(None)
    assert not is_valid_winner_score("0.5")
    assert not is_valid_winner_score(float("nan"))
    assert not is_valid_winner_score(float("inf"))
    assert not is_valid_winner_score(float("-inf"))
    # The exact float32 minimum sentinel is excluded (not just the values below).
    assert not is_valid_winner_score(WORST_SCORE_THRESHOLD)
    assert not is_valid_winner_score(math.nextafter(WORST_SCORE_THRESHOLD, -math.inf))


# ──────────────────────────────────────────────────────────────────────────────
#  select_winner
# ──────────────────────────────────────────────────────────────────────────────


@st.composite
def _scored_results(draw: st.DrawFn) -> dict[str, float]:
    """Draw a non-empty algorithm → score map (scores may repeat)."""
    names = draw(
        st.lists(
            st.sampled_from(["ridge", "lasso", "rf", "gbr", "svr", "knn"]),
            min_size=1,
            max_size=6,
            unique=True,
        )
    )
    scores = draw(
        st.lists(
            st.floats(
                min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False
            ),
            min_size=len(names),
            max_size=len(names),
        )
    )
    return dict(zip(names, scores))


@settings(max_examples=200)
@given(results=_scored_results())
def test_select_winner_returns_maximum(results: dict[str, float]) -> None:
    """The winner is the algorithm with the maximum score."""
    phase_results = {
        name: PhaseResult(score=score, params={}) for name, score in results.items()
    }

    winner = select_winner(phase_results)

    assert phase_results[winner].score == max(results.values())


@settings(max_examples=200)
@given(results=_scored_results())
def test_select_winner_tie_break_is_insertion_order(
    results: dict[str, float],
) -> None:
    """On equal scores the first-inserted algorithm wins (stable tie-break)."""
    phase_results = {
        name: PhaseResult(score=score, params={}) for name, score in results.items()
    }
    best = max(results.values())
    expected = next(name for name, score in results.items() if score == best)

    assert select_winner(phase_results) == expected


@settings(max_examples=100)
@given(
    names=st.lists(
        st.sampled_from(["ridge", "lasso", "rf", "gbr"]),
        min_size=2,
        max_size=4,
        unique=True,
    )
)
def test_select_winner_ignores_insertion_of_equal_scores(names: list[str]) -> None:
    """A fully tied map resolves to the first key deterministically."""
    phase_results = {name: PhaseResult(score=1.5, params={}) for name in names}

    assert select_winner(phase_results) == names[0]


def test_select_winner_rejects_empty_results() -> None:
    """An empty result map has no winner and raises ``ValueError``."""
    with pytest.raises(ValueError, match="empty results"):
        select_winner({})
