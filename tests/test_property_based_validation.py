"""Property-based tests for the validation-strategy and split invariants.

Instead of fixed examples, Hypothesis draws ``(n_samples, n_features, n_folds)``
combinations and checks the properties the engine relies on for any admissible
input:

1. ``ceil_div`` matches true ceiling division and stays within its two bounds;
2. ``choose_validation_method`` is deterministic (idempotent) and always agrees
   with ``effective_train_size_from_decision`` / ``get_effective_train_size``;
3. ``resolve_auto_no_features_fallback`` resolves to a valid method and fold
   count for every sample/fold combination;
4. ``_effective_size_train_test`` never returns an unusable train size;
5. ``iter_splits`` yields folds whose train and validation parts are disjoint
   and whose validation rows match the reported positional indices;
6. ``make_cv`` maps the requested strategy to a concrete method consistently.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from configurable_automl_engine.common.definitions import ValidationStrategy
from configurable_automl_engine.common.validation_utils import (
    _effective_size_train_test,
    ceil_div,
    choose_validation_method,
    effective_train_size_from_decision,
    get_effective_train_size,
    resolve_auto_no_features_fallback,
)
from configurable_automl_engine.validation import (
    InvalidDataError,
    iter_splits,
    make_cv,
    norm_validation_strategy,
)


# ──────────────────────────────────────────────────────────────────────────────
#  ceil_div
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=200)
@given(
    a=st.integers(min_value=0, max_value=10_000_000),
    b=st.integers(min_value=1, max_value=10_000),
)
def test_ceil_div_matches_true_ceiling(a: int, b: int) -> None:
    """``ceil_div`` equals ``math.ceil(a / b)`` for non-negative integers."""
    result = ceil_div(a, b)

    assert result == math.ceil(a / b)
    assert result == -(-a // b)
    # Ceiling division is the smallest integer >= the exact quotient.
    assert result >= a / b
    assert result - 1 < a / b


# ──────────────────────────────────────────────────────────────────────────────
#  resolve_auto_no_features_fallback
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=200)
@given(
    n_samples=st.integers(min_value=0, max_value=100_000),
    n_folds=st.integers(min_value=-10, max_value=30),
)
def test_resolve_auto_no_features_fallback(n_samples: int, n_folds: int) -> None:
    """The P-less fallback returns a valid method and a clamped fold count."""
    method, k = resolve_auto_no_features_fallback(n_samples, n_folds)

    assert method in ("k_fold", "train_test_split")
    assert k == max(2, n_folds)
    min_required = max(4, 2 * k)
    if n_samples < min_required:
        assert method == "train_test_split"
    else:
        assert method == "k_fold"


# ──────────────────────────────────────────────────────────────────────────────
#  choose_validation_method
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=200)
@given(
    n_samples=st.integers(min_value=2, max_value=60_000),
    n_features=st.integers(min_value=1, max_value=200),
)
def test_choose_validation_method_is_deterministic(
    n_samples: int, n_features: int
) -> None:
    """The heuristic is a pure function of ``(N, P)``: same input, same output."""
    assert choose_validation_method(n_samples, n_features) == (
        choose_validation_method(n_samples, n_features)
    )


@settings(max_examples=200)
@given(
    n_samples=st.integers(min_value=2, max_value=60_000),
    n_features=st.integers(min_value=1, max_value=200),
)
def test_choose_validation_method_returns_known_shape(
    n_samples: int, n_features: int
) -> None:
    """Every decision carries a known method and a usable effective train size."""
    decision = choose_validation_method(n_samples, n_features)

    assert decision["method"] in ("LOO", "kfold", "train_test_split", "invalid")
    train_size = effective_train_size_from_decision(n_samples, decision)
    assert 0 <= train_size <= n_samples
    if decision["method"] in ("LOO", "kfold"):
        assert train_size >= 1
    if decision["method"] == "kfold":
        assert int(decision["k"]) >= 2


@settings(max_examples=200)
@given(
    n_samples=st.integers(min_value=2, max_value=60_000),
    n_features=st.integers(min_value=1, max_value=200),
    n_folds=st.integers(min_value=2, max_value=10),
)
def test_auto_train_size_is_consistent(
    n_samples: int, n_features: int, n_folds: int
) -> None:
    """``get_effective_train_size('auto')`` matches the resolved decision."""
    decision = choose_validation_method(n_samples, n_features)
    from_decision = effective_train_size_from_decision(n_samples, decision)
    from_helper = get_effective_train_size(
        n_samples, "auto", n_folds=n_folds, n_features=n_features
    )

    assert from_helper == from_decision


@settings(max_examples=100)
@given(
    n_samples=st.integers(min_value=0, max_value=1000),
    n_features=st.integers(max_value=0),
)
def test_choose_validation_method_rejects_non_positive_features(
    n_samples: int, n_features: int
) -> None:
    """A non-positive feature count is rejected with ``ValueError``."""
    with pytest.raises(ValueError, match="n_features"):
        choose_validation_method(n_samples, n_features)


@settings(max_examples=100)
@given(n_features=st.integers(min_value=1, max_value=100))
def test_choose_validation_method_invalid_below_two_samples(n_features: int) -> None:
    """Fewer than two rows cannot be validated at all."""
    for n_samples in (0, 1):
        decision = choose_validation_method(n_samples, n_features)
        assert decision["method"] == "invalid"
        assert effective_train_size_from_decision(n_samples, decision) == 0


# ──────────────────────────────────────────────────────────────────────────────
#  get_effective_train_size
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=200)
@given(
    n_total=st.integers(min_value=0, max_value=100_000),
    n_folds=st.integers(min_value=-5, max_value=30),
)
def test_effective_train_size_kfold(n_total: int, n_folds: int) -> None:
    """k-fold Neff stays within the sample and holds out at most ``ceil(N / k)``."""
    k = max(2, n_folds)
    effective = get_effective_train_size(n_total, "k_fold", n_folds=n_folds)

    assert 0 <= effective <= n_total
    # The validation part can never be larger than one fold.
    assert effective >= n_total - ceil_div(n_total, k)


@settings(max_examples=200)
@given(
    n_total=st.integers(min_value=0, max_value=50_000),
    delta=st.integers(min_value=0, max_value=50_000),
    n_folds=st.integers(min_value=2, max_value=20),
)
def test_effective_train_size_kfold_monotonic(
    n_total: int, delta: int, n_folds: int
) -> None:
    """k-fold Neff is non-decreasing in the sample size for a fixed fold count."""
    lower = get_effective_train_size(n_total, "k_fold", n_folds=n_folds)
    upper = get_effective_train_size(n_total + delta, "k_fold", n_folds=n_folds)

    assert lower <= upper


@settings(max_examples=200)
@given(n_total=st.integers(min_value=1, max_value=100_000))
def test_effective_train_size_loo(n_total: int) -> None:
    """Leave-one-out trains on ``N - 1`` rows."""
    assert get_effective_train_size(n_total, "loo") == n_total - 1


@settings(max_examples=100)
@given(n_total=st.integers(min_value=-100_000, max_value=0))
def test_effective_train_size_non_positive_rows(n_total: int) -> None:
    """A non-positive row count yields a zero effective train size."""
    assert get_effective_train_size(n_total, "k_fold") == 0
    assert get_effective_train_size(n_total, "loo") == 0
    assert get_effective_train_size(n_total, "train_test_split", test_size=0.2) == 0


@settings(max_examples=200)
@given(
    n_total=st.integers(min_value=0, max_value=100_000),
    test_size=st.floats(
        min_value=0.01, max_value=0.99, allow_nan=False, allow_infinity=False
    ),
)
def test_effective_size_train_test_fraction(n_total: int, test_size: float) -> None:
    """A fractional test size yields a usable train size within ``[1, N-1]``."""
    effective = _effective_size_train_test(n_total, test_size)

    if n_total >= 2:
        assert 1 <= effective <= n_total - 1
    else:
        assert effective == 0
    assert get_effective_train_size(
        n_total, "train_test_split", test_size=test_size
    ) == effective


@settings(max_examples=100)
@given(
    n_total=st.integers(min_value=0, max_value=100_000),
    test_size=st.integers(min_value=0, max_value=100_000),
)
def test_effective_size_train_test_absolute(n_total: int, test_size: int) -> None:
    """An integer test size is the absolute number of held-out rows."""
    expected = max(1 if n_total >= 2 else 0, n_total - test_size)
    assert _effective_size_train_test(n_total, test_size) == expected


@settings(max_examples=100)
@given(n_total=st.integers(min_value=1, max_value=1000))
def test_get_effective_train_size_unknown_strategy(n_total: int) -> None:
    """An unknown strategy string is rejected with ``ValueError``."""
    with pytest.raises(ValueError, match="Unknown validation strategy"):
        get_effective_train_size(n_total, "not_a_strategy")


# ──────────────────────────────────────────────────────────────────────────────
#  norm_validation_strategy
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(strategy=st.sampled_from([member.value for member in ValidationStrategy]))
def test_norm_validation_strategy_is_idempotent(strategy: str) -> None:
    """Normalizing a strategy string is idempotent and accepts the enum too."""
    normalized = norm_validation_strategy(strategy)
    assert norm_validation_strategy(normalized) == normalized
    assert norm_validation_strategy(ValidationStrategy(strategy)) == normalized


@settings(max_examples=100)
@given(name=st.text(min_size=1))
def test_norm_validation_strategy_lowercases(name: str) -> None:
    """Any strategy value is normalized to its lower-cased string form."""
    assert norm_validation_strategy(name) == str(name).lower()
    assert norm_validation_strategy(norm_validation_strategy(name)) == str(
        name
    ).lower()


# ──────────────────────────────────────────────────────────────────────────────
#  make_cv
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=150)
@given(
    n_samples=st.integers(min_value=2, max_value=200),
    n_folds=st.integers(min_value=2, max_value=10),
)
def test_make_cv_kfold_fallback(n_samples: int, n_folds: int) -> None:
    """Small samples fall back from k-fold to a train/test split."""
    method, cv, decision = make_cv(
        n_samples,
        validation_strategy="k_fold",
        n_folds=n_folds,
        random_state=0,
        test_size=0.2,
    )

    min_required = max(4, 2 * n_folds)
    if n_samples < min_required:
        assert method == "train_test_split"
        assert cv is None
    else:
        assert method == "k_fold"
        assert cv is not None
    assert decision is None


@settings(max_examples=150)
@given(
    n_samples=st.integers(min_value=2, max_value=60_000),
    n_features=st.integers(min_value=1, max_value=100),
)
def test_make_cv_auto_matches_decision(n_samples: int, n_features: int) -> None:
    """The resolved 'auto' method and decision agree with the pure heuristic."""
    method, _cv, decision = make_cv(
        n_samples,
        validation_strategy="auto",
        n_folds=5,
        random_state=0,
        test_size=0.2,
        n_features=n_features,
    )
    expected = choose_validation_method(n_samples, n_features)["method"]
    mapping = {"LOO": "loo", "kfold": "k_fold", "train_test_split": "train_test_split"}

    assert decision is not None
    assert method == mapping[expected]


@settings(max_examples=100)
@given(n_samples=st.integers(min_value=2, max_value=100))
def test_make_cv_auto_without_features_falls_back(n_samples: int) -> None:
    """A missing feature count resolves through the documented P-less fallback."""
    method, _cv, decision = make_cv(
        n_samples,
        validation_strategy="auto",
        n_folds=5,
        random_state=0,
        test_size=0.2,
        n_features=None,
    )
    expected_method, _k = resolve_auto_no_features_fallback(n_samples, 5)

    assert method == expected_method
    assert decision is None


@settings(max_examples=100)
@given(n_samples=st.integers(min_value=2, max_value=1000))
def test_make_cv_rejects_unknown_method(n_samples: int) -> None:
    """An unknown strategy is rejected with ``ValueError``."""
    with pytest.raises(ValueError, match="Unknown validation method"):
        make_cv(
            n_samples,
            validation_strategy="not_a_strategy",
            n_folds=5,
            random_state=0,
            test_size=0.2,
        )


# ──────────────────────────────────────────────────────────────────────────────
#  iter_splits
# ──────────────────────────────────────────────────────────────────────────────


@st.composite
def _split_case(draw: st.DrawFn) -> tuple[int, int, int]:
    """Draw ``(n_rows, n_folds, n_features)`` with a valid k-fold layout."""
    n_features = draw(st.integers(min_value=1, max_value=5))
    n_folds = draw(st.integers(min_value=2, max_value=5))
    n_rows = draw(st.integers(min_value=max(4, 2 * n_folds), max_value=60))
    return n_rows, n_folds, n_features


@settings(max_examples=100, deadline=None)
@given(case=_split_case())
def test_iter_splits_partition_and_indices(case: tuple[int, int, int]) -> None:
    """Train/validation parts are disjoint, cover all rows, and indices align."""
    n_rows, n_folds, n_features = case
    X = np.arange(n_rows * n_features, dtype=float).reshape(n_rows, n_features)
    y = np.arange(n_rows, dtype=float)

    for split in iter_splits(
        X,
        y,
        method="k_fold",
        n_folds=n_folds,
        random_state=0,
        include_indices=True,
    ):
        X_train, X_val, y_train, y_val, test_idx = split
        train_rows = {int(value) for value in X_train[:, 0] // n_features}
        val_rows = {int(value) for value in X_val[:, 0] // n_features}
        assert train_rows.isdisjoint(val_rows)
        assert train_rows | val_rows == set(range(n_rows))
        # The reported validation indices point at exactly the validation rows.
        np.testing.assert_array_equal(X[np.asarray(test_idx)], X_val)
        np.testing.assert_array_equal(y[np.asarray(test_idx)], y_val)


@settings(max_examples=60, deadline=None)
@given(n_rows=st.integers(min_value=4, max_value=50))
def test_iter_splits_auto_never_yields_overlapping_folds(n_rows: int) -> None:
    """The resolved 'auto' strategy yields disjoint, non-empty validation folds."""
    X = np.arange(n_rows, dtype=float).reshape(-1, 1)
    y = np.arange(n_rows, dtype=float)

    for split in iter_splits(
        X,
        y,
        method="auto",
        n_folds=5,
        random_state=0,
        include_indices=True,
    ):
        X_train, X_val, _y_train, _y_val, test_idx = split
        train_rows = {int(value) for value in np.asarray(X_train).reshape(-1)}
        val_rows = {int(value) for value in np.asarray(X_val).reshape(-1)}
        assert val_rows
        assert train_rows.isdisjoint(val_rows)
        assert val_rows == {int(value) for value in np.asarray(test_idx).reshape(-1)}


@settings(max_examples=60, deadline=None)
@given(n_rows=st.integers(min_value=1, max_value=30))
def test_iter_splits_rejects_length_mismatch(n_rows: int) -> None:
    """X and y of different lengths are rejected with ``InvalidDataError``."""
    X = np.zeros((n_rows, 1), dtype=float)
    y = np.zeros(n_rows + 1, dtype=float)

    with pytest.raises(InvalidDataError, match="mismatch"):
        list(iter_splits(X, y, method="k_fold", n_folds=2, random_state=0))


def test_iter_splits_rejects_empty_frame() -> None:
    """An empty feature frame is rejected before any split is attempted."""
    empty = pd.DataFrame({"a": []})
    with pytest.raises(ValueError):
        list(iter_splits(empty, method="k_fold", n_folds=2))
