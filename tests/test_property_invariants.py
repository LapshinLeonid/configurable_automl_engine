"""Property-based tests for the core numerical and split invariants.

The tests use Hypothesis to search a wide input space for counterexamples to
four properties the engine relies on:

1. the target transformation round trip (``inverse_transform(transform(y))``
   restores ``y``) for every explicit method and for the fold-local ``auto``
   wrapper;
2. winsorization is idempotent — clipping an already clipped matrix changes
   nothing;
3. validation folds partition the rows: every fold's train and validation
   parts are disjoint and the folds together cover every row;
4. the BBC-CV estimate does not exceed the optimistic best-trial validation
   score of the same out-of-fold predictions.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from configurable_automl_engine.common.definitions import TargetTransform
from configurable_automl_engine.common.metrics import (
    bbc_cv_score,
    get_scorer_object,
    pooled_scorer_value,
)
from configurable_automl_engine.preprocessing.outliers import Winsorizer
from configurable_automl_engine.preprocessing.target_transform import (
    AutoTargetTransformer,
    TargetTransformer,
)
from configurable_automl_engine.validation import iter_splits, repeat_index_of


# ──────────────────────────────────────────────────────────────────────────────
#  1. Target transformation round trip
# ──────────────────────────────────────────────────────────────────────────────


@st.composite
def _target_values(draw: st.DrawFn, method: str) -> np.ndarray:
    """Draw a non-constant target in the domain of ``method``.

    The values span enough orders of magnitude to keep the power-transform
    inverse numerically well conditioned: a near-constant target makes the
    standardized Box-Cox forward values collapse onto zero and amplifies the
    rounding error of the inverse.
    """
    n = draw(st.integers(min_value=5, max_value=25))
    if method == "boxcox":
        exponents = draw(
            st.lists(
                st.floats(
                    min_value=np.log(0.5),
                    max_value=np.log(100.0),
                    allow_nan=False,
                    allow_infinity=False,
                    width=64,
                ),
                min_size=n,
                max_size=n,
                unique=True,
            )
        )
        values = np.exp(np.asarray(exponents, dtype=float))
    elif method == "log1p":
        values = np.asarray(
            draw(
                st.lists(
                    st.floats(
                        min_value=-0.99,
                        max_value=100.0,
                        allow_nan=False,
                        allow_infinity=False,
                        width=64,
                    ),
                    min_size=n,
                    max_size=n,
                    unique=True,
                )
            ),
            dtype=float,
        )
    else:
        values = np.asarray(
            draw(
                st.lists(
                    st.floats(
                        min_value=-100.0,
                        max_value=100.0,
                        allow_nan=False,
                        allow_infinity=False,
                        width=64,
                    ),
                    min_size=n,
                    max_size=n,
                    unique=True,
                )
            ),
            dtype=float,
        )
    return values.reshape(-1, 1)


@pytest.mark.parametrize("method", ["log1p", "boxcox", "yeo-johnson"])
@settings(max_examples=100, deadline=None)
@given(data=st.data())
def test_target_transform_round_trip(method: str, data: st.DataObject) -> None:
    """``inverse_transform(transform(y))`` restores the fitted target."""
    y = data.draw(_target_values(method))
    transformer = TargetTransformer(method=method).fit(y)

    transformed = transformer.transform(y)
    restored = transformer.inverse_transform(transformed)

    assert transformed.shape == y.shape
    assert restored.shape == y.shape
    np.testing.assert_allclose(restored, y, rtol=1e-6, atol=1e-9)


@st.composite
def _auto_target_values(draw: st.DrawFn) -> np.ndarray:
    """Draw a spread-out target that exercises every ``auto`` resolution."""
    n = draw(st.integers(min_value=8, max_value=30))
    skewed = draw(st.booleans())
    if skewed:
        exponents = draw(
            st.lists(
                st.floats(
                    min_value=np.log(0.5),
                    max_value=np.log(100.0),
                    allow_nan=False,
                    allow_infinity=False,
                    width=64,
                ),
                min_size=n,
                max_size=n,
                unique=True,
            )
        )
        values = np.exp(np.asarray(exponents, dtype=float))
    else:
        values = np.asarray(
            draw(
                st.lists(
                    st.floats(
                        min_value=-20.0,
                        max_value=20.0,
                        allow_nan=False,
                        allow_infinity=False,
                        width=64,
                    ),
                    min_size=n,
                    max_size=n,
                    unique=True,
                )
            ),
            dtype=float,
        )
    return values.reshape(-1, 1)


@settings(max_examples=100, deadline=None)
@given(y=_auto_target_values())
def test_auto_target_transform_round_trip(y: np.ndarray) -> None:
    """The fold-local ``auto`` wrapper round-trips for the method it resolves."""
    transformer = AutoTargetTransformer().fit(y)

    restored = transformer.inverse_transform(transformer.transform(y))

    assert transformer.resolved_method_ in (
        TargetTransform.none,
        TargetTransform.log1p,
        TargetTransform.yeo_johnson,
    )
    np.testing.assert_allclose(restored, y, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        # Symmetric target: |skew| is 0, below the auto threshold.
        ([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], TargetTransform.none),
        # Strongly right-skewed positive target with min(y) > -1.
        ([0.5, 0.7, 1.0, 2.0, 4.0, 8.0, 16.0, 100.0], TargetTransform.log1p),
        # Strongly left-skewed target with min(y) <= -1: the |skew| rule
        # selects yeo-johnson because log1p is outside its domain.
        ([-1000.0, -10.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0], TargetTransform.yeo_johnson),
    ],
)
def test_auto_target_transform_resolves_every_branch(
    values: list[float], expected: TargetTransform
) -> None:
    """The ``auto`` wrapper reaches and round-trips every resolved method."""
    y = np.asarray(values, dtype=float).reshape(-1, 1)
    transformer = AutoTargetTransformer().fit(y)

    assert transformer.resolved_method_ is expected
    restored = transformer.inverse_transform(transformer.transform(y))

    np.testing.assert_allclose(restored, y, rtol=1e-6, atol=1e-9)


# ──────────────────────────────────────────────────────────────────────────────
#  2. Winsorization idempotency
# ──────────────────────────────────────────────────────────────────────────────


@st.composite
def _matrix(draw: st.DrawFn, n_cols: int | None = None) -> np.ndarray:
    """Draw a 2-D float matrix with optional ``NaN`` entries."""
    n_rows = draw(st.integers(min_value=1, max_value=20))
    if n_cols is None:
        n_cols = draw(st.integers(min_value=1, max_value=4))
    flat = np.asarray(
        draw(
            st.lists(
                st.floats(
                    min_value=-1e6,
                    max_value=1e6,
                    allow_nan=False,
                    allow_infinity=False,
                    width=64,
                ),
                min_size=n_rows * n_cols,
                max_size=n_rows * n_cols,
            )
        ),
        dtype=float,
    )
    nan_mask = np.asarray(
        draw(
            st.lists(
                st.booleans(),
                min_size=n_rows * n_cols,
                max_size=n_rows * n_cols,
            )
        ),
        dtype=bool,
    )
    flat[nan_mask] = np.nan
    return flat.reshape(n_rows, n_cols)


@st.composite
def _fit_eval_matrices(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Draw a fit matrix and an evaluation matrix with the same columns."""
    n_cols = draw(st.integers(min_value=1, max_value=4))
    fit_X = draw(_matrix(n_cols=n_cols))
    eval_X = draw(_matrix(n_cols=n_cols))
    return fit_X, eval_X


@pytest.mark.parametrize("method", ["quantile", "iqr"])
@settings(max_examples=100, deadline=None)
@given(matrices=_fit_eval_matrices())
def test_winsorizer_is_idempotent(
    method: str, matrices: tuple[np.ndarray, np.ndarray]
) -> None:
    """Transforming an already winsorized matrix is a no-op."""
    fit_X, eval_X = matrices
    if method == "quantile":
        winsorizer = Winsorizer(
            method=method,
            lower_quantile=0.1,
            upper_quantile=0.9,
        )
    else:
        winsorizer = Winsorizer(method=method, iqr_multiplier=1.5)
    winsorizer.fit(fit_X)

    once = winsorizer.transform(eval_X)
    twice = winsorizer.transform(once)

    # NaN positions pass through unchanged.
    np.testing.assert_array_equal(np.isnan(once), np.isnan(eval_X))
    # Every finite output respects the bounds learned in fit; this fails if
    # clipping is removed.
    finite = ~np.isnan(eval_X)
    lower = np.broadcast_to(winsorizer.lower_bounds_, once.shape)
    upper = np.broadcast_to(winsorizer.upper_bounds_, once.shape)
    assert np.all(once[finite] >= lower[finite])
    assert np.all(once[finite] <= upper[finite])

    np.testing.assert_allclose(once, twice, rtol=0.0, atol=0.0, equal_nan=True)


# ──────────────────────────────────────────────────────────────────────────────
#  3. Validation folds partition the rows
# ──────────────────────────────────────────────────────────────────────────────


@st.composite
def _kfold_case(draw: st.DrawFn) -> tuple[int, int, int]:
    """Draw ``(n_rows, n_folds, n_repeats)`` with a valid k-fold layout."""
    n_rows = draw(st.integers(min_value=4, max_value=40))
    max_folds = min(5, n_rows // 2)
    n_folds = draw(st.integers(min_value=2, max_value=max_folds))
    n_repeats = draw(st.integers(min_value=1, max_value=2))
    return n_rows, n_folds, n_repeats


def _split_positions(X_train: np.ndarray, X_val: np.ndarray, test_idx: np.ndarray, n_rows: int) -> tuple[set[int], set[int]]:
    """Recover train/validation row positions from a positional-index matrix."""
    train_positions = {int(value) for value in np.asarray(X_train).reshape(-1)}
    val_positions = {int(value) for value in np.asarray(X_val).reshape(-1)}
    assert val_positions == {int(value) for value in np.asarray(test_idx).reshape(-1)}
    assert all(0 <= position < n_rows for position in train_positions | val_positions)
    return train_positions, val_positions


@settings(max_examples=75, deadline=None)
@given(case=_kfold_case())
def test_kfold_folds_partition_rows(case: tuple[int, int, int]) -> None:
    """K-fold train and validation parts are disjoint and cover every row."""
    n_rows, n_folds, n_repeats = case
    X = np.arange(n_rows, dtype=float).reshape(-1, 1)
    y = np.arange(n_rows, dtype=float)

    folds_by_repeat: dict[int, list[tuple[set[int], set[int]]]] = {}
    for split in iter_splits(
        X,
        y,
        method="k_fold",
        n_folds=n_folds,
        random_state=0,
        include_indices=True,
        n_repeats=n_repeats,
    ):
        X_train, X_val, _y_train, _y_val, test_idx = split
        train_positions, val_positions = _split_positions(
            X_train, X_val, test_idx, n_rows
        )
        assert train_positions.isdisjoint(val_positions)
        assert val_positions
        folds_by_repeat.setdefault(repeat_index_of(split), []).append(
            (train_positions, val_positions)
        )

    all_rows = set(range(n_rows))
    assert set(folds_by_repeat) == set(range(n_repeats))
    for folds in folds_by_repeat.values():
        assert len(folds) == n_folds
        validation_sets = [val for _train, val in folds]
        for i, first in enumerate(validation_sets):
            for second in validation_sets[i + 1 :]:
                assert first.isdisjoint(second)
        assert set().union(*validation_sets) == all_rows
        for train_positions, val_positions in folds:
            assert train_positions | val_positions == all_rows


@settings(max_examples=50, deadline=None)
@given(n_rows=st.integers(min_value=2, max_value=25))
def test_loo_folds_partition_rows(n_rows: int) -> None:
    """Leave-one-out folds are disjoint and cover every row exactly once."""
    X = np.arange(n_rows, dtype=float).reshape(-1, 1)
    y = np.arange(n_rows, dtype=float)

    validation_sets: list[set[int]] = []
    for split in iter_splits(
        X,
        y,
        method="loo",
        random_state=0,
        include_indices=True,
    ):
        X_train, X_val, _y_train, _y_val, test_idx = split
        train_positions, val_positions = _split_positions(
            X_train, X_val, test_idx, n_rows
        )
        assert len(val_positions) == 1
        assert len(train_positions) == n_rows - 1
        assert train_positions.isdisjoint(val_positions)
        validation_sets.append(val_positions)

    assert len(validation_sets) == n_rows
    assert set().union(*validation_sets) == set(range(n_rows))


# ──────────────────────────────────────────────────────────────────────────────
#  4. BBC-CV does not exceed the optimistic best-trial score
# ──────────────────────────────────────────────────────────────────────────────


@st.composite
def _oof_case(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Draw a target and a matrix of noisy out-of-fold predictions.

    Every value comes from an integer grid scaled by ``0.1``. Each candidate is
    built from a distinct non-zero bias plus a small per-row jitter, so the
    candidates are guaranteed to differ on every row and to carry a genuine
    error. This keeps the BBC-CV bootstrap well defined without relying on a
    filtered ``st.floats`` draw, whose tiny subnormal magnitudes can collapse
    the disagreements to zero.
    """
    n_rows = draw(st.integers(min_value=25, max_value=45))
    n_configs = draw(st.integers(min_value=2, max_value=4))
    y = (
        np.asarray(
            draw(
                st.lists(
                    st.integers(min_value=-30, max_value=30),
                    min_size=n_rows,
                    max_size=n_rows,
                    unique=True,
                )
            ),
            dtype=float,
        )
        / 10.0
    )
    biases = draw(
        st.lists(
            st.sampled_from([-8, -4, 4, 8]),
            min_size=n_configs,
            max_size=n_configs,
            unique=True,
        )
    )
    predictions = []
    for bias in biases:
        jitter = (
            np.asarray(
                draw(
                    st.lists(
                        st.integers(min_value=-1, max_value=1),
                        min_size=n_rows,
                        max_size=n_rows,
                    )
                ),
                dtype=float,
            )
            / 10.0
        )
        predictions.append(y + bias / 10.0 + jitter)
    oof = np.vstack(predictions)
    return y, oof


@pytest.mark.parametrize("metric", ["rmse", "mse", "mae", "r2", "nrmse"])
@settings(
    max_examples=60,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)
@given(case=_oof_case())
def test_bbc_score_does_not_exceed_best_trial_score(
    metric: str, case: tuple[np.ndarray, np.ndarray]
) -> None:
    """The bias-corrected estimate is not better than the optimistic winner.

    The bootstrap estimate is a finite-sample average of out-of-bag scores on
    subsets, so the strictly concave error metrics (RMSE, NRMSE) may deviate
    from the full-sample winner by a small Monte-Carlo amount. The tolerance is
    a fraction of the winner's own score, so it scales with the metric while
    staying far below the systematic optimism the estimate has to correct.
    """
    y, oof = case
    scorer = get_scorer_object(metric)
    best_trial = max(
        pooled_scorer_value(
            scorer, y, oof[config], expected=np.ones(y.shape[0], dtype=bool)
        )
        for config in range(oof.shape[0])
    )

    bbc = bbc_cv_score(scorer, y, oof, n_bootstrap=500, random_state=0)
    # 5% of the winner's own score bounds the Monte-Carlo deviation while
    # staying well below the systematic optimism the correction removes.
    tolerance = 0.05 * abs(best_trial) + 1e-3

    assert np.isfinite(bbc)
    assert bbc <= best_trial + tolerance


@pytest.mark.parametrize("metric", ["rmse", "mse", "mae", "r2", "nrmse"])
def test_bbc_score_corrects_selection_optimism(metric: str) -> None:
    """The bias correction is sizable: BBC-CV is worse than the optimistic winner.

    A per-example non-exceedance bound alone also accepts an implementation
    that returns the optimistic best-trial score unchanged. Averaging the
    ``best_trial - bbc`` gap over several independent draws catches that
    regression: the true bias correction is strictly positive and, for these
    generators, well above the Monte-Carlo noise.
    """
    rng = np.random.default_rng(20241129)
    scorer = get_scorer_object(metric)
    gaps = []
    for trial in range(8):
        n_rows = 40
        n_configs = 4
        y = rng.uniform(-3.0, 3.0, n_rows)
        oof = np.vstack(
            [y + rng.uniform(-1.0, 1.0, n_rows) for _ in range(n_configs)]
        )
        best_trial = max(
            pooled_scorer_value(
                scorer, y, oof[config], expected=np.ones(y.shape[0], dtype=bool)
            )
            for config in range(n_configs)
        )
        bbc = bbc_cv_score(scorer, y, oof, n_bootstrap=500, random_state=trial)
        gaps.append(best_trial - bbc)

    mean_gap = float(np.mean(gaps))
    assert mean_gap > 1e-3
