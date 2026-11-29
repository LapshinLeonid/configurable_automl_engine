"""Fast, behaviour-oriented tests for the mutation suite of ``common.bbc_cv``.

The tests deliberately recompute the expected values from the metric
definition instead of mirroring the implementation, so a mutated operator or
branch changes the observable result.
"""

from __future__ import annotations

import logging
import re

import numpy as np
import pytest
from sklearn.metrics import make_scorer, median_absolute_error

from configurable_automl_engine.common import bbc_cv as bbc_cv_module
from configurable_automl_engine.common.bbc_cv import (
    _bbc_mean_oob,
    _columnwise_raw_values,
    bbc_cv_score,
)
from configurable_automl_engine.common.metrics import get_scorer_object

Y = np.array([0.0, 1.0, 2.0, 3.0])


def _raw_metric_value(metric: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Evaluate a metric directly from its definition, with a raw sign."""
    error = y_true - y_pred
    if metric == "mae":
        return -float(np.mean(np.abs(error)))
    mse = float(np.mean(error**2))
    if metric == "mse":
        return -mse
    rmse = float(np.sqrt(mse))
    if metric == "rmse":
        return -rmse
    if metric == "nrmse":
        return -(rmse / float(np.max(y_true) - np.min(y_true)))
    ss_res = float(np.sum(error**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - ss_res / ss_tot


@pytest.mark.parametrize("metric", ["mae", "mse", "rmse", "nrmse", "r2"])
def test_columnwise_vectorized_metrics_match_definitions(metric: str) -> None:
    preds = np.column_stack([Y, Y + 1.0, np.full(Y.shape[0], 1.0)])
    values = _columnwise_raw_values(get_scorer_object(metric), Y, preds)
    expected = [_raw_metric_value(metric, Y, preds[:, col]) for col in range(3)]
    np.testing.assert_allclose(values, expected, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("metric", ["mae", "mse", "rmse", "nrmse", "r2"])
def test_columnwise_masks_non_finite_pairs_per_column(metric: str) -> None:
    y = np.array([0.0, np.nan, 2.0, 3.0])
    preds = np.column_stack(
        [
            [0.0, 100.0, 2.0, 3.0],
            [np.nan, 100.0, 3.0, 4.0],
            [np.inf, 100.0, 1.0, 2.0],
        ]
    )
    values = _columnwise_raw_values(get_scorer_object(metric), y, preds)
    # The NaN target removes row 1 from every column.
    np.testing.assert_allclose(
        values[0], _raw_metric_value(metric, y[[0, 2, 3]], preds[[0, 2, 3], 0])
    )
    # Column 1 additionally loses row 0 (NaN prediction), column 2 row 0 (inf).
    np.testing.assert_allclose(
        values[1], _raw_metric_value(metric, y[[2, 3]], preds[[2, 3], 1])
    )
    np.testing.assert_allclose(
        values[2], _raw_metric_value(metric, y[[2, 3]], preds[[2, 3], 2])
    )


@pytest.mark.parametrize("metric", ["mae", "mse", "rmse", "nrmse", "r2"])
def test_columnwise_all_nan_column_is_nan(metric: str) -> None:
    preds = np.column_stack([Y + 1.0, np.full(Y.shape[0], np.nan)])
    values = _columnwise_raw_values(get_scorer_object(metric), Y, preds)
    assert np.isfinite(values[0])
    assert np.isnan(values[1])


def test_columnwise_nrmse_and_r2_constant_target_semantics() -> None:
    y = np.full(5, 2.0)
    preds = np.column_stack([y, y + 1.0])

    nrmse = _columnwise_raw_values(get_scorer_object("nrmse"), y, preds)
    assert nrmse[0] == 0.0
    assert np.isneginf(nrmse[1])

    r2 = _columnwise_raw_values(get_scorer_object("r2"), y, preds)
    np.testing.assert_allclose(r2, [1.0, 0.0])


def test_columnwise_nrmse_uses_per_column_valid_range() -> None:
    y = np.array([0.0, 10.0, 2.0, 3.0])
    preds = np.column_stack(
        [
            [1.0, 11.0, np.nan, np.nan],
            [np.nan, np.nan, 3.0, 4.0],
        ]
    )
    values = _columnwise_raw_values(get_scorer_object("nrmse"), y, preds)
    assert values[0] == pytest.approx(-0.1)
    assert values[1] == pytest.approx(-1.0)


def test_columnwise_nrmse_span_boundary_is_normalized() -> None:
    y = np.array([0.0, 1e-6])
    preds = np.column_stack([y + 1e-6, y + 0.5])
    values = _columnwise_raw_values(get_scorer_object("nrmse"), y, preds)
    np.testing.assert_allclose(values, [-1.0, -0.5 / 1e-6])


def test_columnwise_generic_scorer_fallback() -> None:
    preds = np.column_stack([Y + 1.0, Y + 2.0])
    scorer = make_scorer(median_absolute_error, greater_is_better=False)
    values = _columnwise_raw_values(scorer, Y, preds)
    np.testing.assert_allclose(values, [-1.0, -2.0])


def test_columnwise_generic_scorer_failure_yields_nan() -> None:
    def fragile(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        if np.any(y_pred == 999.0):
            raise ValueError("cannot score")
        return float(np.mean(np.abs(y_true - y_pred)))

    preds = np.column_stack([[999.0, 999.0, 999.0, 999.0], Y + 1.0])
    values = _columnwise_raw_values(
        make_scorer(fragile, greater_is_better=False), Y, preds
    )
    assert np.isnan(values[0])
    assert values[1] == -1.0


def test_bbc_cv_score_r2_of_exact_winner_is_one() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    oof = np.vstack([y, y + 3.0])
    assert bbc_cv_score(get_scorer_object("r2"), y, oof, n_bootstrap=20, random_state=0) == pytest.approx(1.0)


def test_bbc_cv_score_r2_normalizes_by_full_target_variance() -> None:
    y = np.linspace(0.0, 9.0, 40)
    oof = np.vstack([y + 1.0, y + 5.0])
    value = bbc_cv_score(
        get_scorer_object("r2"), y, oof, n_bootstrap=25, random_state=1
    )
    assert value == pytest.approx(1.0 - 1.0 / float(np.var(y)))


def test_bbc_cv_score_r2_normalizes_low_variance_target() -> None:
    y = np.linspace(0.0, 0.1, 20)
    oof = np.vstack([y + 1.0, y + 5.0])
    value = bbc_cv_score(
        get_scorer_object("r2"), y, oof, n_bootstrap=25, random_state=1
    )
    assert float(np.var(y)) < 1.0
    assert value == pytest.approx(1.0 - 1.0 / float(np.var(y)))


def test_bbc_cv_score_nrmse_normalizes_by_full_target_range() -> None:
    y = np.linspace(0.0, 9.0, 40)
    oof = np.vstack([y + 1.0, y + 5.0])
    value = bbc_cv_score(
        get_scorer_object("nrmse"), y, oof, n_bootstrap=25, random_state=2
    )
    assert value == pytest.approx(-1.0 / 9.0)


def test_bbc_cv_score_nrmse_span_boundary_is_finite() -> None:
    y = np.array([0.0, 1e-6])
    oof = np.vstack([y + 1e-6, y + 0.5])
    value = bbc_cv_score(
        get_scorer_object("nrmse"), y, oof, n_bootstrap=1, random_state=0
    )
    assert value == pytest.approx(-1.0)


def test_bbc_cv_score_nrmse_constant_target_exact_is_zero() -> None:
    y = np.full(20, 3.0)
    oof = np.vstack([y, y + 1.0])
    assert bbc_cv_score(
        get_scorer_object("nrmse"), y, oof, n_bootstrap=5, random_state=0
    ) == pytest.approx(0.0)


def test_bbc_cv_score_nrmse_constant_target_non_exact_raises() -> None:
    y = np.full(20, 3.0)
    oof = np.vstack([y + 1.0, y + 2.0])
    message = (
        "BBC-CV for NRMSE is undefined on a constant target: the target range "
        "0 is below 1e-6, so the normalization is undefined unless a "
        "configuration predicts the target exactly, and no configuration did. "
        "Use R² or a metric that does not normalize by the target range, or "
        "supply a target with a larger range."
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        bbc_cv_score(get_scorer_object("nrmse"), y, oof, n_bootstrap=5, random_state=0)


def test_bbc_cv_score_r2_constant_target_selects_exact_configuration() -> None:
    y = np.full(20, 3.0)
    oof = np.vstack([y, y + 1.0])
    assert bbc_cv_score(
        get_scorer_object("r2"), y, oof, n_bootstrap=10, random_state=0
    ) == pytest.approx(1.0)


def test_bbc_cv_score_is_deterministic_for_a_seed() -> None:
    rng = np.random.default_rng(3)
    y = rng.normal(size=30)
    oof = y[None, :] + rng.normal(size=(4, 30))
    first = bbc_cv_score(get_scorer_object("mae"), y, oof, n_bootstrap=10, random_state=7)
    second = bbc_cv_score(get_scorer_object("mae"), y, oof, n_bootstrap=10, random_state=7)
    assert first == second


def test_bbc_cv_score_accepts_two_dimensional_target() -> None:
    y = np.arange(10.0).reshape(-1, 1)
    oof = np.vstack([y.ravel(), y.ravel() + 1.0])
    assert bbc_cv_score(
        get_scorer_object("mae"), y, oof, n_bootstrap=5
    ) == pytest.approx(0.0)


def test_bbc_cv_score_converts_numeric_strings_to_float() -> None:
    y = ["0", "1", "2", "3", "4"]
    oof = [
        ["0", "1", "2", "3", "4"],
        ["1", "2", "3", "4", "5"],
    ]
    assert bbc_cv_score(
        get_scorer_object("mae"), y, oof, n_bootstrap=5, random_state=0
    ) == pytest.approx(0.0)


def test_bbc_cv_score_drops_rows_missing_in_a_configuration() -> None:
    y = np.arange(5.0)
    oof = np.vstack([y, y + 1.0])
    oof[0, 4] = np.nan
    value = bbc_cv_score(
        get_scorer_object("mae"), y, oof, n_bootstrap=10, random_state=0
    )
    assert value == pytest.approx(0.0)


@pytest.mark.parametrize("time_budget", [0, 0.5, 10.0])
def test_bbc_cv_score_accepts_non_negative_time_budget(time_budget: float) -> None:
    y = np.arange(10.0)
    oof = np.vstack([y, y + 1.0])
    assert bbc_cv_score(
        get_scorer_object("mae"),
        y,
        oof,
        n_bootstrap=2,
        random_state=0,
        time_budget=time_budget,
    ) == pytest.approx(0.0)


def test_bbc_cv_score_collapses_duplicate_configurations() -> None:
    y = np.linspace(0.0, 9.0, 20)
    oof = np.vstack([y + 1.0, y + 1.0, y + 4.0])
    value = bbc_cv_score(
        get_scorer_object("mae"), y, oof, n_bootstrap=10, random_state=0
    )
    assert value == pytest.approx(-1.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        (
            {"oof_matrix": np.zeros(5)},
            "BBC-CV needs an OOF matrix of shape (n_configurations, 5); got (5,).",
        ),
        (
            {"oof_matrix": np.zeros((0, 5))},
            "BBC-CV needs an OOF matrix of shape (n_configurations, 5); got (0, 5).",
        ),
        (
            {"oof_matrix": np.zeros((2, 4))},
            "BBC-CV needs an OOF matrix of shape (n_configurations, 5); got (2, 4).",
        ),
        ({"n_bootstrap": 0}, "n_bootstrap must be >= 1; got 0."),
        ({"time_budget": -1.0}, "time_budget must be >= 0; got -1.0."),
    ],
)
def test_bbc_cv_score_rejects_invalid_arguments(
    kwargs: dict[str, object], message: str
) -> None:
    y = np.arange(5.0)
    oof = np.vstack([y, y + 1.0])
    kwargs.setdefault("oof_matrix", oof)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        bbc_cv_score(get_scorer_object("mae"), y, **kwargs)  # type: ignore[arg-type]


def test_bbc_cv_score_needs_two_common_rows() -> None:
    y = np.array([0.0, 1.0, 2.0])
    oof = np.array(
        [
            [0.0, 1.0, np.nan],
            [np.nan, 1.0, 2.0],
        ]
    )
    message = "BBC-CV needs at least 2 usable rows; got 1."
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        bbc_cv_score(get_scorer_object("mae"), y, oof)


@pytest.mark.parametrize(
    "metric",
    ["r2", "nrmse", "mae"],
)
def test_bbc_cv_score_forwards_bootstrap_parameters(
    monkeypatch: pytest.MonkeyPatch, metric: str
) -> None:
    captured: dict[str, object] = {}

    def fake_mean_oob(
        scorer: object,
        y: np.ndarray,
        preds: np.ndarray,
        n_bootstrap: int,
        random_state: int | None,
        time_budget: float | None,
    ) -> float:
        del scorer, y, preds
        captured.update(
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            time_budget=time_budget,
        )
        return 1.0

    monkeypatch.setattr(bbc_cv_module, "_bbc_mean_oob", fake_mean_oob)
    y = np.linspace(0.0, 9.0, 10)
    oof = np.vstack([y, y + 1.0])
    bbc_cv_score(
        get_scorer_object(metric),
        y,
        oof,
        n_bootstrap=4,
        random_state=123,
        time_budget=45.0,
    )
    assert captured == {
        "n_bootstrap": 4,
        "random_state": 123,
        "time_budget": 45.0,
    }


def test_bbc_cv_score_forwards_parameters_on_constant_target_nrmse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_mean_oob(
        scorer: object,
        y: np.ndarray,
        preds: np.ndarray,
        n_bootstrap: int,
        random_state: int | None,
        time_budget: float | None,
    ) -> float:
        del scorer, y, preds
        captured.update(
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            time_budget=time_budget,
        )
        return 0.0

    monkeypatch.setattr(bbc_cv_module, "_bbc_mean_oob", fake_mean_oob)
    y = np.full(10, 3.0)
    oof = np.vstack([y, y + 1.0])
    bbc_cv_score(
        get_scorer_object("nrmse"),
        y,
        oof,
        n_bootstrap=3,
        random_state=77,
        time_budget=15.0,
    )
    assert captured == {
        "n_bootstrap": 3,
        "random_state": 77,
        "time_budget": 15.0,
    }


class _SequenceRng:
    """Deterministic stand-in for ``np.random.default_rng``."""

    def __init__(self, draws: list[np.ndarray]) -> None:
        self._draws = list(draws)

    def integers(self, low: int, high: int, size: int) -> np.ndarray:
        assert low == 0
        assert high == size
        return self._draws.pop(0)


def test_bbc_mean_oob_breaks_selection_ties_toward_first_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = np.arange(6.0)
    preds = np.column_stack(
        [
            y + np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
            y + np.array([0.0, 0.0, 0.0, 0.0, 100.0, 100.0]),
        ]
    )
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng([np.array([0, 1, 2, 3])]),
    )
    value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 1, 0)
    assert value == pytest.approx(-1.0)


def test_bbc_mean_oob_selects_the_best_configuration_not_the_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = np.arange(6.0)
    preds = np.column_stack(
        [
            y + np.array([10.0, 10.0, 10.0, 10.0, 100.0, 100.0]),
            y + np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0]),
        ]
    )
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng([np.array([0, 1, 2, 3])]),
    )
    value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 1, 0)
    assert value == pytest.approx(-1.0)


def test_bbc_mean_oob_skips_empty_out_of_bag_draw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = np.arange(4.0)
    preds = np.column_stack([y, y + 10.0])
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng(
            [np.array([0, 1, 2, 3]), np.array([0, 1, 2])]
        ),
    )
    value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 2, 0)
    assert value == pytest.approx(0.0)


def test_bbc_mean_oob_rejects_only_empty_out_of_bag_draws(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = np.arange(4.0)
    preds = np.column_stack([y, y + 10.0])
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng([np.array([0, 1, 2, 3])]),
    )
    message = "BBC-CV: no bootstrap resample produced a finite score."
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _bbc_mean_oob(get_scorer_object("mae"), y, preds, 1, 0)


def test_bbc_mean_oob_skips_non_finite_in_bag_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = np.arange(4.0)
    preds = np.column_stack([y, y + 10.0])
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng([np.array([0, 1, 2])]),
    )
    inf_scorer = make_scorer(lambda yt, yp: float("-inf"), greater_is_better=False)
    message = "BBC-CV: no bootstrap resample produced a finite score."
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _bbc_mean_oob(inf_scorer, y, preds, 1, 0)


def test_bbc_mean_oob_continues_after_non_finite_in_bag_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = np.arange(6.0)
    preds = np.column_stack([y, y + 10.0])

    def scorer_func(yt: np.ndarray, yp: np.ndarray) -> float:
        del yp
        if len(yt) == 4 and np.array_equal(yt, np.arange(4.0)):
            return float("inf")
        return -1.0

    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng(
            [np.array([0, 1, 2, 3]), np.array([0, 1, 2])]
        ),
    )
    value = _bbc_mean_oob(
        make_scorer(scorer_func, greater_is_better=False), y, preds, 2, 0
    )
    assert value == pytest.approx(1.0)


def test_bbc_mean_oob_skips_non_finite_out_of_bag_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = np.arange(4.0)
    preds = np.column_stack([y, y + 10.0])

    def scorer_func(yt: np.ndarray, yp: np.ndarray) -> float:
        del yp
        if len(yt) < 2:
            return float("inf")
        return -1.0

    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng(
            [np.array([0, 1, 2]), np.array([0, 1, 2])]
        ),
    )
    message = "BBC-CV: no bootstrap resample produced a finite score."
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        _bbc_mean_oob(
            make_scorer(scorer_func, greater_is_better=False), y, preds, 2, 0
        )


def test_bbc_mean_oob_returns_mean_of_resamples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    y = np.arange(6.0)
    preds = np.column_stack(
        [
            y + np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            y + np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        ]
    )
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng(
            [np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])]
        ),
    )
    value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 2, 0)
    # The first configuration wins both times: OOB rows 4,5 carry error 1.
    assert value == pytest.approx(-1.0)


def test_bbc_mean_oob_stops_at_time_budget_and_warns(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    y = np.arange(4.0)
    preds = np.column_stack([y, y + 10.0])
    clock = iter([0.0, 100.0, 100.0, 100.0])
    monkeypatch.setattr(bbc_cv_module.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng(
            [np.array([0, 1, 2]), np.array([0, 1, 2]), np.array([0, 1, 2])]
        ),
    )
    with caplog.at_level(logging.WARNING):
        value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 5, 0, 10.0)
    assert value == pytest.approx(0.0)
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "BBC-CV: bootstrap time budget of 10s exhausted after 1 of 5 "
        "completed resamples; the estimate uses them."
    ) in messages


def test_bbc_mean_oob_zero_budget_means_no_limit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    y = np.arange(4.0)
    preds = np.column_stack([y, y + 10.0])
    clock = iter([0.0, 1e9, 1e9, 1e9])
    monkeypatch.setattr(bbc_cv_module.time, "monotonic", lambda: next(clock))
    with caplog.at_level(logging.WARNING):
        value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 3, 0, 0.0)
    assert np.isfinite(value)
    assert not any("time budget" in record.message for record in caplog.records)


def test_bbc_mean_oob_budget_is_inclusive_of_deadline(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    y = np.arange(6.0)
    preds = np.column_stack(
        [
            y + np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            y + np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        ]
    )
    clock = iter([0.0, 10.0, 10.0])
    monkeypatch.setattr(bbc_cv_module.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng(
            [np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])]
        ),
    )
    with caplog.at_level(logging.WARNING):
        value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 3, 0, 10.0)
    assert value == pytest.approx(-1.0)
    assert any("time budget" in record.message for record in caplog.records)


def test_bbc_mean_oob_small_positive_budget_is_enforced(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    y = np.arange(6.0)
    preds = np.column_stack(
        [
            y + np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            y + np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        ]
    )
    clock = iter([0.0, 1.0, 1.0, 1.0])
    monkeypatch.setattr(bbc_cv_module.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng(
            [np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])]
        ),
    )
    with caplog.at_level(logging.WARNING):
        value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 3, 0, 0.5)
    assert value == pytest.approx(-1.0)
    assert any("time budget" in record.message for record in caplog.records)


def test_bbc_mean_oob_large_budget_runs_every_resample(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    y = np.arange(6.0)
    preds = np.column_stack(
        [
            y + np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0]),
            y + np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0]),
        ]
    )
    clock = iter([0.0, 1.0, 2.0, 3.0, 4.0])
    monkeypatch.setattr(bbc_cv_module.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        bbc_cv_module.np.random,
        "default_rng",
        lambda seed: _SequenceRng(
            [np.array([0, 1, 2, 3]), np.array([0, 1, 2, 3])]
        ),
    )
    with caplog.at_level(logging.WARNING):
        value = _bbc_mean_oob(get_scorer_object("mae"), y, preds, 2, 0, 10.0)
    assert value == pytest.approx(-1.0)
    assert not any("time budget" in record.message for record in caplog.records)
