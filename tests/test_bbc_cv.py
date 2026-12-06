"""Tests for the BBC-CV (bootstrap bias-corrected CV) estimate.

Coverage:
    1. ``metrics._columnwise_raw_values`` — the vectorized per-column metric
       equals ``pooled_scorer_value`` for every comparison metric (including
       non-finite predictions and an all-NaN column) and for a generic scorer.
    2. ``metrics.bbc_cv_score`` — input validation, determinism, removal of
       the best-of-N selection bias on pure-noise configurations, duplicate
       and uncovered-row handling, and the wall-clock budget of the bootstrap
       loop.
    3. ``tuner.optimize(collect_oof=True)`` — one OOF row per completed trial
       on every evaluation path (pooled k_fold, additive k_fold,
       train_test_split, pruning), each row reproducing its trial value.
    4. The engine: ``result["bbc_score"]`` without an outer hold-out, absent
       with a hold-out or over the memory budget, the OOF pool collected from
       every algorithm (threads parallel mode).
"""

from __future__ import annotations

import logging
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_regression
from sklearn.metrics import make_scorer, median_absolute_error

from configurable_automl_engine import tuner as hyperopt
from configurable_automl_engine.hpo import evaluation as hpo_evaluation
from configurable_automl_engine.training_engine import component
import configurable_automl_engine.training_engine.hpo_phases as hpo_phases_mod
from configurable_automl_engine.training_engine.component import (
    execute_phases,
    train_best_model,
)
from configurable_automl_engine.training_engine.data_prep import prepare_dataset
import configurable_automl_engine.training_engine.artifact as artifact_mod
from configurable_automl_engine.training_engine.artifact import (
    _bbc_score_in_user_metric,
)
from configurable_automl_engine.training_engine.config_parser import Config
from configurable_automl_engine.common import bbc_cv as bbc_cv_module
from configurable_automl_engine.common.bbc_cv import (
    _bbc_mean_oob,
    _columnwise_raw_values,
)
from configurable_automl_engine.common.metrics import (
    bbc_cv_score,
    get_scorer_object,
    pooled_scorer_value,
)
from tests.hpo_spec_factory import make_hpo_request

COMPARISON_METRICS = [
    "rmse",
    "neg_root_mean_squared_error",
    "mse",
    "mae",
    "r2",
    "nrmse",
]


# ──────────────────────────────────────────────────────────────────────────────
#  1. _columnwise_raw_values
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("metric", COMPARISON_METRICS)
def test_columnwise_values_match_pooled_scorer(metric):
    rng = np.random.default_rng(0)
    y = rng.normal(size=50)
    preds = y[:, None] + rng.normal(size=(50, 6))
    preds[3, 1] = np.nan
    preds[7, 4] = np.inf
    scorer = get_scorer_object(metric)
    values = _columnwise_raw_values(scorer, y, preds)
    expected = [
        pooled_scorer_value(
            scorer, y, preds[:, c], expected=np.isfinite(preds[:, c])
        )
        for c in range(6)
    ]
    np.testing.assert_allclose(values, expected, rtol=1e-12)


@pytest.mark.parametrize("metric", COMPARISON_METRICS)
@pytest.mark.mutation
def test_columnwise_values_all_nan_column_is_nan(metric):
    y = np.arange(10, dtype=float)
    preds = np.column_stack([y + 1.0, np.full(10, np.nan)])
    values = _columnwise_raw_values(get_scorer_object(metric), y, preds)
    assert np.isfinite(values[0])
    assert np.isnan(values[1])


@pytest.mark.mutation
def test_columnwise_values_constant_target_edge_cases():
    """R² on a constant target follows sklearn (1.0 exact, 0.0 otherwise);
    NRMSE scores an exact prediction as 0 (raw 0, its "perfect" value), while
    a non-exact prediction stays +inf (raw -inf) because the range
    normalization is undefined."""
    y = np.full(5, 2.0)
    preds = np.column_stack([y, y + 1.0])
    r2 = _columnwise_raw_values(get_scorer_object("r2"), y, preds)
    np.testing.assert_allclose(r2, [1.0, 0.0])
    nrmse = _columnwise_raw_values(get_scorer_object("nrmse"), y, preds)
    assert nrmse[0] == 0.0
    assert np.isneginf(nrmse[1])


@pytest.mark.mutation
def test_bbc_cv_score_constant_target_nrmse_exact_is_zero():
    """A constant target with exact OOF predictions is no longer rejected.

    This is the NRMSE counterpart of R² = 1.0 on the same data: the
    normalization is undefined, but an exact prediction has zero error.
    """
    y = np.full(20, 3.0)
    oof = np.vstack([y, y + 1.0])
    raw = bbc_cv_score(get_scorer_object("nrmse"), y, oof, random_state=0)
    assert raw == pytest.approx(0.0)
    assert np.isfinite(raw)


@pytest.mark.mutation
def test_bbc_cv_score_constant_target_nrmse_non_exact_explains_cause():
    """No exact configuration: the ValueError names the constant target.

    The caller's WARNING must show the real cause (target range below 1e-6)
    instead of the generic "no bootstrap resample produced a finite score".
    """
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
        bbc_cv_score(get_scorer_object("nrmse"), y, oof, random_state=0)


@pytest.mark.mutation
def test_columnwise_values_generic_scorer_falls_back_to_loop():
    rng = np.random.default_rng(1)
    y = rng.normal(size=30)
    preds = y[:, None] + rng.normal(size=(30, 3))
    scorer = make_scorer(median_absolute_error, greater_is_better=False)
    values = _columnwise_raw_values(scorer, y, preds)
    expected = [-median_absolute_error(y, preds[:, c]) for c in range(3)]
    np.testing.assert_allclose(values, expected)


# ──────────────────────────────────────────────────────────────────────────────
#  2. bbc_cv_score
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("y", "oof", "kwargs"),
    [
        (np.arange(5.0), np.zeros((2, 4)), {}),  # misaligned rows
        (np.arange(5.0), np.zeros(5), {}),  # 1-D matrix
        (np.arange(5.0), np.zeros((0, 5)), {}),  # no configuration
        (np.arange(5.0), np.zeros((1, 5)), {"n_bootstrap": 0}),
        (np.array([1.0, np.nan]), np.zeros((1, 2)), {}),  # < 2 usable rows
    ],
)
def test_bbc_cv_score_rejects_invalid_input(y, oof, kwargs):
    with pytest.raises(ValueError):
        bbc_cv_score(get_scorer_object("rmse"), y, oof, **kwargs)


@pytest.mark.mutation
def test_bbc_cv_score_is_deterministic_with_seed():
    rng = np.random.default_rng(2)
    y = rng.normal(size=40)
    oof = y[None, :] + rng.normal(size=(5, 40))
    scorer = get_scorer_object("r2")
    first = bbc_cv_score(scorer, y, oof, random_state=7)
    assert first == bbc_cv_score(scorer, y, oof, random_state=7)
    assert first != bbc_cv_score(scorer, y, oof, random_state=8)


def test_bbc_cv_score_removes_selection_bias_on_noise():
    """200 pure-noise configurations: the best in-sample R² is clearly
    positive (selection bias), the BBC-CV estimate is not."""
    rng = np.random.default_rng(3)
    y = rng.normal(size=60)
    oof = 0.3 * rng.normal(size=(200, 60))
    scorer = get_scorer_object("r2")
    expected = np.ones(y.shape[0], dtype=bool)
    best_of_n = max(pooled_scorer_value(scorer, y, row, expected=expected) for row in oof)
    bbc = bbc_cv_score(scorer, y, oof, random_state=0)
    assert best_of_n > 0.05
    assert bbc < 0.0
    assert bbc < best_of_n


def test_bbc_cv_score_single_configuration_close_to_its_score():
    rng = np.random.default_rng(4)
    y = rng.normal(size=200)
    oof = (y + 0.5 * rng.normal(size=200))[None, :]
    scorer = get_scorer_object("rmse")
    full = pooled_scorer_value(
        scorer, y, oof[0], expected=np.ones(y.shape[0], dtype=bool)
    )
    bbc = bbc_cv_score(scorer, y, oof, random_state=0)
    assert bbc == pytest.approx(full, rel=0.05)


@pytest.mark.parametrize(
    ("metric", "base", "to_metric"),
    [
        ("r2", "mse", lambda err, y: 1.0 - err / np.var(y)),
        ("nrmse", "rmse", lambda err, y: -(err / (y.max() - y.min()))),
    ],
)
def test_bbc_cv_score_normalized_metrics_use_full_sample_normalizer(
    metric, base, to_metric
):
    """R² / NRMSE: the bootstrap runs on MSE / RMSE and is normalized by the
    variance / range of all rows (no small-subset bias of the normalizer)."""
    rng = np.random.default_rng(6)
    y = rng.normal(size=50)
    oof = y[None, :] + rng.normal(size=(8, 50))
    err = -bbc_cv_score(get_scorer_object(base), y, oof, random_state=3)
    value = bbc_cv_score(get_scorer_object(metric), y, oof, random_state=3)
    assert value == pytest.approx(to_metric(err, y), rel=1e-12)


def test_bbc_cv_score_tie_keeps_first_configuration_order():
    """A tie in the in-bag score selects the first configuration as given.

    Both configurations have in-bag MAE 1 on the bootstrap resample of seed
    36, but their out-of-bag MAE is 0 and 20. Sorting the prediction columns
    (as ``np.unique`` does by itself) would reorder them and score the second
    configuration instead of the first.
    """
    y = np.zeros(4)
    first = np.array([1.0, 1.0, 0.0, 0.0])
    second = np.array([-1.0, -1.0, 20.0, 20.0])
    scorer = get_scorer_object("mae")
    as_given = bbc_cv_score(
        scorer, y, np.vstack([first, second]), n_bootstrap=1, random_state=36
    )
    reversed_order = bbc_cv_score(
        scorer, y, np.vstack([second, first]), n_bootstrap=1, random_state=36
    )
    assert as_given == pytest.approx(0.0)
    assert reversed_order == pytest.approx(-20.0)


def test_bbc_cv_score_rejects_negative_time_budget():
    y = np.arange(10.0)
    with pytest.raises(ValueError, match="time_budget"):
        bbc_cv_score(get_scorer_object("rmse"), y, y[None, :], time_budget=-1.0)


def test_bbc_cv_score_time_budget_stops_the_loop(monkeypatch, caplog):
    """An exhausted budget keeps the completed resamples and logs a warning.

    The fake clock makes the second loop check fail, so only the first
    resample runs; the result must equal a normal one-resample estimate.
    """
    rng = np.random.default_rng(9)
    y = rng.normal(size=40)
    oof = y[None, :] + rng.normal(size=(4, 40))
    scorer = get_scorer_object("rmse")
    expected = bbc_cv_score(
        scorer, y, oof, n_bootstrap=1, random_state=11, time_budget=0
    )

    calls = 0

    def fake_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls == 1 else 100.0

    monkeypatch.setattr(bbc_cv_module.time, "monotonic", fake_monotonic)
    with caplog.at_level(logging.WARNING):
        value = bbc_cv_score(
            scorer, y, oof, n_bootstrap=50, random_state=11, time_budget=5.0
        )
    assert value == expected
    assert any("bootstrap time budget" in r.getMessage() for r in caplog.records)


def test_bbc_cv_score_time_budget_waits_for_first_completed_resample(
    monkeypatch, caplog
):
    """An empty first bootstrap draw does not stop the loop before any score."""
    y = np.array([0.0, 1.0])
    oof = y[None, :]
    scorer = get_scorer_object("rmse")
    first_draw = np.random.default_rng(1).integers(0, y.size, size=y.size)
    assert set(first_draw) == {0, 1}

    calls = 0

    def fake_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls == 1 else 100.0

    monkeypatch.setattr(bbc_cv_module.time, "monotonic", fake_monotonic)
    with caplog.at_level(logging.WARNING):
        value = bbc_cv_score(
            scorer, y, oof, n_bootstrap=10, random_state=1, time_budget=5.0
        )

    assert np.isfinite(value)
    assert any(
        "after 1 of 10 completed resamples" in r.getMessage()
        for r in caplog.records
    )


def test_bbc_cv_score_zero_time_budget_is_unlimited():
    rng = np.random.default_rng(10)
    y = rng.normal(size=30)
    oof = y[None, :] + rng.normal(size=(3, 30))
    scorer = get_scorer_object("r2")
    unlimited = bbc_cv_score(
        scorer, y, oof, n_bootstrap=20, random_state=4, time_budget=0
    )
    assert unlimited == bbc_cv_score(
        scorer, y, oof, n_bootstrap=20, random_state=4, time_budget=None
    )


def test_bbc_bootstrap_options_are_configurable(tmp_path):
    cfg = _engine_cfg(tmp_path, holdout=None)
    cfg["general"]["bbc_n_bootstrap"] = 7
    cfg["general"]["bbc_time_budget_seconds"] = 2.5
    parsed = Config.model_validate(cfg)
    assert parsed.general.bbc_n_bootstrap == 7
    assert parsed.general.bbc_time_budget_seconds == 2.5

    bad = _engine_cfg(tmp_path, holdout=None)
    bad["general"]["bbc_n_bootstrap"] = 0
    with pytest.raises(ValueError):
        Config.model_validate(bad)
    bad = _engine_cfg(tmp_path, holdout=None)
    bad["general"]["bbc_time_budget_seconds"] = -1.0
    with pytest.raises(ValueError):
        Config.model_validate(bad)


def test_bbc_cv_score_duplicates_and_uncovered_rows_do_not_change_result():
    rng = np.random.default_rng(5)
    y = rng.normal(size=30)
    oof = y[None, :] + rng.normal(size=(4, 30))
    scorer = get_scorer_object("mae")
    base = bbc_cv_score(scorer, y, oof, random_state=1)
    # A duplicated configuration is collapsed.
    assert bbc_cv_score(scorer, y, np.vstack([oof, oof[:2]]), random_state=1) == base
    # A row no configuration predicted (train part of train_test_split) and a
    # row with a NaN target are dropped.
    y_ext = np.concatenate([y, [1.0, np.nan]])
    oof_ext = np.hstack([oof, np.full((4, 1), np.nan), np.ones((4, 1))])
    assert bbc_cv_score(scorer, y_ext, oof_ext, random_state=1) == base


# ──────────────────────────────────────────────────────────────────────────────
#  3. tuner.optimize(collect_oof=True)
# ──────────────────────────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def reg_data() -> tuple[pd.DataFrame, pd.Series]:
    X, y = make_regression(n_samples=120, n_features=6, noise=10.0, random_state=0)
    return pd.DataFrame(X), pd.Series(y)


def _ridge_space(trial):
    return {"alpha": trial.suggest_float("alpha", 1e-3, 100.0, log=True)}


def _completed_values(res) -> list[float]:
    return [t.value for t in res.trials if t.state.name == "COMPLETE"]


@pytest.mark.parametrize(
    ("metric", "method", "pruning"),
    [
        ("r2", "k_fold", None),  # pooled path
        ("neg_mean_absolute_error", "k_fold", None),  # additive cross_validate path
        ("r2", "train_test_split", None),
        (
            "r2",
            "k_fold",
            {
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ),
        (
            "neg_mean_absolute_error",
            "k_fold",
            {
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ),
    ],
)
def test_optimize_collects_one_oof_row_per_completed_trial(
    reg_data, metric, method, pruning
):
    X, y = reg_data
    res = hyperopt.optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", metric=metric,
        validation_strategy=method,
        n_folds=5,  # 120 rows -> equal folds: the MAE fold mean equals the pooled MAE
        n_trials=6,
        random_state=0,
        space_overrides={"ridge": _ridge_space},
        pruning=pruning,
        fit_best_model=False,
        collect_oof=True,
    ))
    assert res is not None
    values = _completed_values(res)
    oof = res.oof_predictions
    assert oof is not None
    assert oof.shape == (len(values), len(X))
    scorer = hpo_evaluation._build_scorer(metric)
    for value, row in zip(values, oof, strict=True):
        covered = np.isfinite(row)
        if method == "train_test_split":
            assert 0 < covered.sum() < len(X)
        else:
            assert covered.all()
        assert pooled_scorer_value(
            scorer, y.to_numpy(), row, expected=covered
        ) == pytest.approx(value, rel=1e-9)


def test_optimize_collect_oof_does_not_change_scores(reg_data):
    X, y = reg_data
    kwargs = dict(
        metric="neg_mean_absolute_error",
        validation_strategy="k_fold",
        n_folds=5,
        n_trials=4,
        random_state=0,
        space_overrides={"ridge": _ridge_space},
        fit_best_model=False,
    )
    off = hyperopt.optimize("ridge", X, y, make_hpo_request(algo_name="ridge", **kwargs))
    on = hyperopt.optimize("ridge", X, y, make_hpo_request(algo_name="ridge", collect_oof=True, **kwargs))
    assert off.oof_predictions is None
    assert _completed_values(off) == pytest.approx(_completed_values(on), rel=1e-12)


# ──────────────────────────────────────────────────────────────────────────────
#  4. Engine
# ──────────────────────────────────────────────────────────────────────────────


def _noisy_df(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    df = pd.DataFrame(rng.randn(n, 5), columns=[f"f{i}" for i in range(5)])
    df["target"] = df["f0"] + rng.randn(n) * 2.0
    return df


def _engine_cfg(tmp_path, *, holdout="auto", parallel=False, metric="r2") -> dict:
    general: dict = {
        "comparison_metric": metric,
        "validation_strategy": "k_fold",
        "n_folds": 4,
        "holdout_fraction": holdout,
        "path_to_model": str(tmp_path / "model.pkl"),
        "phases": [
            {"name": "search", "n_trials": 4, "action": "all_algorithms"},
            {
                "name": "final",
                "n_trials": 1,
                "action": "select",
                "strategy": "cv_best",
                "output": "winner",
            },
        ],
    }
    if parallel:
        general["parallel_strategy"] = "algorithms"
        general["parallel_mode"] = "threads"
    return {
        "general": general,
        "algorithms": {
            "ridge": {"enable": True},
            "lasso": {"enable": True},
        },
    }


@pytest.mark.parametrize("metric", ["r2", "rmse", "mae"])
def test_bbc_score_reported_without_holdout(tmp_path, metric):
    df = _noisy_df(60)
    result = train_best_model(
        config=_engine_cfg(tmp_path, metric=metric), df=df, target="target"
    )
    assert "holdout_score" not in result
    assert np.isfinite(result["bbc_score"])
    # The BBC-CV estimate corrects the optimism of the best-trial score.
    if metric == "r2":
        assert result["bbc_score"] <= result["score"]
    else:
        assert result["bbc_score"] >= result["score"]


def test_engine_passes_bbc_budget_options(tmp_path, monkeypatch):
    """The engine forwards general.bbc_* into bbc_cv_score."""
    cfg = _engine_cfg(tmp_path, holdout=None, metric="rmse")
    cfg["general"]["bbc_n_bootstrap"] = 7
    cfg["general"]["bbc_time_budget_seconds"] = 2.5
    captured: dict[str, object] = {}

    def fake_bbc(scorer, y_true, oof_matrix, *, n_bootstrap, random_state, time_budget):
        captured.update(
            n_bootstrap=n_bootstrap,
            random_state=random_state,
            time_budget=time_budget,
        )
        return -0.5

    monkeypatch.setattr(artifact_mod, "bbc_cv_score", fake_bbc)
    df = _noisy_df(60)
    result = train_best_model(config=cfg, df=df, target="target")

    assert result["bbc_score"] == pytest.approx(0.5)
    assert captured == {
        "n_bootstrap": 7,
        "random_state": 42,
        "time_budget": 2.5,
    }


def test_bbc_score_absent_with_holdout(tmp_path):
    df = _noisy_df(150)
    result = train_best_model(config=_engine_cfg(tmp_path), df=df, target="target")
    assert "holdout_score" in result
    assert "bbc_score" not in result


def test_bbc_score_skipped_over_memory_budget(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(hpo_phases_mod, "BBC_MAX_OOF_CELLS", 10)
    df = _noisy_df(60)
    with caplog.at_level(logging.WARNING):
        result = train_best_model(config=_engine_cfg(tmp_path), df=df, target="target")
    assert "bbc_score" not in result
    assert any("BBC-CV estimate skipped" in r.getMessage() for r in caplog.records)


def test_bbc_score_skipped_for_repeated_holdout(tmp_path, caplog):
    """A repeated hold-out draws different hold-out rows per repeat.

    Stacking those rows as BBC-CV configurations would score only their
    intersection (or fail when it is smaller than 2 rows), so the estimate is
    skipped for this mode instead of reporting a dishonest value.
    """
    cfg = _engine_cfg(tmp_path, holdout=None)
    cfg["general"]["validation_strategy"] = "train_test_split"
    cfg["general"]["n_repeats"] = 3
    df = _noisy_df(60)

    with caplog.at_level(logging.WARNING):
        result = train_best_model(config=cfg, df=df, target="target")

    assert "bbc_score" not in result
    assert any("repeated hold-out" in record.getMessage() for record in caplog.records)


@pytest.mark.parametrize("parallel", [False, True])
def test_oof_pool_collects_every_algorithm(tmp_path, parallel):
    df = _noisy_df(60)
    cfg = Config.model_validate(_engine_cfg(tmp_path, holdout=None, parallel=parallel))
    prepared = prepare_dataset(cfg, df, "target")
    ctx = execute_phases(cfg, prepared)
    assert len(ctx.oof_pool) == 2
    for matrix in ctx.oof_pool:
        assert matrix.shape[1] == len(prepared.y)
        assert 1 <= matrix.shape[0] <= 4


def test_bbc_score_helper_ignores_misaligned_and_empty(caplog):
    y = pd.Series(np.arange(20, dtype=float))
    good = (y.to_numpy() + 1.0)[None, :]
    with caplog.at_level(logging.WARNING):
        value = _bbc_score_in_user_metric("rmse", [good, np.zeros((1, 5))], y, 0)
    assert value == pytest.approx(1.0)
    assert any("not aligned" in r.getMessage() for r in caplog.records)
    assert _bbc_score_in_user_metric("rmse", [np.zeros((1, 5))], y, 0) is None


def test_bbc_score_helper_nrmse_constant_target_exact_reports_zero():
    """The exact-prediction constant-target case reports 0.0, not None."""
    y = pd.Series(np.full(20, 3.0))
    exact = y.to_numpy()[None, :]
    assert _bbc_score_in_user_metric("nrmse", [exact], y, 0) == pytest.approx(0.0)


def test_bbc_score_helper_nrmse_constant_target_warns_with_cause(caplog):
    """The user-facing WARNING names the constant target, not just the
    generic bootstrap failure."""
    y = pd.Series(np.full(20, 3.0))
    inexact = (y.to_numpy() + 1.0)[None, :]
    with caplog.at_level(logging.WARNING):
        assert _bbc_score_in_user_metric("nrmse", [inexact], y, 0) is None
    assert "constant target" in caplog.text
    assert "1e-6" in caplog.text


# ──────────────────────────────────────────────────────────────────────────────
#  5. Mutation-suite behaviour tests (selected by ``pytest -m mutation``)
# ──────────────────────────────────────────────────────────────────────────────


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


@pytest.mark.mutation
@pytest.mark.parametrize("metric", ["mae", "mse", "rmse", "nrmse", "r2"])
def test_columnwise_vectorized_metrics_match_definitions(metric: str) -> None:
    preds = np.column_stack([Y, Y + 1.0, np.full(Y.shape[0], 1.0)])
    values = _columnwise_raw_values(get_scorer_object(metric), Y, preds)
    expected = [_raw_metric_value(metric, Y, preds[:, col]) for col in range(3)]
    np.testing.assert_allclose(values, expected, rtol=0.0, atol=1e-12)


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
def test_columnwise_nrmse_span_boundary_is_normalized() -> None:
    y = np.array([0.0, 1e-6])
    preds = np.column_stack([y + 1e-6, y + 0.5])
    values = _columnwise_raw_values(get_scorer_object("nrmse"), y, preds)
    np.testing.assert_allclose(values, [-1.0, -0.5 / 1e-6])


@pytest.mark.mutation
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


@pytest.mark.mutation
def test_bbc_cv_score_r2_of_exact_winner_is_one() -> None:
    rng = np.random.default_rng(0)
    y = rng.normal(size=40)
    oof = np.vstack([y, y + 3.0])
    assert bbc_cv_score(
        get_scorer_object("r2"), y, oof, n_bootstrap=20, random_state=0
    ) == pytest.approx(1.0)


@pytest.mark.mutation
def test_bbc_cv_score_r2_normalizes_by_full_target_variance() -> None:
    y = np.linspace(0.0, 9.0, 40)
    oof = np.vstack([y + 1.0, y + 5.0])
    value = bbc_cv_score(
        get_scorer_object("r2"), y, oof, n_bootstrap=25, random_state=1
    )
    assert value == pytest.approx(1.0 - 1.0 / float(np.var(y)))


@pytest.mark.mutation
def test_bbc_cv_score_r2_normalizes_low_variance_target() -> None:
    y = np.linspace(0.0, 0.1, 20)
    oof = np.vstack([y + 1.0, y + 5.0])
    value = bbc_cv_score(
        get_scorer_object("r2"), y, oof, n_bootstrap=25, random_state=1
    )
    assert float(np.var(y)) < 1.0
    assert value == pytest.approx(1.0 - 1.0 / float(np.var(y)))


@pytest.mark.mutation
def test_bbc_cv_score_nrmse_normalizes_by_full_target_range() -> None:
    y = np.linspace(0.0, 9.0, 40)
    oof = np.vstack([y + 1.0, y + 5.0])
    value = bbc_cv_score(
        get_scorer_object("nrmse"), y, oof, n_bootstrap=25, random_state=2
    )
    assert value == pytest.approx(-1.0 / 9.0)


@pytest.mark.mutation
def test_bbc_cv_score_nrmse_span_boundary_is_finite() -> None:
    y = np.array([0.0, 1e-6])
    oof = np.vstack([y + 1e-6, y + 0.5])
    value = bbc_cv_score(
        get_scorer_object("nrmse"), y, oof, n_bootstrap=1, random_state=0
    )
    assert value == pytest.approx(-1.0)


@pytest.mark.mutation
def test_bbc_cv_score_r2_constant_target_selects_exact_configuration() -> None:
    y = np.full(20, 3.0)
    oof = np.vstack([y, y + 1.0])
    assert bbc_cv_score(
        get_scorer_object("r2"), y, oof, n_bootstrap=10, random_state=0
    ) == pytest.approx(1.0)


@pytest.mark.mutation
def test_bbc_cv_score_accepts_two_dimensional_target() -> None:
    y = np.arange(10.0).reshape(-1, 1)
    oof = np.vstack([y.ravel(), y.ravel() + 1.0])
    assert bbc_cv_score(
        get_scorer_object("mae"), y, oof, n_bootstrap=5
    ) == pytest.approx(0.0)


@pytest.mark.mutation
def test_bbc_cv_score_converts_numeric_strings_to_float() -> None:
    y = ["0", "1", "2", "3", "4"]
    oof = [
        ["0", "1", "2", "3", "4"],
        ["1", "2", "3", "4", "5"],
    ]
    assert bbc_cv_score(
        get_scorer_object("mae"), y, oof, n_bootstrap=5, random_state=0
    ) == pytest.approx(0.0)


@pytest.mark.mutation
def test_bbc_cv_score_drops_rows_missing_in_a_configuration() -> None:
    y = np.arange(5.0)
    oof = np.vstack([y, y + 1.0])
    oof[0, 4] = np.nan
    value = bbc_cv_score(
        get_scorer_object("mae"), y, oof, n_bootstrap=10, random_state=0
    )
    assert value == pytest.approx(0.0)


@pytest.mark.mutation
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


@pytest.mark.mutation
def test_bbc_cv_score_collapses_duplicate_configurations() -> None:
    y = np.linspace(0.0, 9.0, 20)
    oof = np.vstack([y + 1.0, y + 1.0, y + 4.0])
    value = bbc_cv_score(
        get_scorer_object("mae"), y, oof, n_bootstrap=10, random_state=0
    )
    assert value == pytest.approx(-1.0)


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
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


@pytest.mark.mutation
@pytest.mark.parametrize("metric", ["mae", "mse", "rmse", "nrmse", "r2"])
def test_columnwise_all_invalid_column_is_nan_without_warning(metric: str) -> None:
    """A column without a valid pair is NaN and stays quiet about the 0/0.

    The expected degeneracy (``n_valid == 0``) must not leak a divide/invalid
    ``RuntimeWarning``: the vectorized path suppresses it on purpose.
    """
    preds = np.column_stack([np.full(Y.shape[0], np.nan), Y + 1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = _columnwise_raw_values(get_scorer_object(metric), Y, preds)
    assert np.isnan(values[0])
    assert np.isfinite(values[1])
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []


@pytest.mark.mutation
def test_columnwise_nrmse_constant_target_is_quiet() -> None:
    """A constant-target NRMSE must stay quiet about the 0-span division.

    ``np.where`` evaluates both branches, so ``finite / 0.0`` is still
    computed for the non-perfect column (the exact column computes ``0/0``)
    even though the fallback branch is selected. The ``divide``/``invalid``
    suppression must keep this expected degeneracy warning-free.
    """
    y = np.full(5, 2.0)
    preds = np.column_stack([y, y + 1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = _columnwise_raw_values(get_scorer_object("nrmse"), y, preds)
    assert values[0] == 0.0
    assert np.isneginf(values[1])
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
