"""
Tests of early stopping (pruning) in configurable_automl_engine.tuner.

They cover the key scenarios of the feature:
• publishing intermediate results and pruning hopeless trials;
• a real MedianPruner/HyperbandPruner prunes some trials, which is recorded
  in the logs;
• best_model/best_params/best_score are selected only from completed trials
  (the metric maximization rule);
• with pruning disabled the behavior is identical to the current one
  (trial.report is not called, cross_val_score is unchanged);
• pruned trials are not treated as fatal failures; when all trials are
  pruned, the "no results" scenario is preserved;
• hold-out (train_test_split) without natural steps: the pruner is not
  applied and the behavior is safe;
• the fact/count of pruned trials is recorded in the logs.
"""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import optuna
import pandas as pd
import pytest
from optuna.pruners import HyperbandPruner, MedianPruner, NopPruner
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold

from configurable_automl_engine.common.metrics import get_scorer_object
from configurable_automl_engine.hpo import evaluation as hpo_evaluation
from configurable_automl_engine.hpo import runner as hpo_runner
from configurable_automl_engine.hpo.evaluation import (
    FoldScoringSettings,
    FoldSplitSettings,
    ReportSettings,
    RepeatSettings,
    _evaluate_pooled_cv,
    _evaluate_with_intermediate_reports,
)
from configurable_automl_engine.hpo.pruning import (
    _build_pruner,
    _normalize_pruning_config,
)
from configurable_automl_engine.hpo.repeats import RepeatScores
from configurable_automl_engine.tuner import HPO_WORST_SCORE, HyperoptError, optimize
from tests.hpo_spec_factory import make_hpo_request


# ──────────────────────────────────────────────────────────────────────────────
# Helper objects: a deterministic "model" and "scorer"
# ──────────────────────────────────────────────────────────────────────────────
class FakeQualityModel(BaseEstimator, RegressorMixin):
    """Model whose predict returns the constant from the ``quality`` hyperparameter.

    Allows deterministic control over trial quality: the score of each fold
    equals ``quality``, so "bad" trials are guaranteed to be worse than "good"
    ones at every intermediate step.
    """

    def __init__(self, quality: float = 0.5, **kwargs: object) -> None:
        self.quality = quality

    def fit(self, X, y):
        self.fitted_ = True
        return self

    def predict(self, X):
        return np.full(len(X), self.quality)


def _quality_scorer_factory(name: str):
    """Scorer factory: returns the model's mean prediction."""
    del name
    return lambda est, X, y: float(np.mean(est.predict(X)))


def _make_quality_space(good: float = 0.9, bad: float = 0.05):
    """Search space: even trials are good, odd trials are deliberately bad."""

    def space_fn(trial):
        trial.suggest_float("quality", 0.0, 1.0)
        quality = good if trial.number % 2 == 0 else bad
        return {"quality": quality}

    return space_fn


@pytest.fixture
def toy_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((120, 5)))
    y = pd.Series(rng.random(120))
    return X, y


# ──────────────────────────────────────────────────────────────────────────────
# Unit tests of the helpers
# ──────────────────────────────────────────────────────────────────────────────
def test_normalize_pruning_config_disabled():
    """enable=False or None → no pruner configuration."""
    assert _normalize_pruning_config(None) is None
    assert _normalize_pruning_config({}) is None
    assert _normalize_pruning_config({"enable": False}) is None


def test_normalize_pruning_config_defaults():
    """Missing fields are filled with default values."""
    cfg = _normalize_pruning_config({"enable": True})
    assert cfg == {
        "strategy": "median",
        "min_steps": 1,
        "n_startup_trials": 5,
        "reduction_factor": 3,
    }


def test_build_pruner_median():
    pruner = _build_pruner(
        {"strategy": "median", "min_steps": 2, "n_startup_trials": 3}
    )
    assert isinstance(pruner, MedianPruner)
    assert pruner._n_warmup_steps == 2
    assert pruner._n_startup_trials == 3


def test_build_pruner_hyperband():
    pruner = _build_pruner(
        {"strategy": "hyperband", "min_steps": 1, "reduction_factor": 4}
    )
    assert isinstance(pruner, HyperbandPruner)
    assert pruner._min_resource == 1
    assert pruner._reduction_factor == 4


def test_build_pruner_unknown_strategy_raises():
    with pytest.raises(HyperoptError, match="Unknown pruning strategy"):
        _build_pruner({"strategy": "quantile", "min_steps": 1})


def test_build_pruner_invalid_min_steps_raises():
    with pytest.raises(HyperoptError, match="min_steps"):
        _build_pruner({"strategy": "median", "min_steps": 0})


def test_build_pruner_invalid_n_startup_trials_raises():
    with pytest.raises(HyperoptError, match="n_startup_trials"):
        _build_pruner({"strategy": "median", "min_steps": 1, "n_startup_trials": 0})


def test_build_pruner_invalid_reduction_factor_raises():
    with pytest.raises(HyperoptError, match="reduction_factor"):
        _build_pruner({"strategy": "hyperband", "min_steps": 1, "reduction_factor": 1})


def test_evaluate_with_intermediate_reports_publishes_and_prunes():
    """Intermediate results are published; should_prune=True → TrialPruned."""
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(side_effect=[False, True])

    model = FakeQualityModel(quality=0.7)
    scorer = lambda est, X, y: float(np.mean(est.predict(X)))

    X = pd.DataFrame(np.random.rand(30, 3))
    y = pd.Series(np.random.rand(30))

    with pytest.raises(optuna.TrialPruned):
        _evaluate_with_intermediate_reports(
            model,
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=3,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated

    # The cumulative mean is published on each fold (steps starting from 1).
    assert trial.report.call_count == 2
    steps = [call.kwargs["step"] for call in trial.report.call_args_list]
    assert steps == [1, 2]
    values = [call.args[0] for call in trial.report.call_args_list]
    assert all(v == pytest.approx(0.7) for v in values)


def test_evaluate_with_intermediate_reports_returns_mean():
    """Without pruning, the mean over all folds is returned."""
    trial = MagicMock()
    trial.number = 0
    trial.should_prune = MagicMock(return_value=False)

    model = FakeQualityModel(quality=0.7)
    scorer = lambda est, X, y: float(np.mean(est.predict(X)))

    X = pd.DataFrame(np.random.rand(30, 3))
    y = pd.Series(np.random.rand(30))

    score = _evaluate_with_intermediate_reports(
        model,
        X,
        y,
        split=FoldSplitSettings(
            method="k_fold",
            n_folds=3,
            test_size=0.2,
            random_state=42,
        ),
        scoring=FoldScoringSettings(
            scorer=scorer,
            pool_metric=False,
            algo_name="",
            phase_name="",
        ),
        report=ReportSettings(trial=trial, step_offset=0),
        repeats=RepeatSettings(),
    ).aggregated
    assert score == pytest.approx(0.7)
    assert trial.report.call_count == 3


def test_evaluate_pooled_cv_returns_pooled_value():
    """_evaluate_pooled_cv returns the metric over the whole OOF vector.

    For a non-additive metric (r2) the pooled value differs from the mean of
    the per-fold values; the per-fold scorer is NOT invoked on the common
    path (no log noise for LOO+R²).
    """
    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(X.iloc[:, 0] * 2.0 + rng.randn(120))

    class ConstantPred(BaseEstimator, RegressorMixin):
        def __init__(self, offset: float = 0.5):
            self.offset = offset

        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), float(np.mean(y)) + self.offset)

    scorer = get_scorer_object("r2")

    class CountingScorer:
        """Proxy exposing the raw scorer attributes; counts __call__ invocations."""

        def __init__(self, inner):
            self.__dict__["_inner"] = inner
            self.calls = 0

        def __call__(self, estimator, Xte, yte):
            self.calls += 1
            return self._inner(estimator, Xte, yte)

        def __getattr__(self, item):
            return getattr(self._inner, item)

        def __setattr__(self, key, value):
            if key == "calls":
                object.__setattr__(self, key, value)
            else:
                setattr(self._inner, key, value)

    counting = CountingScorer(scorer)
    pooled = _evaluate_pooled_cv(
        ConstantPred(),
        X,
        y,
        split=FoldSplitSettings(
            method="k_fold",
            n_folds=4,
            test_size=0.2,
            random_state=42,
        ),
        scoring=FoldScoringSettings(
            scorer=counting,
            pool_metric=False,
            algo_name="",
            phase_name="",
        ),
        repeats=RepeatSettings(),
    ).aggregated
    # The per-fold scorer is never invoked on the common path (lazy fallback).
    assert counting.calls == 0
    expected = float(
        scorer._sign
        * scorer._score_func(y.to_numpy(), np.full(len(y), float(np.mean(y)) + 0.5))
    )
    assert pooled == pytest.approx(expected, rel=1e-6)


def test_evaluate_pooled_cv_penalizes_non_finite_predictions(caplog):
    """_evaluate_pooled_cv PENALIZES a fold with non-finite predictions.

    The fold's test rows are rows the model was REQUIRED to predict, so a
    NaN-predicting fold is a quality defect of the model (not a coverage
    gap): the fold is penalized exactly like a fold that raised — the trial
    estimate becomes NaN (the worst outcome), it is not computed over the
    surviving folds only.
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class NaNOnFirstFold(BaseEstimator, RegressorMixin):
        """NaN predictions on every fold whose test rows sit above the
        fold's own train median (a clone-local decision, no shared state):
        the pooled estimate degrades to NaN because some folds failed."""

        def __init__(self):
            self.tr_median = 0.0

        def fit(self, Xtr, ytr):
            self.tr_median = float(np.median(np.asarray(Xtr, dtype=float)[:, 0]))
            return self

        def predict(self, Xte):
            Xa = np.asarray(Xte, dtype=float)
            if float(np.median(Xa[:, 0])) > self.tr_median:
                return np.full(len(Xa), np.nan)
            return np.full(len(Xa), 0.0)

    scorer = get_scorer_object("rmse")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            NaNOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    # The trial completes but with the NaN estimate (worst outcome): the
    # caller turns it into HPO_WORST_SCORE. A warning about the penalized
    # fold is logged.
    assert np.isnan(pooled)
    assert "non-finite predictions" in caplog.text


def test_evaluate_pooled_cv_fallback_on_unpoolable_scorer():
    """_evaluate_pooled_cv falls back to the per-fold mean when the scorer
    cannot be pooled (no raw metric function)."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class FakeModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    class LambdaScorer:
        """A scorer without _score_func: pooling is impossible."""

        def __call__(self, estimator, Xte, yte):
            return 0.7

    pooled = _evaluate_pooled_cv(
        FakeModel(),
        X,
        y,
        split=FoldSplitSettings(
            method="k_fold",
            n_folds=4,
            test_size=0.2,
            random_state=42,
        ),
        scoring=FoldScoringSettings(
            scorer=LambdaScorer(),
            pool_metric=False,
            algo_name="",
            phase_name="",
        ),
        repeats=RepeatSettings(),
    ).aggregated
    assert pooled == pytest.approx(0.7)


def test_evaluate_pooled_cv_fallback_warns_once_per_algo_phase(
    caplog,
):
    """The pooled fallback WARNING is emitted once per (algorithm, phase).

    Regression: the silent switch from the pooled metric to
    the per-fold mean must leave exactly one trace in the log per algorithm
    and phase (deduplication), no matter how many trials hit the fallback.
    """
    from configurable_automl_engine.common import metrics as metrics_mod

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class FakeModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    class LambdaScorer:
        """A scorer without _score_func: pooling is impossible."""

        def __call__(self, estimator, Xte, yte):
            return 0.7

    metrics_mod.reset_pooled_fallback_warnings()
    with caplog.at_level(logging.WARNING):
        for _ in range(3):
            pooled = _evaluate_pooled_cv(
                FakeModel(),
                X,
                y,
                split=FoldSplitSettings(
                    method="k_fold",
                    n_folds=4,
                    test_size=0.2,
                    random_state=42,
                ),
                scoring=FoldScoringSettings(
                    scorer=LambdaScorer(),
                    pool_metric=False,
                    algo_name="ridge",
                    phase_name="coarse",
                ),
                repeats=RepeatSettings(),
            ).aggregated
            assert pooled == pytest.approx(0.7)
        # A different phase triggers the WARNING again.
        assert _evaluate_pooled_cv(
            FakeModel(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=LambdaScorer(),
                pool_metric=False,
                algo_name="ridge",
                phase_name="refine",
            ),
            repeats=RepeatSettings(),
        ).aggregated == pytest.approx(0.7)

    assert caplog.text.count("Pooled evaluation of the metric is not available") == 2
    assert "ridge" in caplog.text
    assert "coarse" in caplog.text
    assert "refine" in caplog.text


def test_evaluate_pooled_cv_fallback_no_warning_on_pooled_path(caplog):
    """The common pooled path emits no fallback WARNING."""
    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(60, 3))
    y = pd.Series(X.iloc[:, 0] * 2.0 + rng.randn(60))

    class ConstantPred(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.5)

    scorer = get_scorer_object("r2")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            ConstantPred(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=3,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="ridge",
                phase_name="coarse",
            ),
            repeats=RepeatSettings(),
        ).aggregated
        assert np.isfinite(pooled)
    assert "Pooled evaluation of the metric is not available" not in caplog.text


def test_evaluate_pooled_cv_poolable_scorer_raising_on_pooled_vector_warns(
    caplog,
):
    """A poolable scorer whose raw metric raises on the pooled vector falls
    back to the per-fold mean AND emits the WARNING.

    The scorer exposes ``_score_func``/``_sign``/``_kwargs`` (so the pooled
    path is attempted) but the raw function raises on the concatenated
    vector — the pooled estimate is impossible, and the engine must fall back
    to the per-fold mean with a trace in the log.
    """
    from configurable_automl_engine.common import metrics as metrics_mod

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class FakeModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    def _raise_on_pooled(y_true, y_pred):
        # Per-fold pairs (a handful of rows) can be pooled; the FULL pooled
        # vector (all OOF rows) makes the raw metric fail.
        if len(y_true) > 20:
            raise ValueError("raw metric failed on the pooled vector")
        return float(np.mean(y_pred))

    class RaisingPooledScorer:
        """A poolable scorer whose raw metric raises on the pooled vector.

        Per-fold scoring (on single-fold rows) succeeds, so the per-fold
        fallback values are available.
        """

        _score_func = staticmethod(_raise_on_pooled)
        _sign = -1
        _kwargs = {}

        def __call__(self, estimator, Xte, yte):
            return -0.5

    metrics_mod.reset_pooled_fallback_warnings()
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            FakeModel(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=RaisingPooledScorer(),
                pool_metric=False,
                algo_name="ridge",
                phase_name="coarse",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    # The per-fold mean is returned: each per-fold pair is pooled through the
    # sign-applied raw metric (-mean(0.7) = -0.7 for every fold).
    assert pooled == pytest.approx(-0.7)
    assert caplog.text.count("Pooled evaluation of the metric is not available") == 1
    assert "ridge" in caplog.text
    assert "coarse" in caplog.text


def test_evaluate_with_intermediate_reports_pooled_masks_nan_steps(caplog):
    """LOO + r2 + pruning: NaN intermediate values are NOT published.

    On the first LOO fold the pooled r2 over a single pair is NaN (r2 is
    undefined on <2 samples). Such steps must be skipped in trial.report —
    Optuna pruners cannot compare NaN. Once the accumulated rows admit a
    finite pooled r2 (from the 2nd pair on), the steps are published.

    Regression: the transient pooled failure on the
    first fold must NOT emit the fallback WARNING — the final pooled value
    is valid, so no metric degradation happened.
    """
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(20, 3))
    y = pd.Series(X.iloc[:, 0] * 2.0 + rng.randn(20))

    class LinearModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            import numpy.linalg as la

            Xt = np.column_stack([np.ones(len(Xtr)), np.asarray(Xtr)])
            self.coef_, _, _, _ = la.lstsq(Xt, np.asarray(ytr), rcond=None)
            return self

        def predict(self, Xte):
            return np.column_stack([np.ones(len(Xte)), np.asarray(Xte)]) @ self.coef_

    scorer = get_scorer_object("r2")
    with caplog.at_level(logging.WARNING):
        _evaluate_with_intermediate_reports(
            LinearModel(),
            X,
            y,
            split=FoldSplitSettings(
                method="loo",
                n_folds=5,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=True,
                algo_name="ridge",
                phase_name="coarse",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated
    # The first 1-row LOO step has an undefined pooled r2 (NaN) and must NOT
    # be published; the remaining steps (>= 2 accumulated pairs) are finite.
    steps = [call.kwargs["step"] for call in trial.report.call_args_list]
    assert 1 not in steps
    assert len(steps) == 19  # 20 LOO folds minus the first NaN step
    assert steps == list(range(2, 21))
    values = [call.args[0] for call in trial.report.call_args_list]
    assert all(np.isfinite(v) for v in values)
    # should_prune is still consulted on every fold.
    assert trial.should_prune.call_count == 20
    # No fallback WARNING: the final pooled value is valid.
    assert "Pooled evaluation of the metric is not available" not in caplog.text


def test_evaluate_with_intermediate_reports_pooled_publishes_finite_steps():
    """k_fold + r2 + pruning: finite pooled steps are published per fold."""
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(X.iloc[:, 0] * 2.0 + rng.randn(120))

    class LinearModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            import numpy.linalg as la

            Xt = np.column_stack([np.ones(len(Xtr)), np.asarray(Xtr)])
            self.coef_, _, _, _ = la.lstsq(Xt, np.asarray(ytr), rcond=None)
            return self

        def predict(self, Xte):
            return np.column_stack([np.ones(len(Xte)), np.asarray(Xte)]) @ self.coef_

    scorer = get_scorer_object("r2")
    _evaluate_with_intermediate_reports(
        LinearModel(),
        X,
        y,
        split=FoldSplitSettings(
            method="k_fold",
            n_folds=4,
            test_size=0.2,
            random_state=42,
        ),
        scoring=FoldScoringSettings(
            scorer=scorer,
            pool_metric=True,
            algo_name="",
            phase_name="",
        ),
        report=ReportSettings(trial=trial, step_offset=0),
        repeats=RepeatSettings(),
    ).aggregated
    # 4 folds → 4 published steps (all finite for k_fold).
    assert trial.report.call_count == 4
    steps = [call.kwargs["step"] for call in trial.report.call_args_list]
    assert steps == [1, 2, 3, 4]
    values = [call.args[0] for call in trial.report.call_args_list]
    assert all(np.isfinite(v) for v in values)


def test_evaluate_with_intermediate_reports_fallback_warns_once(caplog):
    """The pruning-path pooled fallback emits one WARNING per (algo, phase).

    Run twice with the same (algorithm, phase) pair: the WARNING is logged
    only on the first occurrence (deduplication).
    """
    from configurable_automl_engine.common import metrics as metrics_mod

    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(30, 3))
    y = pd.Series(rng.randn(30))

    class FakeModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    class LambdaScorer:
        """A scorer without _score_func: pooling is impossible."""

        def __call__(self, estimator, Xte, yte):
            return 0.7

    metrics_mod.reset_pooled_fallback_warnings()
    with caplog.at_level(logging.WARNING):
        for _ in range(2):
            pooled = _evaluate_with_intermediate_reports(
                FakeModel(),
                X,
                y,
                split=FoldSplitSettings(
                    method="k_fold",
                    n_folds=3,
                    test_size=0.2,
                    random_state=42,
                ),
                scoring=FoldScoringSettings(
                    scorer=LambdaScorer(),
                    pool_metric=True,
                    algo_name="ridge",
                    phase_name="coarse",
                ),
                report=ReportSettings(trial=trial, step_offset=0),
                repeats=RepeatSettings(),
            ).aggregated
            assert pooled == pytest.approx(0.7)
    assert caplog.text.count("Pooled evaluation of the metric is not available") == 1


def test_evaluate_with_intermediate_reports_per_fold_fallback_scorer_raises(
    caplog,
):
    """A per-fold fallback scorer exception is swallowed; WARNING still fires.

    Covers the ``except Exception: pass`` branch inside the fold loop:
    the per-fold scorer used as the fallback may itself raise
    (e.g. an unpoolable scorer that breaks on a degenerate fold). The step is
    skipped (nothing published), and the FINAL return point emits the single
    fallback WARNING because the pooled value remains impossible.
    """
    from configurable_automl_engine.common import metrics as metrics_mod

    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(30, 3))
    y = pd.Series(rng.randn(30))

    class FakeModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    class ExplodingScorer:
        """Neither poolable nor per-fold scorable: everything raises."""

        def __call__(self, estimator, Xte, yte):
            raise RuntimeError("per-fold scoring exploded")

    metrics_mod.reset_pooled_fallback_warnings()
    with caplog.at_level(logging.WARNING):
        result = _evaluate_with_intermediate_reports(
            FakeModel(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=3,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=ExplodingScorer(),
                pool_metric=True,
                algo_name="ridge",
                phase_name="coarse",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated
    # No intermediate step could be published (running value stays NaN), and
    # the final pooled value is impossible too → NaN + one fallback WARNING.
    assert np.isnan(result)
    assert trial.report.call_count == 0
    assert caplog.text.count("Pooled evaluation of the metric is not available") == 1


def test_optimize_pooled_fallback_warns_once_with_phase_name(toy_data, caplog):
    """optimize() with a non-poolable scorer: WARNING once per (algo, phase).

    With a scorer factory returning a bare callable (no private sklearn
    attributes) the pooled path cannot run and every trial falls back to the
    per-fold mean. The WARNING is deduplicated per (algorithm, phase): the
    phase label is taken from ``optimize(phase_name=...)``.
    """
    from configurable_automl_engine.common import metrics as metrics_mod

    X, y = toy_data

    def bare_scorer_factory(name: str):
        del name
        # A scorer callable without _score_func/_sign/_kwargs: pooling
        # impossible, the per-fold fallback is used.
        return lambda est, Xv, yv: 0.7

    metrics_mod.reset_pooled_fallback_warnings()
    with (
        caplog.at_level(logging.WARNING),
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", bare_scorer_factory),
    ):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=3,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            phase_name="coarse",
            space_overrides={"ridge": _make_quality_space()},
        ))
        assert opt_res is not None

    count = caplog.text.count("Pooled evaluation of the metric is not available")
    assert count == 1
    assert "ridge" in caplog.text
    assert "coarse" in caplog.text


def test_evaluate_pooled_cv_skips_failed_fold_rows(caplog):
    """A fold raising TypeError in fit does NOT abort the trial but PENALIZES it.

    The regression covered: with the legacy cross_val_score
    (error_score=np.nan) a failed fold became NaN — a model crashing on part
    of the folds must not win over an honest one. The failed fold's rows do
    not abort the trial, a warning is logged, and the trial estimate becomes
    NaN (the worst outcome).
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class TypeErrorOnFirstFold(BaseEstimator, RegressorMixin):
        # Class-level counter survives clone() (which rebuilds fresh
        # instances per fold), so only the first fold raises.
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            TypeErrorOnFirstFold._folds_fitted += 1
            if TypeErrorOnFirstFold._folds_fitted == 1:
                raise TypeError("boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("rmse")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            TypeErrorOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    # The trial completes but with the NaN estimate (worst outcome): the
    # caller turns it into HPO_WORST_SCORE.
    assert np.isnan(pooled)
    assert "penalized" in caplog.text
    assert "TypeError" in caplog.text


def test_evaluate_pooled_cv_predict_error_skips_fold(caplog):
    """A fold raising in predict (not fit) is PENALIZED the same way."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class KeyErrorOnSecondFold(BaseEstimator, RegressorMixin):
        _folds_predicted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            KeyErrorOnSecondFold._folds_predicted += 1
            if KeyErrorOnSecondFold._folds_predicted == 2:
                raise KeyError("boom on fold 2")
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("rmse")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            KeyErrorOnSecondFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    assert np.isnan(pooled)
    assert "KeyError" in caplog.text
    assert "penalized" in caplog.text


def test_evaluate_pooled_cv_all_folds_failed_raises_valueerror(caplog):
    """Every fold failing → ValueError (the "no valid result" contract).

    The ValueError is non-fatal in the tuner: the trial is pruned instead of
    aborting the whole HPO run (matching the legacy cross_val_score behavior
    when the estimate is impossible).
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class AlwaysFails(BaseEstimator, RegressorMixin):
        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            raise IndexError("always boom")

    scorer = get_scorer_object("rmse")
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError, match=r"All 4 fold\(s\) failed"):
            _evaluate_pooled_cv(
                AlwaysFails(),
                X,
                y,
                split=FoldSplitSettings(
                    method="k_fold",
                    n_folds=4,
                    test_size=0.2,
                    random_state=42,
                ),
                scoring=FoldScoringSettings(
                    scorer=scorer,
                    pool_metric=False,
                    algo_name="",
                    phase_name="",
                ),
                repeats=RepeatSettings(),
            ).aggregated
    # Each failing fold is reported with a warning.
    assert caplog.text.count("penalized") == 4


def test_evaluate_pooled_cv_failed_fold_fallback_mean(caplog):
    """On the non-poolable path a failing fold PENALIZES the mean (NaN)."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class FakeModel(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            FakeModel._folds_fitted += 1
            if FakeModel._folds_fitted == 1:
                raise ValueError("boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    class LambdaScorer:
        """A scorer without _score_func: pooling is impossible."""

        def __call__(self, estimator, Xte, yte):
            return 0.7

    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            FakeModel(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=LambdaScorer(),
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    assert np.isnan(pooled)
    assert "penalized" in caplog.text


def test_evaluate_pooled_cv_failed_scoring_fallback_mean(caplog):
    """On the non-poolable path a fold whose SCORING fails PENALIZES the mean."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class FakeModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    class FailingScorer:
        """A scorer without _score_func failing on its first call."""

        def __init__(self):
            self.calls = 0

        def __call__(self, estimator, Xte, yte):
            self.calls += 1
            if self.calls == 1:
                raise KeyError("boom on fold 1 scoring")
            return 0.7

    scorer = FailingScorer()
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            FakeModel(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    # The failed fold penalizes the mean: [NaN, 0.7, 0.7, 0.7] → NaN.
    assert np.isnan(pooled)
    assert "KeyError" in caplog.text
    assert "penalized" in caplog.text


def test_evaluate_pooled_cv_scoring_all_folds_failed_returns_nan(caplog):
    """All folds failing at the SCORING stage returns NaN (not ValueError).

    Documented asymmetry: a fatal ``cross_val_score``
    raises ``ValueError`` only when every FIT fails. When the fits succeed
    but every score is impossible (e.g. a scorer whose raw metric fails on
    every per-fold vector), the legacy behavior is an all-NaN estimate — the
    trial completes with the worst score (``HPO_WORST_SCORE`` at the caller),
    not a pruned trial. ``_evaluate_pooled_cv`` mirrors exactly that: the
    per-fold pile-up of scoring failures returns NaN.
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class FakeModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    class AlwaysFailingRawMetric:
        """Poolable scorer whose raw metric raises on ANY input vector."""

        _score_func = staticmethod(
            lambda yt, yp: (_ for _ in ()).throw(ValueError("raw metric boom"))
        )
        _sign = -1
        _kwargs = {}

        def __call__(self, estimator, Xte, yte):
            return -0.5

    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            FakeModel(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=AlwaysFailingRawMetric(),
                pool_metric=False,
                algo_name="ridge",
                phase_name="unique-phase-135-scoring-asymmetry",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    # The pooled vector AND every per-fold pair fail → NaN (the caller turns
    # it into HPO_WORST_SCORE, exactly like the legacy all-NaN cross_val_score).
    assert np.isnan(pooled)
    # The fallback WARNING is emitted (the pooled value is impossible).
    assert "Pooled evaluation of the metric is not available" in caplog.text


def test_evaluate_with_intermediate_reports_pooled_skips_failed_fold(caplog):
    """Pruning + non-additive metric: a fold raising TypeError is PENALIZED.

    The regression in the pruning branch: the fold's rows do not abort the
    trial, a warning is logged, the remaining folds are still published as
    intermediate steps, but the FINAL estimate is NaN — the worst outcome.
    """
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(X.iloc[:, 0] * 2.0 + rng.randn(120))

    class TypeErrorOnFirstFold(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            TypeErrorOnFirstFold._folds_fitted += 1
            if TypeErrorOnFirstFold._folds_fitted == 1:
                raise TypeError("boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("r2")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_with_intermediate_reports(
            TypeErrorOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=True,
                algo_name="",
                phase_name="",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated
    # The trial completes with the NaN estimate (worst outcome).
    assert np.isnan(pooled)
    assert "TypeError" in caplog.text
    assert "penalized" in caplog.text
    # The surviving folds (2..4) are still published as intermediate steps.
    steps = [call.kwargs["step"] for call in trial.report.call_args_list]
    assert steps == [2, 3, 4]
    assert all(np.isfinite(call.args[0]) for call in trial.report.call_args_list)


def test_evaluate_with_intermediate_reports_pooled_predict_error_skips_fold(caplog):
    """Pruning + non-additive metric: a fold raising in PREDICT is PENALIZED."""
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(X.iloc[:, 0] * 2.0 + rng.randn(120))

    class PredictErrorOnFirstFold(BaseEstimator, RegressorMixin):
        _folds_predicted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            PredictErrorOnFirstFold._folds_predicted += 1
            if PredictErrorOnFirstFold._folds_predicted == 1:
                raise KeyError("boom on fold 1 predict")
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("r2")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_with_intermediate_reports(
            PredictErrorOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=True,
                algo_name="",
                phase_name="",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated
    assert np.isnan(pooled)
    assert "KeyError" in caplog.text
    assert "penalized" in caplog.text
    steps = [call.kwargs["step"] for call in trial.report.call_args_list]
    assert steps == [2, 3, 4]


def test_evaluate_with_intermediate_reports_additive_skips_failed_fold(caplog):
    """Pruning + additive metric: a failing fold PENALIZES the final mean.

    The FINAL estimate is NaN (worst outcome), while the surviving folds are
    still published as intermediate steps for the pruner.
    """
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(rng.randn(120))

    class ConstantPredict(BaseEstimator, RegressorMixin):
        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    def scorer(est, Xte, yte):
        """Fails on the first fold's scoring call, then succeeds."""
        if not hasattr(scorer, "_calls"):
            scorer._calls = 0
        scorer._calls += 1
        if scorer._calls == 1:
            raise TypeError("boom on fold 1 scoring")
        return float(np.mean(est.predict(Xte)))

    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_with_intermediate_reports(
            ConstantPredict(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated
    assert np.isnan(pooled)
    assert "TypeError" in caplog.text
    assert "penalized" in caplog.text
    # The failed fold is penalized in the final mean; the surviving folds are
    # still published as intermediate steps.
    steps = [call.kwargs["step"] for call in trial.report.call_args_list]
    assert steps == [2, 3, 4]
    assert all(
        call.args[0] == pytest.approx(0.7) for call in trial.report.call_args_list
    )


def test_evaluate_with_intermediate_reports_all_folds_failed_raises_valueerror(caplog):
    """Pruning branch: every fold failing → ValueError (non-fatal)."""
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(rng.randn(120))

    class AlwaysFails(BaseEstimator, RegressorMixin):
        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            raise KeyError("always boom")

    scorer = get_scorer_object("r2")
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ValueError, match=r"All 4 fold\(s\) failed"):
            _evaluate_with_intermediate_reports(
                AlwaysFails(),
                X,
                y,
                split=FoldSplitSettings(
                    method="k_fold",
                    n_folds=4,
                    test_size=0.2,
                    random_state=42,
                ),
                scoring=FoldScoringSettings(
                    scorer=scorer,
                    pool_metric=True,
                    algo_name="",
                    phase_name="",
                ),
                report=ReportSettings(trial=trial, step_offset=0),
                repeats=RepeatSettings(),
            ).aggregated
    assert caplog.text.count("penalized") == 4
    # Failing folds publish nothing: no intermediate report, no prune query.
    trial.report.assert_not_called()


def test_evaluate_pooled_cv_fatal_fold_exception_propagates():
    """A fold raising MemoryError propagates — the circuit breaker stays active.

    The fold-skip treatment applies ONLY to non-fatal
    exception types (TypeError/KeyError/IndexError/ValueError). Fatal types
    (MemoryError/RuntimeError/InvalidDataError) must reach ``handle_failure``
    so the consecutive-fatal-failures counter keeps working on the
    pooled/pruning paths — they are NOT silently swallowed like legacy
    ``cross_val_score(error_score=nan)`` did.
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class AlwaysOOM(BaseEstimator, RegressorMixin):
        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            raise MemoryError("oom on every fold")

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("rmse")
    with pytest.raises(MemoryError, match="oom on every fold"):
        _evaluate_pooled_cv(
            AlwaysOOM(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated


def test_evaluate_pooled_cv_runtimeerror_fold_propagates():
    """A partial-fold RuntimeError propagates from _evaluate_pooled_cv."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class BoomOnFirstFit(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            BoomOnFirstFit._folds_fitted += 1
            if BoomOnFirstFit._folds_fitted == 1:
                raise RuntimeError("runtime boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("rmse")
    with pytest.raises(RuntimeError, match="runtime boom on fold 1"):
        _evaluate_pooled_cv(
            BoomOnFirstFit(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated


def test_evaluate_with_intermediate_reports_fatal_fold_exception_propagates():
    """The pruning branch also lets fatal fold exceptions through."""
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(rng.randn(120))

    class BoomOnFirstFit(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            BoomOnFirstFit._folds_fitted += 1
            if BoomOnFirstFit._folds_fitted == 1:
                raise RuntimeError("runtime boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("r2")
    with pytest.raises(RuntimeError, match="runtime boom on fold 1"):
        _evaluate_with_intermediate_reports(
            BoomOnFirstFit(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=True,
                algo_name="",
                phase_name="",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated


def test_evaluate_with_intermediate_reports_additive_fatal_scorer_exception_propagates():
    """A fatal exception from the per-fold SCORER also propagates (additive)."""
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(rng.randn(120))

    class ConstantPredict(BaseEstimator, RegressorMixin):
        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    def scorer(est, Xte, yte):
        raise MemoryError("oom in scoring")

    with pytest.raises(MemoryError, match="oom in scoring"):
        _evaluate_with_intermediate_reports(
            ConstantPredict(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated


# ──────────────────────────────────────────────────────────────────────────────
# End-to-end tests of optimize() with real Optuna pruners
# ──────────────────────────────────────────────────────────────────────────────
@pytest.fixture
def quality_patches():
    """Patches are active for the duration of the test: a deterministic model and scorer."""
    with (
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
    ):
        yield


def test_optimize_pruning_median_prunes_bad_trials(toy_data, quality_patches, caplog):
    """MedianPruner prunes the deliberately bad trials before all folds complete.

    Even trials are good (quality=0.9), odd trials are deliberately bad (0.05).
    After the first completed trial, every bad trial is pruned on the very first
    fold. The best result is selected only from completed trials, and the fact
    of pruning is recorded in the logs.
    """
    X, y = toy_data

    with caplog.at_level(logging.INFO):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))
        assert opt_res is not None
        model, params, score = opt_res.model, opt_res.params, opt_res.score

    # The best trial completed fully and has maximum quality.
    assert score == pytest.approx(0.9)
    assert params is not None
    assert model is not None

    # The fact and the count of prunings are recorded in the logs.
    assert "Early stopping: pruned 2 of 4 trials" in caplog.text
    assert "Early stopping enabled: strategy=median" in caplog.text


def test_optimize_pruning_hyperband_prunes_bad_trials(
    toy_data, quality_patches, caplog
):
    """HyperbandPruner also prunes some of the trials."""
    X, y = toy_data

    with caplog.at_level(logging.INFO):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=8,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "hyperband",
                "min_steps": 1,
                "reduction_factor": 2,
            },
        ))
        assert opt_res is not None
        model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert score == pytest.approx(0.9)
    assert params is not None
    assert model is not None
    assert "Early stopping: pruned" in caplog.text
    assert "strategy=hyperband" in caplog.text


def test_optimize_pruning_all_trials_pruned_returns_no_results(
    toy_data, quality_patches, mocker, caplog
):
    """All trials are pruned → the "no results" scenario.

    Previously optimize() returned a "magic" constant -3.4028235e38, which
    looked like a valid result to the orchestrator. Now a complete failure is
    signaled by returning None throughout.

    In addition, the decision is made by explicitly counting the trial states
    (n_completed == 0) rather than by catching a ValueError from
    study.best_params; the state counters are logged for observability.
    """
    X, y = toy_data

    # Force every trial to be pruned at the very first step.
    mocker.patch.object(
        hpo_runner.optuna.trial.Trial, "should_prune", return_value=True
    )

    with caplog.at_level(logging.INFO):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))
        assert opt_res is None
    # The state-counter log: 4 pruned, 0 completed, 0 failed.
    assert "Trial states for algorithm 'ridge'" in caplog.text
    assert "completed=0, pruned=4, failed=0" in caplog.text
    assert "no completed trials" in caplog.text


def test_optimize_pruning_single_trial_pruned_returns_no_results(
    toy_data, quality_patches, mocker
):
    """n_trials=1 and the single trial is pruned → (None, None, None).

    The "all pruned" edge case with the minimum possible number of trials.
    """
    X, y = toy_data

    mocker.patch.object(
        hpo_runner.optuna.trial.Trial, "should_prune", return_value=True
    )

    opt_res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=42,
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    ))
    assert opt_res is None


def _make_study_with_states(
    states: list[optuna.trial.TrialState],
) -> optuna.Study:
    """Build a real Optuna study with trials in the given states.

    The ``catch`` option in ``study.optimize`` is not used by the tuner, so
    "live" FAIL trials (an exception from the objective) propagate outward and
    interrupt the run. To verify the explicit state counting, we fill a real
    study with pre-created trials and replace ``study.optimize`` with a no-op —
    get_trials() will return exactly these states.
    """
    study = optuna.create_study(direction="maximize")
    for state in states:
        study.add_trial(
            optuna.trial.create_trial(state=state, params={}, distributions={})
        )
    return study


def test_optimize_all_trials_failed_returns_no_results(
    toy_data, quality_patches, mocker
):
    """All trials FAILED → (None, None, None).

    Trials in the FAILED state appear in Optuna when the objective raises an
    exception that was not converted into optuna.TrialPruned. The explicit
    state counting (n_completed == 0) must disqualify the algorithm in this
    case too, without relying on a ValueError from study.best_params.
    """
    X, y = toy_data
    study = _make_study_with_states([optuna.trial.TrialState.FAIL] * 3)
    mocker.patch.object(hpo_runner.optuna, "create_study", return_value=study)
    mocker.patch.object(study, "optimize")

    opt_res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=3,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=42,
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    ))
    assert opt_res is None


def test_optimize_pruned_and_failed_mix_returns_no_results(
    toy_data, quality_patches, mocker
):
    """A mix of PRUNED + FAILED without COMPLETED → (None, None, None).

    There are no completed trials at all — the algorithm is disqualified even
    if some trials were pruned by the pruner and some failed.
    """
    X, y = toy_data
    study = _make_study_with_states(
        [
            optuna.trial.TrialState.PRUNED,
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.PRUNED,
            optuna.trial.TrialState.FAIL,
        ]
    )
    mocker.patch.object(hpo_runner.optuna, "create_study", return_value=study)
    mocker.patch.object(study, "optimize")

    opt_res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=42,
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    ))
    assert opt_res is None


def test_optimize_pruning_nonfinite_score_uses_worst_score(toy_data, quality_patches):
    """A non-finite avg_score in the pruning branch → the trial gets HPO_WORST_SCORE.

    Covers the ``if not np.isfinite(avg_score)`` branch inside the
    ``_evaluate_with_intermediate_reports`` path: all trials complete with the
    "worst score" but are not pruned, so optimize() returns HPO_WORST_SCORE
    with valid parameters — and it is the valid_results filter in the
    orchestrator that discards such a result.
    """
    X, y = toy_data

    def fake_evaluate(
        estimator,
        X,
        y,
        *,
        split,
        scoring,
        report,
        repeats,
        oof_out=None,
    ):
        del estimator, X, y, split, scoring, report, repeats
        return RepeatScores(aggregated=np.nan)

    with patch.object(
        hpo_evaluation, "_evaluate_with_intermediate_reports", fake_evaluate
    ):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=2,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))
        assert opt_res is not None
        model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert score == HPO_WORST_SCORE
    assert params is not None
    assert model is not None


def test_optimize_pruning_not_applied_for_train_test_split(
    toy_data, quality_patches, caplog
):
    """Hold-out without steps: the pruner is not applied, all trials complete."""
    X, y = toy_data

    with caplog.at_level(logging.WARNING):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
            validation_strategy="train_test_split",
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))
        assert opt_res is not None
        _model, params, score = opt_res.model, opt_res.params, opt_res.score

    # All trials completed — the best one was found by the usual maximization rule.
    assert score == pytest.approx(0.9)
    assert params is not None
    assert "has no intermediate steps — pruning will not be applied" in caplog.text


def test_optimize_pruning_loo_works(toy_data, quality_patches):
    """LOO, as a strategy with natural steps, works with pruning."""
    X, y = toy_data
    # 30 rows keep the LOO path (one fold per row) while cutting the fold
    # count fourfold compared with the shared fixture.
    X = X.iloc[:30].reset_index(drop=True)
    y = y.iloc[:30].reset_index(drop=True)

    opt_res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
        validation_strategy="loo",
        random_state=42,
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    ))
    assert opt_res is not None
    model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert score == pytest.approx(0.9)
    assert params is not None
    assert model is not None


def test_optimize_pruning_with_initial_params_refine(toy_data, quality_patches):
    """refine (initial_params + enqueue_trial) is compatible with pruning."""
    X, y = toy_data

    opt_res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=3,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=42,
        initial_params={"quality": 0.9},
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    ))
    assert opt_res is not None
    _model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert score == pytest.approx(0.9)
    assert params is not None


def test_optimize_pruning_two_folds_edge_case(toy_data, quality_patches):
    """A small number of folds (2) works with pruning (edge scenario)."""
    X, y = toy_data

    opt_res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
        validation_strategy="k_fold",
        n_folds=2,
        random_state=42,
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    ))
    assert opt_res is not None
    model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert score == pytest.approx(0.9)
    assert params is not None
    assert model is not None


# ──────────────────────────────────────────────────────────────────────────────
# Backward compatibility
# ──────────────────────────────────────────────────────────────────────────────
def test_optimize_without_pruning_never_reports(toy_data):
    """Without the pruning block, no intermediate results are published — the
    behavior is identical to the current one (every trial runs to completion)."""
    X, y = toy_data

    # Mock the environment so we reliably hit the cross_val_score branch
    # (as in the old code), and control the trial.report calls.
    report_mock = MagicMock()
    with (
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(
            hpo_evaluation.model_selection,
            "cross_val_score",
            lambda est, Xt, yt, cv=None, scoring=None, n_jobs=1: [0.5, 0.5, 0.5],
        ),
        patch.object(hpo_runner.optuna.trial.Trial, "report", report_mock),
    ):
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=2,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
        ))

    report_mock.assert_not_called()


def test_optimize_disabled_pruning_uses_nop_pruner(toy_data):
    """With pruning disabled the study is created with NopPruner — full trial
    execution is guaranteed even with random report() calls."""
    X, y = toy_data

    with (
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(
            hpo_runner.optuna, "create_study", wraps=hpo_runner.optuna.create_study
        ) as mock_create_study,
    ):
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
        ))

    assert isinstance(mock_create_study.call_args.kwargs["pruner"], NopPruner)


def test_optimize_enabled_pruning_uses_configured_pruner(toy_data):
    """With pruning enabled, the configured pruner is attached to the study."""
    X, y = toy_data

    with (
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(
            hpo_runner.optuna, "create_study", wraps=hpo_runner.optuna.create_study
        ) as mock_create_study,
    ):
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=2,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))

    pruner = mock_create_study.call_args.kwargs["pruner"]
    assert isinstance(pruner, MedianPruner)
    assert pruner._n_warmup_steps == 1


def test_optimize_pruned_trials_not_fatal(toy_data, quality_patches, caplog):
    """Pruned trials do not increase the fatal-failure counter.

    Many consecutively pruned trials do not disqualify the algorithm.
    """
    X, y = toy_data
    n_trials = 12

    opt_res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=n_trials,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=42,
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    ))
    assert opt_res is not None
    _model, _params, score = opt_res.model, opt_res.params, opt_res.score

    # The optimization completed without InvalidAlgorithmError.
    assert score == pytest.approx(0.9)
    assert "disqualified" not in caplog.text


# ──────────────────────────────────────────────────────────────────────────────
# End-to-end scenario through training_engine (config -> train_best_model)
# ──────────────────────────────────────────────────────────────────────────────
def test_train_best_model_with_pruning_e2e(tmp_path: Path) -> None:
    """End-to-end scenario: a config with general.pruning.enable=true goes
    through train_best_model without errors."""
    from pathlib import Path as _Path

    from sklearn.datasets import make_regression

    from configurable_automl_engine.training_engine import train_best_model

    model_path = tmp_path / "models" / "best_model.pkl"
    config = {
        "general": {
            "comparison_metric": "r2",
            "path_to_model": str(model_path),
            "validation_strategy": "k_fold",
            "n_folds": 2,
            "phases": [
                {"name": "search", "n_trials": 2, "action": "all_algorithms"},
                {
                    "name": "final_select",
                    "n_trials": 1,
                    "action": "select",
                    "strategy": "cv_best",
                    "output": "winner",
                },
            ],
            "pruning": {
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        },
        "algorithms": {"ridge": {"enable": True}},
    }

    X, y = make_regression(n_samples=120, n_features=5, noise=0.1, random_state=42)
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    df["target"] = y

    result = train_best_model(config=config, df=df, target="target")

    assert result["algorithm"] == "ridge"
    assert isinstance(result["score"], float)
    assert result["params"]
    assert _Path(result["model_path"]).exists()


# ──────────────────────────────────────────────────────────────────────────────
# auto + pruning: fold-count synchronization
# ──────────────────────────────────────────────────────────────────────────────
def test_optimize_auto_kfold_pruning_passes_resolved_k():
    """auto→kfold (k=10) + pruning: the resolved k is passed to
    _evaluate_with_intermediate_reports, not the original n_folds.

    This test fails on the old code: before the fix, the early-stopping branch
    received n_folds=5 (the default) instead of auto_decision['k']=10, and
    iter_splits fell back to the default fold count (desynchronized from
    cross_val_score(cv=cv_obj)).
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((400, 5)))
    y = pd.Series(rng.random(400))

    captured = {}

    def fake_make_cv(
        n_samples,
        *,
        validation_strategy,
        n_folds,
        random_state,
        test_size,
        n_features=None,
        n_repeats=None,
    ):
        # auto resolves to kfold with k=10 (the decision returned by make_cv).
        return (
            "k_fold",
            KFold(n_splits=10, shuffle=True, random_state=random_state),
            {"method": "kfold", "k": 10, "average_test_size": 40.0},
        )

    def fake_evaluate(
        estimator,
        X,
        y,
        *,
        split,
        scoring,
        report,
        repeats,
        oof_out=None,
    ):
        captured["method"] = split.method
        captured["n_folds"] = split.n_folds
        return RepeatScores(aggregated=0.9)

    with (
        patch.object(hpo_runner, "make_cv", fake_make_cv),
        patch.object(hpo_runner, "get_effective_train_size", lambda *a, **k: 360),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(
            hpo_evaluation, "_evaluate_with_intermediate_reports", fake_evaluate
        ),
    ):
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="auto",
            n_folds=5,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))

    assert captured["method"] == "k_fold"
    assert captured["n_folds"] == 10


def test_optimize_auto_kfold_pruning_integration_seven_reports():
    """Integration: N=150/P=5 → auto resolves to k=7; the pruning branch runs
    exactly 7 folds and publishes 7 intermediate steps.

    On the old code there would be 5 steps (the default n_folds), i.e. the
    score would diverge from the non-pruning cross_val_score(cv=KFold(7))
    branch.
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((150, 5)))
    y = pd.Series(rng.random(150))

    # The heuristic for this data must select k-fold with k=7.
    from configurable_automl_engine.common.validation_utils import (
        choose_validation_method,
    )

    decision = choose_validation_method(150, 5)
    assert decision == {"method": "kfold", "k": 7, "average_test_size": 21.4}

    report_steps: list[int] = []

    def fake_report(self, value, step):
        report_steps.append(step)

    with (
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(hpo_runner.optuna.trial.Trial, "report", fake_report),
    ):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="auto",
            n_folds=5,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 5,
            },
        ))
        assert opt_res is not None
        _model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert score == pytest.approx(0.9)
    assert params is not None
    # Exactly k=7 intermediate reports (steps 1..7) — one per fold.
    assert report_steps == list(range(1, 8))


def test_optimize_auto_pruning_parity_with_cross_val():
    """Parity: auto→kfold uses the same fold count (k) with and without
    pruning — the scores do not diverge between the branches."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((150, 5)))  # auto -> k=7
    y = pd.Series(rng.random(150))

    iter_splits_calls: list[tuple[str | None, int | None]] = []
    real_iter_splits = hpo_evaluation.iter_splits

    def spy_iter_splits(*args, **kwargs):
        iter_splits_calls.append((kwargs.get("method"), kwargs.get("n_folds")))
        yield from real_iter_splits(*args, **kwargs)

    with (
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(hpo_evaluation, "iter_splits", spy_iter_splits),
    ):
        # Without pruning: evaluation via iter_splits(method='k_fold',
        # n_folds=k) in the pooled path (r2 is non-additive).
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="auto",
            n_folds=5,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
        ))
        # With pruning: evaluation via iter_splits(method='k_fold', n_folds=k).
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="auto",
            n_folds=5,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 5,
            },
        ))

    # Both branches evaluate on the same folds (k=7): the scores do not
    # diverge between the pruning and non-pruning paths.
    assert iter_splits_calls == [("k_fold", 7), ("k_fold", 7)]


def test_optimize_auto_no_features_fallback_clamps_n_folds():
    """Negative scenario: auto without P (fallback, decision=None) with n_folds=1.

    make_cv clamps k = max(2, n_folds) via resolve_auto_no_features_fallback;
    the pruning branch must repeat the same clamping, otherwise
    KFold(n_splits=1) inside iter_splits would crash (a latent failure).
    """
    # Zero features — P is unavailable, the make_cv fallback branch kicks in.
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((400, 0)))
    y = pd.Series(rng.random(400))

    captured = {}

    def fake_evaluate(
        estimator,
        X,
        y,
        *,
        split,
        scoring,
        report,
        repeats,
        oof_out=None,
    ):
        captured["method"] = split.method
        captured["n_folds"] = split.n_folds
        return RepeatScores(aggregated=0.9)

    with (
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(
            hpo_evaluation, "_evaluate_with_intermediate_reports", fake_evaluate
        ),
    ):
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="auto",
            n_folds=1,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))

    # Fallback: method='k_fold' (N is enough), the fold count is clamped to 2.
    assert captured["method"] == "k_fold"
    assert captured["n_folds"] == 2


def test_optimize_auto_kfold_low_confidence_k2():
    """Edge scenario: auto→kfold with k=2 (low confidence) — k is passed
    as is (the max(2, k) clamping does not change the value)."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((31, 16)))  # auto -> kfold k=2
    y = pd.Series(rng.random(31))

    captured = {}

    def fake_make_cv(
        n_samples,
        *,
        validation_strategy,
        n_folds,
        random_state,
        test_size,
        n_features=None,
        n_repeats=None,
    ):
        return (
            "k_fold",
            KFold(n_splits=2, shuffle=True, random_state=random_state),
            {"method": "kfold", "k": 2, "average_test_size": 15.5},
        )

    def fake_evaluate(
        estimator,
        X,
        y,
        *,
        split,
        scoring,
        report,
        repeats,
        oof_out=None,
    ):
        captured["n_folds"] = split.n_folds
        return RepeatScores(aggregated=0.9)

    with (
        patch.object(hpo_runner, "make_cv", fake_make_cv),
        patch.object(hpo_runner, "get_effective_train_size", lambda *a, **k: 16),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(
            hpo_evaluation, "_evaluate_with_intermediate_reports", fake_evaluate
        ),
    ):
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="auto",
            n_folds=5,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))

    assert captured["n_folds"] == 2


def test_optimize_explicit_kfold_pruning_keeps_original_n_folds():
    """Explicit k_fold without regression: the pruning branch receives the
    original n_folds unchanged (no effective clamping is applied)."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((120, 5)))
    y = pd.Series(rng.random(120))

    captured = {}

    def fake_evaluate(
        estimator,
        X,
        y,
        *,
        split,
        scoring,
        report,
        repeats,
        oof_out=None,
    ):
        captured["method"] = split.method
        captured["n_folds"] = split.n_folds
        return RepeatScores(aggregated=0.9)

    with (
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(
            hpo_evaluation, "_evaluate_with_intermediate_reports", fake_evaluate
        ),
    ):
        optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))

    assert captured["method"] == "k_fold"
    assert captured["n_folds"] == 3


def test_optimize_auto_loo_with_pruning_works():
    """auto→LOO (N=10/P=3) + pruning: a strategy with natural steps works;
    the fold count for k-fold is not used."""
    X = pd.DataFrame(np.random.rand(10, 3))
    y = pd.Series(np.random.rand(10))

    report_steps: list[int] = []

    def fake_report(self, value, step):
        report_steps.append(step)

    with (
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
        patch.object(hpo_runner.optuna.trial.Trial, "report", fake_report),
    ):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="auto",
            n_folds=5,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 5,
            },
        ))
        assert opt_res is not None
        _model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert score == pytest.approx(0.9)
    assert params is not None
    # LOO: one step per object (10 objects → 10 reports).
    assert report_steps == list(range(1, 11))


def test_optimize_auto_train_test_split_pruning_not_applied(caplog):
    """auto→train_test_split: there are no natural steps — the pruner is not
    applied and all trials run to completion (documented behavior).

    auto resolves to train_test_split only on large data (N >= 50000).
    To avoid building a 50k-row DataFrame, make_cv is patched with the
    train_test_split decision (the heuristic itself is covered in
    test_validation_auto).
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.random((1000, 5)))
    y = pd.Series(rng.random(1000))

    def fake_make_cv(
        n_samples,
        *,
        validation_strategy,
        n_folds,
        random_state,
        test_size,
        n_features=None,
        n_repeats=None,
    ):
        # The real heuristic would make this decision at N >= 50000.
        return (
            "train_test_split",
            None,
            {
                "method": "train_test_split",
                "test_size": 500,
                "train_size": 49500,
            },
        )

    with (
        caplog.at_level(logging.WARNING),
        patch.object(hpo_runner, "make_cv", fake_make_cv),
        patch.object(hpo_runner, "get_effective_train_size", lambda *a, **k: 49500),
        patch.object(
            hpo_runner, "create_model", lambda algo, **kw: FakeQualityModel(**kw)
        ),
        patch.object(hpo_runner, "_build_scorer", _quality_scorer_factory),
    ):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="auto",
            n_folds=5,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))
        assert opt_res is not None
        _model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert score == pytest.approx(0.9)
    assert params is not None
    assert "has no intermediate steps — pruning will not be applied" in caplog.text


def test_train_best_model_auto_pruning_e2e(tmp_path: Path) -> None:
    """End-to-end scenario: validation_strategy='auto' + pruning.enable=true
    goes through train_best_model; the fold count comes from the auto decision
    (N=150/P=5 → k=7), not from the default n_folds=5."""
    from pathlib import Path as _Path

    from sklearn.datasets import make_regression

    from configurable_automl_engine.training_engine import train_best_model

    model_path = tmp_path / "models" / "best_model.pkl"
    config = {
        "general": {
            "comparison_metric": "r2",
            "path_to_model": str(model_path),
            "validation_strategy": "auto",
            "n_folds": 2,
            "phases": [
                {"name": "search", "n_trials": 2, "action": "all_algorithms"},
                {
                    "name": "final_select",
                    "n_trials": 1,
                    "action": "select",
                    "strategy": "cv_best",
                    "output": "winner",
                },
            ],
            "pruning": {
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        },
        "algorithms": {"ridge": {"enable": True}},
    }

    X, y = make_regression(n_samples=150, n_features=5, noise=0.1, random_state=42)
    df = pd.DataFrame(X, columns=[f"feature_{i}" for i in range(X.shape[1])])
    df["target"] = y

    result = train_best_model(config=config, df=df, target="target")

    assert result["algorithm"] == "ridge"
    assert isinstance(result["score"], float)
    assert result["params"]
    assert _Path(result["model_path"]).exists()


def test_optimize_pruning_with_transferred_history(toy_data, quality_patches):
    """Pruning + transferred TPE history interplay: the phase runs with the
    pruner on the transferred study, keeps the transferred trials as warm-start
    history, and returns ONLY its own (post-transfer) trials."""
    X, y = toy_data

    first = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=42,
        space_overrides={"ridge": _make_quality_space()},
    ))
    assert first is not None
    assert len(first.trials) == 4

    second = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=43,
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 2,
        },
        previous_trials=first.trials,
    ))
    assert second is not None
    # Only the current phase's own trials (numbers >= the transferred count).
    assert len(second.trials) == 4
    assert all(t.number >= 4 for t in second.trials)


# ──────────────────────────────────────────────────────────────────────────────
#  Failed folds are PENALIZED, not silently excluded
# ──────────────────────────────────────────────────────────────────────────────
def test_evaluate_pooled_cv_failed_fold_makes_pooled_value_nan(caplog):
    """A fold failing in fit/predict now PENALIZES the trial.

    With the legacy ``cross_val_score(error_score=np.nan)`` a failed fold
    became NaN — the worst possible outcome — instead of being excluded from
    the estimate. A model that failed on 4 of 5 folds used to score over the
    single "clean" fold and could beat an honest Ridge. The pooled estimate
    must be NaN whenever any fold fails.
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class TypeErrorOnFirstFold(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            TypeErrorOnFirstFold._folds_fitted += 1
            if TypeErrorOnFirstFold._folds_fitted == 1:
                raise TypeError("boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("rmse")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            TypeErrorOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    # The trial must NOT complete with a finite score over the surviving
    # folds: the caller turns the NaN into HPO_WORST_SCORE (the worst
    # outcome). A warning about the failed fold is still logged.
    assert np.isnan(pooled)
    assert "penalized" in caplog.text
    assert "TypeError" in caplog.text


def test_evaluate_pooled_cv_predict_error_makes_pooled_value_nan(caplog):
    """A fold raising in predict (not fit) penalizes the trial the same way."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class KeyErrorOnSecondFold(BaseEstimator, RegressorMixin):
        _folds_predicted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            KeyErrorOnSecondFold._folds_predicted += 1
            if KeyErrorOnSecondFold._folds_predicted == 2:
                raise KeyError("boom on fold 2")
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("rmse")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            KeyErrorOnSecondFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    assert np.isnan(pooled)
    assert "KeyError" in caplog.text


def test_evaluate_pooled_cv_failed_scoring_makes_pooled_value_nan(caplog):
    """On the non-poolable path a failing fold makes the mean NaN.

    A fold whose SCORING fails (non-poolable scorer) is penalized as well:
    the per-fold mean over ``[NaN, 0.7, 0.7, 0.7]`` is NaN, so the caller
    turns the trial into the worst outcome instead of letting the surviving
    folds win.
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class FakeModel(BaseEstimator, RegressorMixin):
        def fit(self, Xtr, ytr):
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    class FailingScorer:
        """A scorer without _score_func failing on its first call."""

        def __init__(self):
            self.calls = 0

        def __call__(self, estimator, Xte, yte):
            self.calls += 1
            if self.calls == 1:
                raise KeyError("boom on fold 1 scoring")
            return 0.7

    scorer = FailingScorer()
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            FakeModel(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    # [NaN, 0.7, 0.7, 0.7] → NaN mean: the failed fold penalizes the trial.
    assert np.isnan(pooled)
    assert "KeyError" in caplog.text
    assert "penalized" in caplog.text


def test_evaluate_pooled_cv_failed_fold_non_poolable_path_fallback_nan(caplog):
    """Non-poolable scorer + pooled fallback: a failed fold's rows are NaN.

    ``fold_pairs`` is used only when the pooled value is impossible. When a
    fold failed, its pair must be (NaN, NaN) so that the per-fold fallback
    mean is NaN — a failed fold cannot be rewarded with a 0.7 score.
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class TypeErrorOnFirstFold(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            TypeErrorOnFirstFold._folds_fitted += 1
            if TypeErrorOnFirstFold._folds_fitted == 1:
                raise TypeError("boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    class LambdaScorer:
        """A scorer without _score_func: pooling is impossible."""

        def __call__(self, estimator, Xte, yte):
            return 0.7

    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            TypeErrorOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=LambdaScorer(),
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    assert np.isnan(pooled)


def test_evaluate_pooled_cv_failed_fold_poolable_scorer_raising_on_pooled_vector(
    caplog,
):
    """Poolable scorer raising on the pooled vector: NaN, not a fold reward.

    The retained per-fold pairs must include the failed fold's (NaN, NaN)
    pair: scoring the pairs must yield NaN (a ValueError on the NaN pair is
    swallowed, so the failed fold cannot produce a finite score).
    """
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(40, 3))
    y = pd.Series(rng.randn(40))

    class TypeErrorOnFirstFold(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            TypeErrorOnFirstFold._folds_fitted += 1
            if TypeErrorOnFirstFold._folds_fitted == 1:
                raise TypeError("boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    class AlwaysFailingRawMetric:
        """Poolable scorer whose raw metric raises on ANY input vector."""

        _score_func = staticmethod(
            lambda yt, yp: (_ for _ in ()).throw(ValueError("raw metric boom"))
        )
        _sign = -1
        _kwargs = {}

        def __call__(self, estimator, Xte, yte):
            return -0.5

    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_pooled_cv(
            TypeErrorOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=AlwaysFailingRawMetric(),
                pool_metric=False,
                algo_name="ridge",
                phase_name="unique-phase-nan-pair",
            ),
            repeats=RepeatSettings(),
        ).aggregated
    assert np.isnan(pooled)


def test_evaluate_with_intermediate_reports_failed_fold_pooled_returns_nan(caplog):
    """Pruning + pooled metric: a failed fold makes the final value NaN.

    The intermediate steps of the surviving folds are still published
    (pruning keeps working), but the FINAL returned value must be NaN —
    the caller turns it into HPO_WORST_SCORE. Without the penalty the
    trial would complete with the pooled value over the surviving folds.
    """
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(X.iloc[:, 0] * 2.0 + rng.randn(120))

    class TypeErrorOnFirstFold(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            TypeErrorOnFirstFold._folds_fitted += 1
            if TypeErrorOnFirstFold._folds_fitted == 1:
                raise TypeError("boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.0)

    scorer = get_scorer_object("r2")
    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_with_intermediate_reports(
            TypeErrorOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=scorer,
                pool_metric=True,
                algo_name="",
                phase_name="",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated
    # The final pooled value is penalized to NaN...
    assert np.isnan(pooled)
    assert "TypeError" in caplog.text
    assert "penalized" in caplog.text
    # ...while the surviving folds are still published for the pruner.
    steps = [call.kwargs["step"] for call in trial.report.call_args_list]
    assert steps == [2, 3, 4]
    assert all(np.isfinite(call.args[0]) for call in trial.report.call_args_list)


def test_evaluate_with_intermediate_reports_additive_failed_fold_nan_mean(caplog):
    """Pruning + additive metric: a failed fold makes the final mean NaN.

    The per-fold mean over ``[NaN, 0.7, 0.7, 0.7]`` is NaN — the additive
    path is penalized exactly like the pooled one.
    """
    trial = MagicMock()
    trial.number = 0
    trial.report = MagicMock()
    trial.should_prune = MagicMock(return_value=False)

    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.randn(120, 4))
    y = pd.Series(rng.randn(120))

    class TypeErrorOnFirstFold(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            TypeErrorOnFirstFold._folds_fitted += 1
            if TypeErrorOnFirstFold._folds_fitted == 1:
                raise TypeError("boom on fold 1")
            return self

        def predict(self, Xte):
            return np.full(len(Xte), 0.7)

    with caplog.at_level(logging.WARNING):
        pooled = _evaluate_with_intermediate_reports(
            TypeErrorOnFirstFold(),
            X,
            y,
            split=FoldSplitSettings(
                method="k_fold",
                n_folds=4,
                test_size=0.2,
                random_state=42,
            ),
            scoring=FoldScoringSettings(
                scorer=lambda est, Xte, yte: float(np.mean(est.predict(Xte))),
                pool_metric=False,
                algo_name="",
                phase_name="",
            ),
            report=ReportSettings(trial=trial, step_offset=0),
            repeats=RepeatSettings(),
        ).aggregated
    assert np.isnan(pooled)
    assert "TypeError" in caplog.text
    # The surviving folds are still published for the pruner.
    steps = [call.kwargs["step"] for call in trial.report.call_args_list]
    assert steps == [2, 3, 4]


def test_optimize_model_failing_one_fold_gets_worst_score(toy_data, caplog):
    """End-to-end: a model failing on one fold completes with the WORST score.

    A model that crashed on 4 of 5 folds used to get a finite score over
    the surviving folds (0.795) and could beat an honest Ridge (0.793).
    Now the trial must complete with HPO_WORST_SCORE, so such a model is
    guaranteed to lose to every honest model.
    """
    X, y = toy_data

    class FailsOnFirstFold(BaseEstimator, RegressorMixin):
        _folds_fitted = 0

        def __init__(self):
            pass

        def fit(self, Xtr, ytr):
            FailsOnFirstFold._folds_fitted += 1
            if FailsOnFirstFold._folds_fitted == 1:
                raise TypeError("boom on first fold")
            return self

        def predict(self, Xte):
            return np.zeros(len(Xte))

    with (
        patch.object(hpo_runner, "create_model", return_value=FailsOnFirstFold()),
        patch.object(
            hpo_runner._OptimizeRunner,
            "assemble_estimator",
            side_effect=lambda model, apply_fs=False, feature_index=None: model,
        ),
    ):
        opt_res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            metric="rmse",
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            fit_best_model=False,
            space_overrides={"ridge": lambda t: {"alpha": 0.1}},
        ))

    # The trial completes with the worst score sentinel — it is guaranteed to
    # lose the comparison against every honest model (the orchestrator drops
    # any score <= WORST_SCORE_THRESHOLD as invalid).
    assert opt_res is not None
    assert opt_res.score == HPO_WORST_SCORE
    assert "failed to fit or predict" in caplog.text
    assert "TypeError" in caplog.text


# ──────────────────────────────────────────────────────────────────────────────
#  Aggregated trial statistics (OptimizeResult.trial_stats)
# ──────────────────────────────────────────────────────────────────────────────
def test_optimize_trial_stats_counts_mixed_states(toy_data, quality_patches):
    """P1: a mix of completed+pruned+failed trials → correct counters and
    score/params.

    Even trials are good (0.9), odd ones deliberately bad (0.05) and get
    pruned by MedianPruner: n_trials=4, n_completed=2, n_pruned=2, n_failed=0;
    the counters are plain ints, and the best score/params come from the
    COMPLETED trials.
    """
    X, y = toy_data
    res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=42,
        fit_best_model=False,
        space_overrides={"ridge": _make_quality_space()},
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    ))
    assert res is not None
    stats = res.trial_stats
    assert stats.n_trials == 4
    assert stats.n_completed == 2
    assert stats.n_pruned == 2
    assert stats.n_failed == 0
    # The counters are normalized to plain ints (not optuna/np.int64).
    assert type(stats.n_trials) is int
    assert type(stats.n_completed) is int
    assert type(stats.n_pruned) is int
    assert type(stats.n_failed) is int
    # The best result comes from the COMPLETED trials.
    assert res.score == pytest.approx(0.9)
    assert res.params is not None
    # Consistent with n_trials_evaluated (the same denominator).
    assert res.n_trials_evaluated == stats.n_completed
    # The phase duration is measured (a non-negative float).
    assert isinstance(stats.duration_seconds, float)
    assert stats.duration_seconds >= 0.0


def test_optimize_trial_stats_pruning_disabled_all_completed(toy_data, quality_patches):
    """Without pruning every trial completes: n_completed == n_trials."""
    X, y = toy_data
    res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=3,
        validation_strategy="train_test_split",
        random_state=42,
        fit_best_model=False,
        space_overrides={"ridge": _make_quality_space()},
    ))
    assert res is not None
    stats = res.trial_stats
    assert stats.n_trials == 3
    assert stats.n_completed == 3
    assert stats.n_pruned == 0
    assert stats.n_failed == 0
    assert res.n_trials_evaluated == 3


def test_optimize_trial_stats_single_trial_pruned_logs_zero_completed(
    toy_data, quality_patches, caplog
):
    """B1: n_trials=1, the single trial pruned → None plus the counters in
    the log.

    ``None`` is the "no valid result" signal and carries no statistics;
    the trial-state log line (completed=0, pruned=1, failed=0) provides
    the observability.
    """
    X, y = toy_data
    mocker_target = hpo_runner.optuna.trial.Trial
    with (
        patch.object(mocker_target, "should_prune", return_value=True),
        caplog.at_level(logging.INFO),
    ):
        res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=1,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))
    assert res is None
    assert "completed=0, pruned=1, failed=0" in caplog.text


def test_optimize_trial_stats_all_pruned_logs_zero_completed(
    toy_data, quality_patches, mocker, caplog
):
    """N1: all PRUNED → None + n_completed=0 + a log line with the counters."""
    X, y = toy_data
    mocker.patch.object(
        hpo_runner.optuna.trial.Trial, "should_prune", return_value=True
    )
    with caplog.at_level(logging.INFO):
        res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=4,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))
    assert res is None
    assert "Trial states for algorithm 'ridge'" in caplog.text
    assert "completed=0, pruned=4, failed=0" in caplog.text


def _patch_optimize_to_add_trials(study: optuna.Study, states: list):
    """Replace ``study.optimize`` with a stub that adds trials IN the phase.

    Trials pre-created BEFORE ``study.optimize`` runs would sit behind the
    phase boundary (``phase_start_number``) and not count as the phase's own
    trials; the stub adds them inside the (mocked) loop, so the runner sees
    them as its own trials — the same way real FAIL/PRUNED trials appear.
    """
    from optuna.trial import create_trial

    def fake_optimize(_objective, n_trials, **kwargs):
        del kwargs
        for state in states[:n_trials]:
            study.add_trial(create_trial(state=state, params={}, distributions={}))

    study.optimize = fake_optimize  # type: ignore[method-assign]


def test_optimize_trial_stats_all_failed_logs_zero_completed(
    toy_data, quality_patches, mocker, caplog
):
    """N2: all FAILED → None + n_completed=0 + a log line with the counters."""
    X, y = toy_data
    study = optuna.create_study(direction="maximize")
    mocker.patch.object(hpo_runner.optuna, "create_study", return_value=study)
    _patch_optimize_to_add_trials(study, [optuna.trial.TrialState.FAIL] * 3)
    with caplog.at_level(logging.INFO):
        res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=3,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
        ))
    assert res is None
    assert "completed=0, pruned=0, failed=3" in caplog.text


def test_optimize_trial_stats_pruned_failed_mix_logs_zero_completed(
    toy_data, quality_patches, mocker, caplog
):
    """N3: a PRUNED+FAILED mix without COMPLETED → None + n_completed=0 + log."""
    X, y = toy_data
    study = optuna.create_study(direction="maximize")
    mocker.patch.object(hpo_runner.optuna, "create_study", return_value=study)
    _patch_optimize_to_add_trials(
        study,
        [
            optuna.trial.TrialState.PRUNED,
            optuna.trial.TrialState.FAIL,
            optuna.trial.TrialState.PRUNED,
        ],
    )
    with caplog.at_level(logging.INFO):
        res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=3,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            space_overrides={"ridge": _make_quality_space()},
        ))
    assert res is None
    assert "completed=0, pruned=2, failed=1" in caplog.text


def test_optimize_trial_stats_refine_with_initial_params_counts_enqueued_trial(
    toy_data, quality_patches
):
    """P3: a refine phase with initial_params (an enqueued trial) → the
    statistics include the enqueued trial: the phase n_trials equals the
    requested number, the enqueued trial runs first and enters the
    counters."""
    X, y = toy_data
    res = optimize(
        algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=3,
        validation_strategy="k_fold",
        n_folds=3,
        random_state=42,
        fit_best_model=False,
        initial_params={"quality": 0.9},
        space_overrides={"ridge": _make_quality_space()},
    ))
    assert res is not None
    stats = res.trial_stats
    assert stats.n_trials == 3
    assert stats.n_completed == 3
    assert stats.n_pruned == 0
    assert stats.n_failed == 0


def test_optimize_trial_stats_previous_trials_not_counted(toy_data):
    """P4: previous_trials transferred from the previous phase → the counters
    aggregate only the phase's own trials (symmetric with
    n_trials_evaluated)."""
    X, y = toy_data
    first = optimize(
        algo_name="nearest_neighbors_regression", X=X, y=y, request=make_hpo_request(algo_name="nearest_neighbors_regression", n_trials=3,
        random_state=42,
        fit_best_model=False,
    ))
    assert first is not None
    assert first.trial_stats.n_trials == 3
    assert first.trial_stats.n_completed == 3

    second = optimize(
        algo_name="nearest_neighbors_regression", X=X, y=y, request=make_hpo_request(algo_name="nearest_neighbors_regression", n_trials=2,
        random_state=43,
        fit_best_model=False,
        previous_trials=first.trials,
    ))
    assert second is not None
    # Only the phase's own trials: the transferred (3) are not counted.
    assert second.trial_stats.n_trials == 2
    assert second.trial_stats.n_completed == 2
    assert second.trial_stats.n_pruned == 0
    assert second.trial_stats.n_failed == 0
    assert second.n_trials_evaluated == second.trial_stats.n_completed


def test_optimize_trial_stats_nonfinite_scores_count_as_completed(
    toy_data, quality_patches
):
    """N4 (regression of test_optimize_pruning_nonfinite_score_uses_worst_score):
    a non-finite metric → COMPLETED with the sentinel → the trial is
    counted in n_completed (the result is excluded later by the
    valid_results filter)."""
    X, y = toy_data

    def fake_evaluate(
        estimator,
        X,
        y,
        *,
        split,
        scoring,
        report,
        repeats,
        oof_out=None,
    ):
        del estimator, X, y, split, scoring, report, repeats, oof_out
        return RepeatScores(aggregated=np.nan)

    with patch.object(
        hpo_evaluation, "_evaluate_with_intermediate_reports", fake_evaluate
    ):
        res = optimize(
            algo_name="ridge", X=X, y=y, request=make_hpo_request(algo_name="ridge", n_trials=2,
            validation_strategy="k_fold",
            n_folds=3,
            random_state=42,
            fit_best_model=False,
            space_overrides={"ridge": _make_quality_space()},
            pruning={
                "enable": True,
                "strategy": "median",
                "min_steps": 1,
                "n_startup_trials": 1,
            },
        ))
    assert res is not None
    assert res.score == HPO_WORST_SCORE
    # The trials completed (with the sentinel) — they are in n_completed.
    assert res.trial_stats.n_trials == 2
    assert res.trial_stats.n_completed == 2
    assert res.trial_stats.n_pruned == 0
    assert res.trial_stats.n_failed == 0


# ──────────────────────────────────────────────────────────────────────────────
#  Unit tests of _count_trial_states (RUNNING/WAITING are not in the counters)
# ──────────────────────────────────────────────────────────────────────────────


def test_count_trial_states_running_and_waiting_counted_only_in_n_trials():
    """RUNNING/WAITING trials → counted in n_trials, in no state counter.

    The documented _count_trial_states behavior: the state counters do
    not overlap; stuck trials (for example, after a worker crash) show
    up in n_trials but do not inflate completed/pruned/failed.
    """
    from optuna.trial import create_trial

    from configurable_automl_engine.hpo.runner import _count_trial_states

    trials = [
        create_trial(state=optuna.trial.TrialState.COMPLETE, value=0.9),
        create_trial(state=optuna.trial.TrialState.PRUNED),
        create_trial(state=optuna.trial.TrialState.FAIL),
        create_trial(state=optuna.trial.TrialState.RUNNING),
        create_trial(state=optuna.trial.TrialState.WAITING),
    ]
    stats = _count_trial_states(trials, duration_seconds=1.5)
    assert stats.n_trials == 5
    assert stats.n_completed == 1
    assert stats.n_pruned == 1
    assert stats.n_failed == 1
    # The counters do not overlap: the state sum < n_trials due to RUNNING/WAITING.
    assert stats.n_completed + stats.n_pruned + stats.n_failed < stats.n_trials
    assert stats.duration_seconds == 1.5


def test_count_trial_states_default_duration_is_none():
    """duration_seconds=None (not measured) → passed through unchanged."""
    from optuna.trial import create_trial

    from configurable_automl_engine.hpo.runner import _count_trial_states

    stats = _count_trial_states(
        [create_trial(state=optuna.trial.TrialState.COMPLETE, value=0.5)]
    )
    assert stats.n_trials == 1
    assert stats.n_completed == 1
    assert stats.duration_seconds is None


# ──────────────────────────────────────────────────────────────────────────────
#  The select_best_trial fallback branch: a direct call without run()
# ──────────────────────────────────────────────────────────────────────────────


def _bare_runner(
    X: pd.DataFrame, y: pd.Series, pruning: dict | None = None
) -> hpo_runner._OptimizeRunner:
    """A runner with the run() plans built, but the Optuna loop not executed.

    Emulates the state of a direct ``select_best_trial()`` caller that did
    not go through ``run()``: the plans exist, the study exists, but
    ``phase_trials`` is not yet filled (the fallback branch must handle it).

    Args:
        X: The feature matrix.
        y: The target vector.
        pruning: Optional early-stopping settings for the request (the
            runner re-plans pruning from the request inside ``run()``).
    """
    from configurable_automl_engine.hpo.request import HpoRequest
    from configurable_automl_engine.hpo.runner import (
        _build_scorer,
        _OptimizeRunner,
        plan_preprocessing,
        plan_pruning,
        plan_search_space,
        plan_validation,
    )

    runner = _OptimizeRunner(
        X, y, HpoRequest(algo_name="ridge", n_trials=2, pruning=pruning)
    )
    request = runner.request
    runner.validation = plan_validation(runner.X, runner.y, request)
    runner.X = runner.validation.X
    runner.preprocessing = plan_preprocessing(runner.X, request)
    runner.X = runner.preprocessing.X
    runner.search = plan_search_space(
        runner.algo,
        runner.y,
        space_override=None,
        limit_hyperparameters=None,
        user_hyperparameter_keys=None,
        complexity_guard=request.complexity_guard,
        n_samples_eff=runner.validation.n_samples_eff,
        preprocessing=runner.preprocessing,
    )
    runner.scorer = _build_scorer(request.metric)
    runner.pruning = plan_pruning(request.pruning, runner.validation.method)
    runner.study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=1),
        pruner=optuna.pruners.NopPruner(),
    )
    runner.phase_start_number = 0
    return runner


def test_select_best_trial_direct_call_without_run_fills_phase_trials(
    toy_data, quality_patches
):
    """Regression: a direct select_best_trial() call without run() does not
    raise ValueError on an empty self.phase_trials.

    The fallback branch recomputes own_trials from the study; the
    phase_trials field is kept in sync with own_trials, so both the
    "n_completed > 0" check and the best_trial selection work on the
    same list.
    """
    X, y = toy_data
    runner = _bare_runner(X, y)
    runner.study.add_trial(
        optuna.trial.create_trial(
            state=optuna.trial.TrialState.COMPLETE,
            value=0.9,
            params={},
            distributions={},
        )
    )

    # Fallback scenario: phase_trials is NOT populated (run() not called).
    runner.phase_trials = []
    assert runner.select_best_trial() is True
    # The field is in sync: best_trial is selected over the same list the counters use.
    assert len(runner.phase_trials) == 1
    assert runner.best.score == pytest.approx(0.9)
    assert runner.trial_stats.n_trials == 1
    assert runner.trial_stats.n_completed == 1


def test_select_best_trial_direct_call_no_completed_returns_false(
    toy_data, quality_patches
):
    """A direct select_best_trial() call without run() and without COMPLETED
    trials: False ("no valid result"), no exceptions; the counters reflect
    the failure."""
    from optuna.trial import create_trial

    X, y = toy_data
    runner = _bare_runner(X, y)
    runner.study.add_trial(create_trial(state=optuna.trial.TrialState.FAIL))

    runner.phase_trials = []
    assert runner.select_best_trial() is False
    assert runner.trial_stats.n_trials == 1
    assert runner.trial_stats.n_completed == 0
    assert runner.trial_stats.n_failed == 1


def test_optimize_trial_stats_runner_stats_available_on_none_path(
    toy_data, quality_patches
):
    """B2 addition: on the None path runner.trial_stats carries the counters
    (n_completed=0), so the "no valid result" outcome is observable
    outside the logs too."""
    X, y = toy_data
    mocker_target = hpo_runner.optuna.trial.Trial
    runner = _bare_runner(
        X,
        y,
        pruning={
            "enable": True,
            "strategy": "median",
            "min_steps": 1,
            "n_startup_trials": 1,
        },
    )
    runner.scorer = _quality_scorer_factory(runner.request.metric)
    with patch.object(mocker_target, "should_prune", return_value=True):
        result = runner.run()
    assert result is None
    stats = runner.trial_stats
    assert stats.n_trials == 2
    assert stats.n_completed == 0
    assert stats.n_pruned == 2
    assert stats.n_failed == 0
