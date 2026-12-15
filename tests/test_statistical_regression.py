"""Statistical regression tests for model quality and score distributions.

Rationale
---------
The engine is stochastic: the model quality depends on the HPO seed, the fold
order, the oversampling and the hyperparameter search. A single point threshold
(the R2 >= 0.70 / >= 0.40 checks in ``tests/test_e2e_pipeline.py``) can miss a
systematic 5-10% degradation and can also be flaky. This suite compares the
*distribution* of metric scores over a fixed seed set against a versioned
reference (the golden file ``tests/data/statistical_regression_reference.json``)
and adds three detectors:

* a significant drop of the mean (bootstrap confidence interval, not a bare
  t-test, to stay reliable on small samples);
* an inflated standard deviation (dispersion control);
* the appearance of outliers in the low/high tail.

The metric semantics are unified through ``common.metrics.to_user_value``, so
the "max better" (R2) and "min better" (RMSE/MAE) families share one detector
with the correct direction.

Documented thresholds
---------------------
Per family (see ``tests/statistical_benchmark.Family``):

* ``max_mean_drop = 0.05`` -- the lower bound of the bootstrap 95% interval of
  the degradation shift must lie at or below 0.05 (a value exactly on the
  threshold passes, and identical distributions never fire);
* ``max_std_ratio = 3.0`` plus ``std_abs_margin`` (0.02-0.05) -- the observed
  standard deviation may not exceed three times the reference standard
  deviation plus an absolute floor;
* ``tail_margin`` (0.10-0.15) -- the extreme value must stay within this band
  of the reference 5th/95th percentile.

The tolerances are intentionally generous so that the run-to-run noise and the
CI environment (core count, BLAS, library versions) do not flake the suite,
while a systematic degradation (e.g. a broken preprocessing or split step)
still fires. The reference file is regenerated with
``python -m tests.statistical_benchmark --update`` (bump the reference version
on any benchmark change).
"""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from configurable_automl_engine.common.metrics import is_greater_better, to_user_value
from configurable_automl_engine.hpo.default_spaces import DEFAULT_SPACES
from configurable_automl_engine.trainer_scoring import (
    RepeatSettings,
    ValidationScoringSettings,
    score_on_validation_splits,
)
from configurable_automl_engine.tuner import optimize
from configurable_automl_engine.validation import aggregate_split_scores, iter_splits
from tests.hpo_spec_factory import make_hpo_request
from tests.statistical_benchmark import (
    FAMILIES,
    FAMILIES_BY_NAME,
    REFERENCE_SEEDS,
    REFERENCE_VERSION,
    Family,
    bootstrap_mean_shift_ci,
    detect_regression,
    load_reference,
    run_family,
    summarize,
)

_SUMMARY_KEYS = ("mean", "std", "min", "max", "p05", "p50", "p95")


def _entry(values: list[float]) -> dict[str, object]:
    """Build a minimal golden entry around a value list."""
    return {"values": values, **summarize(values)}


# ---------------------------------------------------------------------------
# Golden-file integrity
# ---------------------------------------------------------------------------


def test_reference_file_is_versioned_and_complete() -> None:
    """The golden file carries the version, the seeds and every family."""
    reference = load_reference()
    assert reference["version"] == REFERENCE_VERSION
    assert reference["seeds"] == list(REFERENCE_SEEDS)
    for family in FAMILIES:
        entry = reference["families"][family.name]
        assert len(entry["values"]) == len(REFERENCE_SEEDS)
        for key in _SUMMARY_KEYS:
            assert isinstance(entry[key], float)
        assert entry["metric"] == family.metric
        assert entry["algo_name"] == family.algo_name


def test_reference_loader_rejects_version_mismatch(tmp_path: Path) -> None:
    """A golden file with a different version is rejected, not silently used."""
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({"version": "0", "seeds": [], "families": {}}), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        load_reference(bad)


# ---------------------------------------------------------------------------
# Reference-distribution comparison (the core statistical check)
# ---------------------------------------------------------------------------


@pytest.mark.statistical
@pytest.mark.parametrize("family", FAMILIES, ids=lambda f: f.name)
def test_reference_distribution_matches(family: Family) -> None:
    """Each family stays within the mean/dispersion/outlier tolerances.

    The same fixed seeds are re-run and compared against the golden
    distribution: a systematic degradation of the mean, an inflated standard
    deviation or a tail outlier makes the corresponding detector fire.
    """
    reference = load_reference()
    current = run_family(family, REFERENCE_SEEDS)
    report = detect_regression(family, current, reference["families"][family.name])
    assert not report.degraded, report.describe()
    assert report.mean_shift_ci[0] <= family.max_mean_drop, report.describe()


# ---------------------------------------------------------------------------
# Bootstrap procedure on small samples
# ---------------------------------------------------------------------------


def test_bootstrap_supports_minimal_three_seeds() -> None:
    """The bootstrap works on the minimal seed set (N=3) and is deterministic."""
    lower, upper = bootstrap_mean_shift_ci(
        [0.8, 0.82, 0.78],
        [0.8, 0.82, 0.78],
        greater_is_better=True,
        n_resamples=500,
    )
    assert np.isfinite(lower)
    assert np.isfinite(upper)
    assert lower <= upper
    # Identical samples -> the shift interval straddles zero.
    assert lower <= 0.0 <= upper


def test_bootstrap_is_reproducible_and_rejects_empty() -> None:
    """The resampling seed makes the interval reproducible; empty input fails."""
    first = bootstrap_mean_shift_ci([1.0, 2.0], [1.0, 2.0], greater_is_better=True)
    second = bootstrap_mean_shift_ci([1.0, 2.0], [1.0, 2.0], greater_is_better=True)
    assert first == second
    with pytest.raises(ValueError):
        bootstrap_mean_shift_ci([], [1.0], greater_is_better=True)


# ---------------------------------------------------------------------------
# Detector boundaries and directions
# ---------------------------------------------------------------------------


def test_mean_detector_passes_exactly_on_threshold() -> None:
    """A degradation of exactly ``max_mean_drop`` passes; a larger one fails."""
    family = FAMILIES_BY_NAME["linear_ridge"]
    reference = _entry([0.80] * len(REFERENCE_SEEDS))

    on_threshold = detect_regression(family, [0.75] * len(REFERENCE_SEEDS), reference)
    assert not on_threshold.mean_degraded, on_threshold.describe()

    beyond = detect_regression(family, [0.70] * len(REFERENCE_SEEDS), reference)
    assert beyond.mean_degraded, beyond.describe()


def test_dispersion_detector_flags_inflated_std() -> None:
    """A broken seed (inflated scatter) trips the dispersion detector."""
    family = FAMILIES_BY_NAME["linear_ridge"]
    reference = _entry([0.80] * len(REFERENCE_SEEDS))
    # Same mean (0.80) but a much larger spread: a nondeterministic seed.
    noisy = [0.80, 0.80, 0.80, 0.80, 0.80, 0.10]
    report = detect_regression(family, noisy, reference)
    assert report.dispersion_degraded, report.describe()
    assert report.observed["std"] > family.max_std_ratio * report.reference["std"]


def test_minimize_direction_is_respected() -> None:
    """For a "min better" metric an increase of the mean is the degradation."""
    family = FAMILIES_BY_NAME["linear_rmse"]
    assert not is_greater_better(family.metric)
    reference = _entry([0.10] * len(REFERENCE_SEEDS))

    improved = detect_regression(family, [0.05] * len(REFERENCE_SEEDS), reference)
    assert not improved.mean_degraded, improved.describe()

    worsened = detect_regression(family, [0.20] * len(REFERENCE_SEEDS), reference)
    assert worsened.mean_degraded, worsened.describe()


# ---------------------------------------------------------------------------
# Real degradation is caught (negative integration scenario)
# ---------------------------------------------------------------------------


def _run_ridge_forced_alpha(alpha: float, seeds: tuple[int, ...]) -> list[float]:
    """Run the linear ridge family with a single, deliberately bad alpha.

    The search space is narrowed to ``[alpha, alpha]`` and limited to one
    trial, so the returned R2 is the score of that exact model — a controlled
    stand-in for a preprocessing/split regression that degrades the model
    quality.
    """
    family = FAMILIES_BY_NAME["linear_ridge"]
    X, y = family.dataset()
    scores: list[float] = []
    for seed in seeds:
        request = make_hpo_request(
            algo_name="ridge",
            n_trials=1,
            random_state=seed,
            metric="r2",
            validation_strategy="train_test_split",
            train_test_split_test_size=0.2,
            space_overrides={"ridge": {"alpha": [alpha, alpha * 10.0, "float"]}},
        )
        result = optimize(algo_name="ridge", X=X, y=y, request=request)
        assert result is not None and result.score is not None
        scores.append(to_user_value("r2", result.score))
    return scores


@pytest.mark.statistical
def test_detects_real_quality_degradation() -> None:
    """A deliberately degraded ridge run is flagged as a significant drop."""
    reference = load_reference()
    family = FAMILIES_BY_NAME["linear_ridge"]
    degraded = _run_ridge_forced_alpha(1e6, REFERENCE_SEEDS)
    report = detect_regression(family, degraded, reference["families"][family.name])
    assert report.mean_degraded, report.describe()
    assert report.mean_shift_ci[1] > family.max_mean_drop


# ---------------------------------------------------------------------------
# Per-fold dispersion inside a single CV run
# ---------------------------------------------------------------------------


@pytest.mark.statistical
def test_per_fold_dispersion_within_bounds() -> None:
    """The per-fold R2 dispersion of a k-fold run stays in reasonable bounds.

    The test drives the engine's split factory (``validation.iter_splits``) and
    its aggregation (``validation.aggregate_split_scores``), then the full
    scoring path (``trainer_scoring.score_on_validation_splits``) with repeated
    splits, so the per-fold/per-repeat dispersion the trainer relies on is what
    is actually guarded.
    """
    family = FAMILIES_BY_NAME["linear_ridge"]
    X, y = family.dataset()

    def make_steps(
        feature_selection_active: bool, X_for_estimate: pd.DataFrame | None
    ) -> list[tuple[str, object]]:
        return [("scaler", StandardScaler()), ("model", Ridge(alpha=1.0))]

    fold_scores: list[float] = []
    for X_train, X_val, y_train, y_val in iter_splits(
        X, y, method="k_fold", n_folds=5, random_state=42
    ):
        pipeline = Pipeline(make_steps(False, X_train)).fit(X_train, y_train)
        fold_scores.append(float(r2_score(y_val, pipeline.predict(X_val))))
    assert len(fold_scores) == 5
    assert float(np.std(fold_scores)) <= 0.15, f"per-fold std too high: {fold_scores}"
    assert float(np.mean(fold_scores)) >= 0.9, f"per-fold mean too low: {fold_scores}"
    # The engine's aggregation (used by trainer_scoring_aggregate) must combine
    # the per-fold values into a value inside their range.
    engine_fold_estimate = aggregate_split_scores(fold_scores, "median")
    assert min(fold_scores) <= engine_fold_estimate <= max(fold_scores)

    settings = ValidationScoringSettings(
        feature_selection_active=False,
        metric="r2",
        additional_metrics=[],
        validation_strategy="k_fold",
        n_folds=5,
        test_size=0.2,
        random_state=42,
        algorithm="ridge",
    )
    scores = score_on_validation_splits(
        X,
        y,
        make_steps,
        settings=settings,
        repeats=RepeatSettings(n_repeats=3, split_aggregation="median"),
    )
    assert scores.repeat_scores is not None
    assert len(scores.repeat_scores) == 3
    assert scores.score_std is not None
    assert float(scores.score_std) <= 0.15, (
        f"engine per-repeat std too high: {scores.score_std}"
    )
    assert scores.val_score == pytest.approx(
        aggregate_split_scores(scores.repeat_scores, "median")
    )


# ---------------------------------------------------------------------------
# Validation-regime boundaries (auto strategy)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_samples", [30, 50, 200])
@pytest.mark.statistical
def test_auto_validation_regime_boundary_quality(n_samples: int) -> None:
    """Quality stays acceptable across the ``choose_validation_method`` regimes."""
    X, y = make_regression(
        n_samples=n_samples, n_features=6, noise=0.05, random_state=42
    )
    request = make_hpo_request(
        algo_name="ridge",
        n_trials=5,
        random_state=42,
        metric="r2",
        validation_strategy="auto",
        space_overrides={"ridge": deepcopy(DEFAULT_SPACES["ridge"])},
    )
    result = optimize(
        algo_name="ridge",
        X=pd.DataFrame(X),
        y=pd.Series(y, name="target"),
        request=request,
    )
    assert result is not None and result.score is not None
    score = to_user_value("r2", result.score)
    assert score >= 0.5, f"N={n_samples}: R2={score:.4f} below the tolerance"
