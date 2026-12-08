import numpy as np
import pytest
import logging
from unittest.mock import MagicMock
from configurable_automl_engine.common.scorer_primitives import nrmse, rmse
from configurable_automl_engine.common.errors import InvalidPredictionError
from configurable_automl_engine.common.metrics import (
    direction_label,
    get_metric,
    is_error_metric,
    is_greater_better,
    is_non_additive_metric,
    get_scorer_object,
    pooled_scorer_value,
    register_custom_metrics,
    reserved_metric_names,
    to_sklearn_name,
    to_user_value,
    user_direction,
    validate_custom_metrics,
    warn_pooled_fallback_once,
    _global_nrmse,
    get_global_nrmse_scorer,
)

# The whole module is a behaviour kill set for the mutation suite: it drives
# ``common.metrics`` and ``common.scorer_primitives``.
pytestmark = pytest.mark.mutation


def test_nrmse():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.1, 1.9, 3.2])

    nrmse = get_metric("nrmse")
    val = nrmse(y_true, y_pred)

    # manual check
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean())
    expected = rmse / (y_true.max() - y_true.min())

    assert np.isclose(val, expected, atol=1e-8)
    assert not is_greater_better("nrmse")


# Test RMSE
def test_rmse_calculation():
    y_true = np.array([3, -0.5, 2, 7])
    y_pred = np.array([2.5, 0.0, 2, 8])
    # MSE = (0.5^2 + 0.5^2 + 0 + 1^2) / 4 = 1.5 / 4 = 0.375
    # RMSE = sqrt(0.375) approx 0.61237
    result = rmse(y_true, y_pred)
    assert isinstance(result, float)
    assert result == pytest.approx(np.sqrt(0.375))


def test_nrmse_normal_case():
    y_true = np.array([0, 10])
    y_pred = np.array([0, 5])
    # RMSE = sqrt((0^2 + 5^2)/2) = sqrt(12.5) approx 3.535
    # Denom = 10 - 0 = 10
    # Result = 3.535 / 10 = 0.3535
    assert nrmse(y_true, y_pred) == pytest.approx(np.sqrt(12.5) / 10)


def test_nrmse_zero_range_coverage(caplog):
    """Covers the zero-range branch."""
    y_true = np.array([1, 1, 1])  # Constant target, range = 0
    y_pred = np.array([1, 2, 3])

    # A non-exact prediction returns float('inf') instead of raising.
    with caplog.at_level(logging.WARNING):
        result = nrmse(y_true, y_pred)
    assert result == float("inf")
    # The warning names the constant-target cause and the split size.
    assert "target is constant (range < 1e-6)" in caplog.text
    assert "split of size 3" in caplog.text

    # An exact prediction on a constant target is perfect: NRMSE = 0.0,
    # the error-metric counterpart of R² = 1.0 (sklearn force_finite).
    assert nrmse(y_true, np.array([1, 1, 1])) == 0.0


def test_nrmse_tiny_but_nonzero_range_is_normalized():
    """A range just above the constant-target epsilon is still normalized."""
    y_true = np.array([0.0, 1e-6])  # range == 1e-6, exactly the epsilon
    y_pred = np.array([0.0, 0.0])
    # The zero-range guard is strict (``< 1e-6``), so this is NOT treated as
    # constant: the finite RMSE is divided by the tiny range.
    result = nrmse(y_true, y_pred)
    assert np.isfinite(result)
    assert result == pytest.approx(np.sqrt(0.5))


# Test registries and helpers


def test_get_metric():
    # Check correct retrieval
    assert get_metric("rmse") == rmse
    assert get_metric("NRMSE") == nrmse

    # Check the KeyError exception
    with pytest.raises(KeyError, match="Metric 'unknown' not implemented"):
        get_metric("unknown")


@pytest.mark.parametrize(
    "metric_name, expected",
    [
        # 1. Custom registry: the direction is stored explicitly next to the scorer
        ("r2", True),
        ("R2", True),
        ("rmse", False),
        ("mae", False),
        ("mse", False),
        ("nrmse", False),
        # neg_ registry metric: inverted error -> maximization
        ("neg_root_mean_squared_error", True),
        # 2. sklearn scorers: a larger value is always better — error metrics
        # are already inverted into neg_ scorers, score metrics are returned as is
        ("accuracy", True),
        ("explained_variance", True),
        ("neg_log_loss", True),
        ("neg_mean_absolute_percentage_error", True),
        ("neg_mean_squared_error", True),
        ("neg_mean_absolute_error", True),
    ],
)
def test_is_greater_better(metric_name, expected):
    assert is_greater_better(metric_name) == expected


def test_is_greater_better_contract():
    """Contract: the direction is determined by the scorer object."""
    assert is_greater_better("neg_root_mean_squared_error") is True
    assert is_greater_better("r2") is True
    assert is_greater_better("mae") is False


def test_is_greater_better_unknown_metric_raises():
    """An unknown metric has no direction — a clear ValueError.

    The error message explains how to fix it (registry or sklearn),
    similarly to get_metric.
    """
    with pytest.raises(ValueError) as exc_info:
        is_greater_better("unknown_custom_metric")
    assert str(exc_info.value) == (
        "Metric 'unknown_custom_metric' not implemented. Use one of the "
        "registered metrics or a valid sklearn scorer name "
        "(see sklearn.metrics.get_scorer_names())."
    )


def test_is_greater_better_global_nrmse():
    """global_nrmse is a dynamic error: "lower is better".

    Regression: before the fix,
    is_greater_better('global_nrmse') raised ValueError (sklearn does not
    know such a scorer), which crashed ModelTrainer.fit() with
    metric='global_nrmse' (called from the debug log).
    """
    assert is_greater_better("global_nrmse") is False


def test_is_error_metric_user_presentation():
    """is_error_metric reflects the user-facing representation of a metric.

    Inverted error scorers (incl. neg_ metrics) are marked as errors,
    score metrics are not (the label in the train_model log).
    """
    assert is_error_metric("global_nrmse") is True
    assert is_error_metric("rmse") is True
    assert is_error_metric("mae") is True
    assert is_error_metric("mse") is True
    assert is_error_metric("nrmse") is True
    assert is_error_metric("neg_root_mean_squared_error") is True
    assert is_error_metric("neg_log_loss") is True
    assert is_error_metric("r2") is False
    assert is_error_metric("accuracy") is False
    with pytest.raises(ValueError, match="not implemented"):
        is_error_metric("unknown_custom_metric")


def test_to_user_value_natural_semantics():
    """"Raw" scorer values are converted to user-facing semantics.

    RMSE/MAE/MSE/NRMSE and all neg_ metrics are returned positive,
    score metrics (R², accuracy) — as is.
    """
    assert to_user_value("rmse", -0.123) == pytest.approx(0.123)
    assert to_user_value("neg_root_mean_squared_error", -0.123) == pytest.approx(0.123)
    assert to_user_value("mae", -0.05) == pytest.approx(0.05)
    assert to_user_value("mse", -1.5) == pytest.approx(1.5)
    assert to_user_value("nrmse", -0.3) == pytest.approx(0.3)
    assert to_user_value("neg_log_loss", -0.6) == pytest.approx(0.6)
    assert to_user_value("neg_mean_squared_error", -2.0) == pytest.approx(2.0)
    assert to_user_value("r2", 0.85) == pytest.approx(0.85)
    assert to_user_value("accuracy", 0.9) == pytest.approx(0.9)


def test_to_user_value_global_nrmse():
    """global_nrmse is a dynamic error: the value is inverted."""
    assert to_user_value("global_nrmse", -0.25) == pytest.approx(0.25)


# ──────────────────────────────────────────────────────────────────────────────
# user_direction: metric direction in the user-facing semantics
# ──────────────────────────────────────────────────────────────────────────────
def test_user_direction_minimize_for_errors():
    """Error metrics in user-facing semantics — "lower is better"."""
    assert user_direction("rmse") == "minimize"
    assert user_direction("mae") == "minimize"
    assert user_direction("mse") == "minimize"
    assert user_direction("nrmse") == "minimize"
    assert user_direction("global_nrmse") == "minimize"
    assert user_direction("neg_root_mean_squared_error") == "minimize"
    assert user_direction("neg_log_loss") == "minimize"
    assert user_direction("neg_mean_squared_error") == "minimize"
    assert user_direction("neg_mean_absolute_error") == "minimize"


def test_user_direction_maximize_for_score_metrics():
    """Score metrics (R², accuracy, etc.) — "higher is better"."""
    assert user_direction("r2") == "maximize"
    assert user_direction("R2") == "maximize"
    assert user_direction("accuracy") == "maximize"
    assert user_direction("explained_variance") == "maximize"


def test_user_direction_contrast_with_greater_is_better():
    """Contrast with the optimizer semantics.

    The optimizer maximizes neg_ metrics (is_greater_better=True), but in
    user-facing semantics these are errors — "lower is better". The finalist
    pool corridor formula must use user_direction, not greater_is_better.
    """
    assert is_greater_better("neg_root_mean_squared_error") is True
    assert user_direction("neg_root_mean_squared_error") == "minimize"


def test_direction_label_for_logs():
    """Metric direction for logs: "min/max better".

    User-facing values in logs are accompanied by the direction from
    user_direction; for neg_ metrics this is "min better", although the
    optimizer maximizes them (greater_is_better is not used).
    """
    assert direction_label("rmse") == "min better"
    assert direction_label("mae") == "min better"
    assert direction_label("neg_root_mean_squared_error") == "min better"
    assert direction_label("nrmse") == "min better"
    assert direction_label("r2") == "max better"
    assert direction_label("R2") == "max better"
    assert direction_label("accuracy") == "max better"


def test_user_direction_unknown_metric_raises():
    """An unknown metric has no direction — a clear ValueError."""
    with pytest.raises(ValueError, match="not implemented"):
        user_direction("unknown_custom_metric")


def test_is_greater_better_scorer_without_sign_fallback(monkeypatch):
    """A scorer without a _sign attribute: conservative fallback True.

    Covers the defensive branch for hypothetical custom scorers whose
    direction is not exposed.
    """
    import configurable_automl_engine.common.metrics as metrics_mod

    class NoSignScorer:
        pass

    monkeypatch.setattr(
        metrics_mod, "sklearn_get_scorer", lambda name: NoSignScorer()
    )
    assert is_greater_better("some_custom_metric") is True


def test_is_greater_better_reflects_registry_mutation():
    """Mutation of the _SCORER_OBJECTS registry is visible immediately, no stale cache.

    Regression: the direction from the custom registry is
    read without caching, so runtime registry changes (registering a custom
    metric, changing its direction) are picked up immediately.
    """
    from sklearn.metrics import make_scorer, mean_squared_error

    import configurable_automl_engine.common.scorer_primitives as primitives_mod

    custom_name = "dyn_registry_metric"
    assert custom_name not in primitives_mod.SCORER_OBJECTS

    # Before registration the metric is unknown -> ValueError.
    with pytest.raises(ValueError):
        is_greater_better(custom_name)

    # Register an "error" (lower is better) and check the direction.
    primitives_mod.SCORER_OBJECTS[custom_name] = (
        make_scorer(mean_squared_error, greater_is_better=False),
        False,
    )
    try:
        assert is_greater_better(custom_name) is False
        # Change the direction in the registry — the result must update,
        # despite preceding calls (there is no registry cache).
        scorer, _ = primitives_mod.SCORER_OBJECTS[custom_name]
        primitives_mod.SCORER_OBJECTS[custom_name] = (scorer, True)
        assert is_greater_better(custom_name) is True
    finally:
        del primitives_mod.SCORER_OBJECTS[custom_name]


def test_get_scorer_object():
    # Check custom objects (including lambdas in _SCORER_OBJECTS)
    scorer = get_scorer_object("rmse")
    assert callable(scorer)

    # Check nrmse
    nrmse_scorer = get_scorer_object("nrmse")
    assert callable(nrmse_scorer)
    # Check standard sklearn metrics (sklearn_get_scorer call)
    std_scorer = get_scorer_object("explained_variance")
    assert hasattr(std_scorer, "_score_func")


# Cover line 107 (to_sklearn_name)
def test_to_sklearn_name():
    # Dictionary case
    assert to_sklearn_name("rmse") == "neg_root_mean_squared_error"
    # Default case (line 107: returned as is in lower case)
    assert to_sklearn_name("R2") == "r2"
    assert to_sklearn_name("Unknown_Metric") == "unknown_metric"


# Test the lambda functions in the registries (additional coverage)
def test_neg_rmse_lambda():
    # Cover the lambda in _METRICS["neg_root_mean_squared_error"]
    neg_rmse_func = get_metric("neg_root_mean_squared_error")
    y_true = np.array([0, 2])
    y_pred = np.array([0, 0])
    # Expected value: -sqrt((0^2 + 2^2)/2) = -sqrt(2) ≈ -1.414
    assert neg_rmse_func(y_true, y_pred) == pytest.approx(-np.sqrt(2.0))


def test_global_nrmse_coverage(caplog):
    """
    The test covers:
    1. ValueError raised in get_scorer_object when global_y is not passed.
    2. Successful scorer creation via get_global_nrmse_scorer.
    3. The target_range < 1e-6 branch in _global_nrmse (protection against division by zero).
    4. The standard _global_nrmse computation.
    """

    # 1. Check the exception: global_nrmse called without global_y
    with pytest.raises(ValueError) as exc_info:
        get_scorer_object("global_nrmse", global_y=None)
    assert str(exc_info.value) == (
        "For 'global_nrmse', 'global_y' must be passed to get_scorer_object"
    )
    # 2. Check successful scorer creation
    y_full = np.array([10.0, 20.0, 30.0])  # range = 20.0
    scorer = get_scorer_object("global_nrmse", global_y=y_full)

    # Verify it is a scorer object (Callable)
    assert callable(scorer)
    # 3. Check the target_range < 1e-6 branch in _global_nrmse
    # Call the function directly with a critically small range
    y_true = np.array([1.0, 2.0])
    y_pred = np.array([1.1, 1.9])

    with caplog.at_level(logging.WARNING):
        res_inf = _global_nrmse(y_true, y_pred, target_range=1e-7)
        assert res_inf == float("inf")
        assert "Global target_range is too small. Returning +inf." in caplog.text
    # An exact prediction on a degenerate global range is perfect: 0.0.
    assert _global_nrmse(y_true, y_true, target_range=1e-7) == 0.0
    # The guard is strict (``< 1e-6``): a range of exactly 1e-6 is normalized.
    tiny = _global_nrmse(y_true, y_pred, target_range=1e-6)
    assert np.isfinite(tiny)
    assert tiny == pytest.approx(np.sqrt(np.mean((y_true - y_pred) ** 2)) / 1e-6)
    # 4. Check the standard computation (main return branch)
    # RMSE for (1,2) and (1,2) = 0. Range = 10. Result = 0/10 = 0.0
    res_zero = _global_nrmse(
        np.array([1.0, 2.0]), np.array([1.0, 2.0]), target_range=10.0
    )
    assert res_zero == 0.0
    # Computation with concrete values:
    # y_true=[0, 2], y_pred=[0, 0] -> MSE = (0^2 + 2^2)/2 = 2 -> RMSE = sqrt(2) ≈ 1.4142
    # target_range = 2
    # Result = 1.4142 / 2 = 0.7071...
    y_t = np.array([0.0, 2.0])
    y_p = np.array([0.0, 0.0])
    expected_rmse = np.sqrt(2.0)
    expected_nrmse = expected_rmse / 2.0

    assert np.isclose(_global_nrmse(y_t, y_p, target_range=2.0), expected_nrmse)


# ══════════════════════════════════════════════════════════════════════════════
#  Pooled (non-additive) metric evaluation
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "name",
    [
        "rmse",
        "mse",
        "r2",
        "nrmse",
        "neg_root_mean_squared_error",
        "neg_mean_squared_error",
        "RMSE",
        "R2",
        # sklearn-fallback non-additive metrics (RMSLE, D², max error).
        "neg_root_mean_squared_log_error",
        "d2_absolute_error_score",
        "neg_max_error",
        # Fraction-of-variance score (like R²): under LOO every fold value is
        # identically 1.0, so the fold mean would not depend on the model.
        "explained_variance",
        # Sample median, not a per-sample mean: under LOO the fold mean of
        # single-row medians degenerates into MAE.
        "neg_median_absolute_error",
    ],
)
def test_non_additive_metric_detection(name):
    """RMSE/MSE/R²/nRMSE (and their sklearn aliases) are non-additive."""
    assert is_non_additive_metric(name) is True


@pytest.mark.parametrize(
    "name",
    [
        "mae",
        "mean_absolute_error",
        "max_error",
        "neg_mean_absolute_error",
        "neg_mean_absolute_percentage_error",
        "neg_log_loss",
        "accuracy",
        "unknown_metric",
        "",
    ],
)
def test_additive_metric_detection(name):
    """MAE and similar per-sample means are additive (not pooled).

    ``max_error`` (without the neg_ prefix) is not a valid sklearn scorer
    name and never reaches the pooled path; the sklearn alias
    ``neg_max_error`` IS non-additive (max over the sample) and is covered in
    ``test_non_additive_metric_detection``.
    """
    assert is_non_additive_metric(name) is False


def test_pooled_scorer_value_matches_raw_metric():
    """pooled_scorer_value applies the raw metric with the scorer's sign."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 4.0])
    scorer = get_scorer_object("rmse")  # sign = -1 (neg_rmse)
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool))
    expected_rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    # The raw scorer value is -RMSE (sign applied), like the per-fold scorer.
    assert pooled == pytest.approx(-expected_rmse)


def test_pooled_scorer_value_expected_non_finite_prediction_raises():
    """A non-finite prediction on an expected row raises, as in oof_rmse."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = np.array([1.0, np.nan, 3.0, np.inf, 5.0])
    scorer = get_scorer_object("rmse")
    with pytest.raises(
        InvalidPredictionError,
        match=(
            r"^Model returned non-finite predictions for validation samples "
            r"\(2 of 5 expected rows\)$"
        ),
    ):
        pooled_scorer_value(
            scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool)
        )


def test_pooled_scorer_value_expected_mask_excludes_not_expected_rows():
    """Rows outside ``expected`` stay masked even with non-finite values."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.5, np.nan, 3.5, np.nan])
    scorer = get_scorer_object("r2")  # sign = +1
    expected = np.array([True, False, True, False])
    # Only rows 0 and 2 enter the calculation: r2 = 1 - SSE/SST over
    # y=[1,3], pred=[1.5,3.5]: SSE=0.25+0.25=0.5, SST=(1-2)^2+(3-2)^2=2 → 0.75.
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=expected)
    assert np.isfinite(pooled)
    assert pooled == pytest.approx(0.75)


def test_pooled_scorer_value_no_valid_pairs_raises():
    """No valid pair → ValueError (the pooled estimate is impossible)."""
    scorer = get_scorer_object("rmse")
    with pytest.raises(
        ValueError,
        match=r"^No valid \(y_true, y_pred\) pairs for the pooled metric\.$",
    ):
        pooled_scorer_value(
            scorer,
            np.array([np.nan, np.nan]),
            np.array([1.0, 2.0]),
            expected=np.ones(2, dtype=bool),
        )


def test_pooled_scorer_value_requires_raw_func():
    """A scorer without a raw metric function cannot be pooled.

    MagicMock exposes a truthy ``_score_func`` attribute, so it is treated as
    a raw metric function and the pooling proceeds (the same contract as for a
    real scorer). The failure path is covered by a scorer whose ``_score_func``
    is explicitly None.
    """
    scorer = MagicMock()
    scorer._score_func = None
    with pytest.raises(
        ValueError,
        match=(
            r"^The scorer cannot be pooled: no raw metric function is exposed\.$"
        ),
    ):
        pooled_scorer_value(scorer, np.array([1.0]), np.array([1.0]), expected=np.ones(1, dtype=bool))


def test_pooled_scorer_value_passes_kwargs():
    """Scorer kwargs (e.g. target_range for global_nrmse) are forwarded."""
    y_full = np.array([10.0, 20.0, 30.0])  # range = 20.0
    scorer = get_scorer_object("global_nrmse", global_y=y_full)
    y_true = np.array([0.0, 2.0])
    y_pred = np.array([0.0, 0.0])
    # RMSE = sqrt(2), divided by the global range 20.0, sign = -1 (raw -NRMSE).
    expected = -np.sqrt(2.0) / 20.0
    assert pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool)) == pytest.approx(expected)


def test_pooled_scorer_value_rmsle():
    """RMSLE (sklearn-fallback) is pooled via its raw metric function."""
    from sklearn.metrics import root_mean_squared_log_error

    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.8, 3.5, 4.4])
    scorer = get_scorer_object("neg_root_mean_squared_log_error")
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool))
    expected = -float(root_mean_squared_log_error(y_true, y_pred))
    assert pooled == pytest.approx(expected, rel=1e-12)


def test_pooled_scorer_value_d2():
    """D² (sklearn-fallback) is pooled via its raw metric function."""
    from sklearn.metrics import d2_absolute_error_score

    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.2, 1.9, 3.4, 4.1])
    scorer = get_scorer_object("d2_absolute_error_score")
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool))
    assert pooled == pytest.approx(
        float(d2_absolute_error_score(y_true, y_pred)), rel=1e-12
    )


def test_pooled_scorer_value_max_error():
    """Max error (sklearn-fallback) is pooled — the max over the sample, not
    the mean, so the pooled value differs from the fold-mean."""
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.05, 1.95, 3.02, 4.4])  # worst error 0.4 on the last row
    scorer = get_scorer_object("neg_max_error")
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool))
    # sign = -1: the raw pooled value is -max_abs_error.
    assert pooled == pytest.approx(-0.4)
    # The fold-average path would NOT produce -0.4 (mean of per-fold maxes
    # over single-row folds = mean of per-fold errors, not the global max).
    assert abs(pooled) != pytest.approx(float(np.mean(np.abs(y_true - y_pred))))


def test_pooled_scorer_value_explained_variance():
    """explained_variance (sklearn-fallback) is pooled via its raw metric
    function, so under LOO the estimate is not silently stuck at 1.0."""
    from sklearn.metrics import explained_variance_score

    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.2, 1.9, 3.4, 4.1])
    scorer = get_scorer_object("explained_variance")
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool))
    assert pooled == pytest.approx(
        float(explained_variance_score(y_true, y_pred)), rel=1e-12
    )
    # Under LOO every single-pair fold EV is identically 1.0 — the pooled
    # value differs from that constant for any imperfect model.
    assert pooled < 1.0


def test_pooled_scorer_value_median_absolute_error():
    """neg_median_absolute_error (sklearn-fallback) is pooled via its raw
    metric function, so under LOO it does not degenerate into MAE."""
    from sklearn.metrics import median_absolute_error

    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.05, 1.95, 3.02, 4.4])
    scorer = get_scorer_object("neg_median_absolute_error")
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool))
    # sign = -1: the raw pooled value is -median_absolute_error.
    assert pooled == pytest.approx(
        -float(median_absolute_error(y_true, y_pred)), rel=1e-12
    )
    # Under LOO the fold mean of single-row medians equals MAE, not the
    # pooled median — the pooled value differs from the per-sample mean.
    assert abs(pooled) != pytest.approx(
        float(np.mean(np.abs(y_true - y_pred))), rel=1e-6
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Pooled path availability for every supported comparison_metric
# ══════════════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize(
    "name",
    [
        # The full allowed comparison_metric set (API_REFERENCE.md):
        "nrmse",
        "rmse",
        "neg_root_mean_squared_error",
        "mae",
        "mse",
        "r2",
    ],
)
def test_pooled_path_works_for_supported_comparison_metric(name):
    """Every supported comparison_metric can be pooled on the current sklearn.

    The pooled path reads the private sklearn scorer attributes
    (``_score_func``, ``_sign``, ``_kwargs``): on the current sklearn version
    every supported metric produces a ``make_scorer``-compatible object with
    these attributes, so ``pooled_scorer_value`` never falls back to the
    per-fold mean for the supported set. Regression guard —
    a silent metric switch would change the reported value without a trace
    in the log.
    """
    scorer = get_scorer_object(name)
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.2, 1.9, 3.4, 4.1])
    # The scorer must expose the raw metric function so that the pooled
    # estimate is possible (otherwise the engine silently falls back).
    assert getattr(scorer, "_score_func", None) is not None
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool))
    assert np.isfinite(pooled)
    # The pooled value equals the sign-applied raw metric over the vector.
    sign = getattr(scorer, "_sign", 1)
    kwargs = getattr(scorer, "_kwargs", None) or {}
    raw = scorer._score_func(y_true, y_pred, **kwargs)
    assert pooled == pytest.approx(float(sign * raw), rel=1e-12)


@pytest.mark.parametrize(
    "name",
    [
        # sklearn-fallback non-additive metrics supported as comparison
        # metrics through the shared registry (documented in the config).
        "neg_root_mean_squared_log_error",
        "d2_absolute_error_score",
        "neg_max_error",
        "explained_variance",
        "neg_median_absolute_error",
    ],
)
def test_pooled_path_works_for_sklearn_non_additive_metrics(name):
    """Sklearn-fallback non-additive metrics are poolable on the current sklearn.

    Same regression guard as for the explicit registry: the pooled path must
    not silently degrade to the per-fold mean for any metric that the engine
    treats as non-additive.
    """
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.2, 1.9, 3.4, 4.1])
    scorer = get_scorer_object(name)
    assert getattr(scorer, "_score_func", None) is not None
    pooled = pooled_scorer_value(scorer, y_true, y_pred, expected=np.ones(len(y_true), dtype=bool))
    assert np.isfinite(pooled)


# ══════════════════════════════════════════════════════════════════════════════
#  Pooled-fallback WARNING de-duplication
# ══════════════════════════════════════════════════════════════════════════════


def test_warn_pooled_fallback_once_warns_first_time(caplog):
    """The first fallback for an (algorithm, phase) pair emits a WARNING."""
    from configurable_automl_engine.common import metrics as metrics_mod

    metrics_mod.reset_pooled_fallback_warnings()
    with caplog.at_level(logging.WARNING):
        metrics_mod.warn_pooled_fallback_once(
            algo_name="ridge",
            phase_name="coarse",
            reason="no raw scorer metric function",
        )
    assert (
        "Pooled evaluation of the metric is not available for algorithm "
        "'ridge' in phase 'coarse': no raw scorer metric function. Falling "
        "back to the per-fold mean — the reported value may differ from the "
        "pooled estimate."
    ) in caplog.text


def test_warn_pooled_fallback_once_silent_after_first(caplog):
    """Subsequent fallbacks for the same (algorithm, phase) pair stay silent."""
    from configurable_automl_engine.common import metrics as metrics_mod

    metrics_mod.reset_pooled_fallback_warnings()
    with caplog.at_level(logging.WARNING):
        metrics_mod.warn_pooled_fallback_once(
            algo_name="ridge",
            phase_name="coarse",
            reason="no raw scorer metric function",
        )
        metrics_mod.warn_pooled_fallback_once(
            algo_name="ridge",
            phase_name="coarse",
            reason="no raw scorer metric function",
        )
    assert caplog.text.count("Pooled evaluation of the metric is not available") == 1


def test_warn_pooled_fallback_once_again_for_other_phase(caplog):
    """A different phase (or algorithm) triggers the WARNING again."""
    from configurable_automl_engine.common import metrics as metrics_mod

    metrics_mod.reset_pooled_fallback_warnings()
    with caplog.at_level(logging.WARNING):
        metrics_mod.warn_pooled_fallback_once(
            algo_name="ridge",
            phase_name="coarse",
            reason="r1",
        )
        metrics_mod.warn_pooled_fallback_once(
            algo_name="ridge",
            phase_name="coarse",
            reason="r2",
        )
        metrics_mod.warn_pooled_fallback_once(
            algo_name="ridge",
            phase_name="refine",
            reason="r3",
        )
        metrics_mod.warn_pooled_fallback_once(
            algo_name="svr",
            phase_name="coarse",
            reason="r4",
        )
    assert caplog.text.count("Pooled evaluation of the metric is not available") == 3


def test_registered_custom_metric_is_resolved_by_every_helper():
    """Every metric helper resolves a registered custom name before built-ins.

    Covers the custom-metric lookup branches of ``is_non_additive_metric``,
    ``get_metric``, ``_resolve_scorer`` (through ``is_error_metric``),
    ``is_greater_better`` and ``get_scorer_object``.
    """
    name = "cm_metrics_mutation_probe"
    validated = validate_custom_metrics(
        {
            name: {
                "path": (
                    "configurable_automl_engine.common.scorer_primitives:rmse"
                ),
                "greater_is_better": False,
            }
        }
    )
    register_custom_metrics(validated)

    assert is_non_additive_metric(name) is True
    assert callable(get_metric(name))
    assert is_error_metric(name) is True
    assert is_greater_better(name) is False
    assert callable(get_scorer_object(name))


def test_validate_custom_metrics_rejects_invalid_name():
    """A name that does not match the custom-metric grammar is rejected."""
    from pydantic_core import PydanticCustomError

    with pytest.raises(PydanticCustomError) as exc_info:
        validate_custom_metrics(
            {"Not-A-Name": {"path": "some.module:fn", "greater_is_better": False}}
        )
    assert exc_info.value.type == "custom_metric_invalid_name"
    assert str(exc_info.value) == (
        "custom metric name 'Not-A-Name' must match ^[a-z][a-z0-9_]*$"
    )


def test_validate_custom_metrics_rejects_reserved_name():
    """A custom name colliding with a built-in metric name is rejected."""
    from pydantic_core import PydanticCustomError

    assert "rmse" in reserved_metric_names()
    assert "global_nrmse" in reserved_metric_names()
    with pytest.raises(PydanticCustomError) as exc_info:
        validate_custom_metrics(
            {"rmse": {"path": "some.module:fn", "greater_is_better": False}}
        )
    assert exc_info.value.type == "custom_metric_name_collision"
    assert str(exc_info.value) == (
        "custom metric name 'rmse' is already a built-in or sklearn metric "
        "name; choose another name"
    )


def test_validate_custom_metrics_prefixes_spec_errors_with_entry_name():
    """A spec-level validation error is re-raised with the entry name."""
    from pydantic_core import PydanticCustomError

    with pytest.raises(PydanticCustomError) as exc_info:
        validate_custom_metrics(
            {
                "cm_bad_sig": {
                    "path": (
                        "configurable_automl_engine.common.scorer_primitives:rmse"
                    )
                }
            }
        )
    assert exc_info.value.type == "custom_metric_direction_required"
    assert "general.custom_metrics.cm_bad_sig" in str(exc_info.value)


def test_validate_custom_metrics_accepts_a_spec_instance():
    """A ``CustomMetricSpec`` instance is validated and returned unchanged."""
    from configurable_automl_engine.common.custom_metrics import CustomMetricSpec

    spec = CustomMetricSpec(
        path="configurable_automl_engine.common.scorer_primitives:rmse",
        greater_is_better=False,
    )
    out = validate_custom_metrics({"cm_spec_instance": spec})
    assert out["cm_spec_instance"] is spec
