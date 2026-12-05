"""
Regression Metric Ecosystem: a professional metric registry and adapter.
The module extends the standard `scikit-learn` set with custom
RMSE and NRMSE implementations, providing their seamless integration
into automatic hyperparameter tuning processes (GridSearchCV, Optuna)
and cross-validation.

Key features:
    1. Dual-Normalization NRMSE:
        Support for two normalization strategies — local
        (dynamic range within a fold)
        and global (fixed range of the whole dataset).
    2. Scorer API Compatibility: Automatic sign inversion of error metrics
       (lower -> better) into the scorer format (higher -> better)
        for correct optimization.
    3. Numeric Stability: Built-in division-by-zero protection
       when a constant target is encountered — a perfect prediction scores
       0.0, otherwise `inf` is returned instead of an error to keep the
       pipeline stable (mirroring scikit-learn's R² force_finite rule).
    4. Non-finite prediction policy: rows a model was REQUIRED to predict
       (the validation rows of the split strategy) but returned NaN/Inf for
       raise ``InvalidPredictionError`` — the trial/fold/candidate is then
       invalidated by the caller's existing penalty policy, instead of being
       silently masked out of the estimate. Rows that did not participate in
       the validation by the split design (e.g. the train part of
       ``train_test_split``) stay masked out (the ``expected`` mask of
       ``oof_rmse``/``pooled_scorer_value``).
    5. Smart Discovery: A single entry point `get_scorer_object`
       with an alias mechanism simplifying the invocation of custom metrics
       by short names (e.g. "rmse").
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Mapping
from functools import lru_cache
from typing import Literal, cast

import numpy as np
from automl_contracts.custom_metrics import ERR_CUSTOM_NAME_INVALID
from automl_contracts.metrics import (
    ALIAS_TO_SKLEARN,
    AVAILABLE_METRICS,
    BUILTIN_METRIC_DIRECTIONS,
    to_sklearn_name,
)
from automl_contracts.protocols import ScorerCallable
from pydantic_core import PydanticCustomError
from sklearn.metrics import (
    get_scorer as sklearn_get_scorer,
    get_scorer_names,
    make_scorer,
    mean_squared_error,
    r2_score,
)

from configurable_automl_engine.common.casts import as_scorer
from configurable_automl_engine.common.custom_metrics import (
    CustomMetricSpec,
    build_custom_scorer,
    custom_metric_function,
    lookup_custom_metric,
    natural_greater_is_better,
    register_custom_metric,
    validate_custom_metric_spec,
)
from configurable_automl_engine.common.scorer_primitives import (
    SCORER_OBJECTS,
    nrmse,
    pooled_scorer_value,
    resolve_expected_valid_mask,
    rmse,
)
from configurable_automl_engine.common.sklearn_compat import scorer_sign
from configurable_automl_engine.common.types import (
    Array,
    BoolArray,
    MetricFn,
    Scorer,
    Target,
)

logger = logging.getLogger(__name__)


def oof_rmse(y_true: Target, y_pred: Target, *, expected: BoolArray) -> float:
    """Compute RMSE over the whole aligned OOF vector.

    Unlike averaging by folds, the metric is computed over the entire
    out-of-fold prediction vector at once: each row enters the calculation
    exactly once. Rows with a non-finite ``y_true`` (NaN/None/inf) and rows
    the split strategy did not require to predict (e.g. the train part of
    ``train_test_split``) are excluded from the estimate — a normal
    coverage gap by design, provided via ``expected``.

    A model-returned non-finite prediction on a row the model WAS required
    to predict is a quality defect, not a coverage gap: such a row raises
    ``InvalidPredictionError`` instead of being silently masked (a model
    that fails on most validation rows must not get a good estimate from the
    few rows it predicted). The mask is mandatory and is always supplied by
    the caller from the split design, never derived from the prediction
    values — the former no-mask mode (drop every non-finite pair) is removed
    so that a partially-predicting model cannot be scored on a private
    subset.

    Args:
        y_true: True values aligned with ``y_pred`` by position.
        y_pred: OOF predictions aligned with ``y_true`` by position.
        expected: A boolean mask aligned with ``y_pred``: True where the
            model was required to produce a finite prediction (validation
            rows).

    Returns:
        float: RMSE over all valid pairs (lower is better).

    Raises:
        InvalidPredictionError: If any expected row has a non-finite
            prediction.
        ValueError: If no valid pair remains after dropping non-expected
            non-finite pairs (an OOF estimate is impossible).
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    valid = resolve_expected_valid_mask(yt, yp, expected)
    if not np.any(valid):
        raise ValueError("No valid (y_true, y_pred) pairs for OOF RMSE.")
    return rmse(yt[valid], yp[valid])


# Metrics whose estimate cannot be obtained by averaging per-fold values:
# the pooled value over the concatenated OOF vector is required. RMSE, MSE,
# R² and nRMSE (including their sklearn aliases), RMSLE (sqrt of a mean —
# non-additive like RMSE), D² and explained_variance (fraction-of-variance
# scores, like R²), max error (max over the sample) and median absolute
# error (a sample median, not a per-sample mean) are non-additive; MAE (and
# similar per-sample means) remain additive — the fold mean equals the
# pooled value, so they are intentionally excluded.
_NON_ADDITIVE_METRICS = frozenset(
    {
        "rmse",
        "neg_root_mean_squared_error",
        "mse",
        "neg_mean_squared_error",
        "r2",
        "nrmse",
        "global_nrmse",
        # RMSLE — the square root of the mean squared LOG error:
        # non-additive in the same way as RMSE.
        "neg_root_mean_squared_log_error",
        # D² — a fraction-of-variance-explained score, like R².
        "d2_absolute_error_score",
        # explained_variance — a global fraction of variance explained
        # (1 - Var(res)/Var(y)), non-additive like R². Under LOO every fold
        # value is identically 1.0 (sklearn on a single pair), so the fold
        # mean would silently not depend on the model at all.
        "explained_variance",
        # max absolute error — the max over the sample, not a per-sample mean.
        "neg_max_error",
        # median absolute error — the median over the sample, not a
        # per-sample mean. Under LOO the fold mean of single-row medians
        # degenerates into MAE, silently substituting the metric.
        "neg_median_absolute_error",
    }
)


def is_non_additive_metric(name: str) -> bool:
    """Return whether a metric must be computed over the pooled OOF vector.

    For non-additive metrics (RMSE, MSE, R², nRMSE, RMSLE, D²,
    explained_variance, max error, median absolute error) the value over the
    concatenated out-of-fold prediction vector differs from the average of
    the per-fold values (e.g. pooled RMSE² = mean of per-fold MSE, not the
    mean of per-fold RMSE; pooled R² is not the mean of fold R²; the nRMSE
    normalization range also changes; under LOO the fold R²/EV are undefined
    or constant, and the median degenerates into the mean). Such metrics are
    therefore computed over the whole vector at once. Additive metrics (MAE
    and similar per-sample means) stay on the fold-average path — their fold
    mean equals the pooled value.

    Args:
        name: Metric name (user or sklearn alias, case-insensitive;
            surrounding whitespace is ignored).

    Returns:
        bool: True for non-additive metrics, False for additive ones.
    """
    custom = lookup_custom_metric(name)
    if custom is not None:
        return not custom.additive
    return name.lower().strip() in _NON_ADDITIVE_METRICS


# Fallback-warning deduplication: when a scorer cannot be pooled (no raw
# ``_score_func`` exposed, or the pooled value is impossible), the engine
# falls back to the per-fold mean. The WARNING is emitted exactly once per
# (algorithm, phase) pair — added to the set on first emission — so the
# metric degradation leaves a trace in the log without spamming one message
# per trial/fold. The set is guarded by a lock: the fallback
# paths run concurrently in the "processes"/threads parallel mode.
_pooled_fallback_lock = threading.Lock()
_pooled_fallback_warned: set[tuple[str, str]] = set()


def warn_pooled_fallback_once(*, algo_name: str, phase_name: str, reason: str) -> None:
    """Log a WARNING once per (algorithm, phase) about the pooled fallback.

    When the pooled evaluation of a non-additive metric is impossible (the
    scorer does not expose the private ``_score_func``/``_sign``/``_kwargs``
    attributes, or no valid OOF pairs remain), the engine silently returns
    the per-fold mean instead of the pooled value — the reported metric
    changes without a trace in the log. This helper emits a single WARNING
    for the first occurrence per (``algo_name``, ``phase_name``) pair and
    stays silent for the subsequent occurrences of the same pair.

    Args:
        algo_name: The algorithm being evaluated (e.g. 'ridge').
        phase_name: The pipeline phase (e.g. an HPO phase name, or
            'final_fit' for the final ``ModelTrainer`` fit).
        reason: The human-readable cause of the fallback.

    Returns:
        None
    """
    key = (algo_name, phase_name)
    with _pooled_fallback_lock:
        if key in _pooled_fallback_warned:
            return
        _pooled_fallback_warned.add(key)
    logger.warning(
        "Pooled evaluation of the metric is not available for algorithm "
        "'%s' in phase '%s': %s. Falling back to the per-fold mean — the "
        "reported value may differ from the pooled estimate.",
        algo_name,
        phase_name,
        reason,
    )


def reset_pooled_fallback_warnings() -> None:
    """Clear the warn-once deduplication state (test helper).

    ``warn_pooled_fallback_once`` logs at most once per (algorithm, phase)
    pair for the whole process lifetime. Tests exercise the fallback with
    different pairs, so they call this helper (e.g. in an autouse fixture)
    to reset the recorded pairs between tests.
    """
    with _pooled_fallback_lock:
        _pooled_fallback_warned.clear()


def _global_nrmse(y_true: Array, y_pred: Array, target_range: float) -> float:
    """Compute the global normalized RMSE
    using a fixed range.
    Calculation logic:
    1. Input range validation: if `target_range` is below the threshold 1e-6,
    the normalization is undefined. A perfect prediction (RMSE = 0) is
    scored as 0.0; otherwise `inf` is returned to prevent numerical
    instability.
    2. The standard RMSE is computed.
    3. The error is normalized by a precomputed global range
    (independent of the current split)."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if target_range < 1e-6:
        if rmse == 0.0:
            return 0.0
        logger.warning("Global target_range is too small. Returning +inf.")
        return float("inf")

    return rmse / target_range


def get_global_nrmse_scorer(global_y: Array) -> ScorerCallable:
    """Create a Scikit-Learn compatible scorer object for the global NRMSE.
    Creation logic:
    1. The minimum and maximum values are computed
    from the passed full vector `global_y`.
    2. The global range `target_range` is calculated.
    3. A scorer object is built via `make_scorer`,
    wrapping the `_global_nrmse` function.
    4. The `greater_is_better=False` flag is set
    so that sklearn inverts the metric for maximization.
    Args:
        global_y: Full target variable vector
        for computing the global range.
    Returns:
        ScorerCallable: A Scorer object for use in GridSearchCV or cross_validate.
    """
    y_max = np.max(global_y)
    y_min = np.min(global_y)
    target_range = float(y_max - y_min)

    scorer = make_scorer(
        _global_nrmse, greater_is_better=False, target_range=target_range
    )

    return as_scorer(scorer)


# --------------------------------------------------------------------------- #
#  Private registry of "raw" metrics (without sign inversion etc.)
# --------------------------------------------------------------------------- #
_METRICS: dict[str, MetricFn] = {
    # "lower → better"
    "rmse": rmse,
    "nrmse": nrmse,
    "global_nrmse": _global_nrmse,
    # "higher → better"
    "r2": r2_score,
    # alias: "higher → better" (negative RMSE)
    "neg_root_mean_squared_error": lambda y_t, y_p: -rmse(y_t, y_p),
}


# --------------------------------------------------------------------------- #
#  Public helpers — may be useful externally
# --------------------------------------------------------------------------- #
def get_metric(name: str) -> MetricFn:
    """Get the "raw" metric computation function from the internal registry.
    Lookup logic:
    1. The metric name is lowercased to avoid lookup errors.
    2. The name is checked against the `_METRICS` registry.
    3. If the metric is not found, a `KeyError` is raised.
    Args:
        name: Metric name (e.g. 'rmse' or 'nrmse').
    Returns:
        MetricFn: A function accepting (y_true, y_pred) and returning a float.
    """
    custom = lookup_custom_metric(name)
    if custom is not None:
        return custom_metric_function(custom)
    lname = name.lower()
    if lname not in _METRICS:
        raise KeyError(f"Metric '{name}' not implemented.")
    return _METRICS[lname]


def _resolve_scorer(name: str) -> Scorer:
    """Resolve a metric name into an actual scorer object.

    Resolution logic:
    1. For metrics in the ``SCORER_OBJECTS`` registry, the preconfigured
       ``make_scorer`` object is returned (the first tuple element).
    2. Otherwise the name is delegated to ``sklearn.metrics.get_scorer``.

    A registered custom metric (``register_custom_metrics``) takes precedence
    over both."""
    custom = lookup_custom_metric(name)
    if custom is not None:
        return build_custom_scorer(custom)
    lname = name.lower()
    if lname in SCORER_OBJECTS:
        return SCORER_OBJECTS[lname][0]
    try:
        return as_scorer(sklearn_get_scorer(lname))
    except ValueError as err:
        raise ValueError(
            f"Metric '{name}' not implemented. Use one of the registered "
            "metrics or a valid sklearn scorer name "
            "(see sklearn.metrics.get_scorer_names())."
        ) from err


@lru_cache(maxsize=256)
def _sklearn_direction(name: str) -> bool:
    """Determine the optimization direction from a sklearn scorer object.

    Only the "stable" part is cached: the sklearn scorers registry does not
    change at runtime, so the result for a given name is deterministic and
    safe to cache. In contrast, the ``SCORER_OBJECTS`` registry can be
    extended/changed by the user, so it is read without caching
    (see ``is_greater_better``).

    The scorer object exposes a direction flag (read through
    ``common.sklearn_compat.scorer_sign``): +1 — "higher is better", -1 —
    inverted error (neg_ prefix), which the optimizer still maximizes."""
    scorer = _resolve_scorer(name)
    sign = scorer_sign(scorer)
    if sign is not None:
        return bool(sign > 0) or name.startswith("neg_")
    return True


def is_greater_better(name: str) -> bool:
    """Determine the optimization direction of a metric: "higher is better"?

    The direction is determined from the actual scorer object, not from
    name substrings:
    1. For metrics in the ``SCORER_OBJECTS`` registry, the direction is
       stored explicitly next to the scorer (rmse/mae/mse/nrmse — False,
       r2 and neg_root_mean_squared_error — True). The registry is read each
       time without caching: it is mutable, and the result must reflect the
       current state.
    2. For the remaining names the ``sklearn.metrics.get_scorer`` object is
       used: all sklearn scorers are designed such that a higher value is
       better — error metrics are already inverted into neg_ scorers
       (``_sign == -1``), score metrics are returned as is (``_sign == +1``).
       This path is stable and cached (``_sklearn_direction``).

    Args:
        name: Metric name.

    Returns:
        bool: True when the metric value is maximized (r2, neg_* metrics),
            False for error metrics (RMSE, MAE, MSE, NRMSE, global_nrmse).

    Raises:
        ValueError: If the metric is unknown to both the registry and sklearn.
    """
    custom = lookup_custom_metric(name)
    if custom is not None:
        return natural_greater_is_better(custom)
    lname = name.lower()
    # 1. Explicit direction from the private registry — no cache.
    if lname in SCORER_OBJECTS:
        return SCORER_OBJECTS[lname][1]
    # 2. Dynamic global NRMSE — an error ("lower is better"), just like
    #    regular NRMSE. The scorer requires global_y and is not resolved by
    #    sklearn, so it is handled explicitly (in sync with to_user_value).
    if lname == "global_nrmse":
        return False
    # 3. Stable sklearn scorers — with result caching.
    return _sklearn_direction(lname)


def is_error_metric(name: str) -> bool:
    """Return whether a metric is an error in the user-facing representation.

    Determined from the actual scorer object (its direction flag, via
    ``common.sklearn_compat.scorer_sign``):
    inverted error scorers (-RMSE, -MAE, all neg_ metrics) return a positive
    error value to the user → True; score metrics (R² and similar) are
    returned as is → False.

    Args:
        name: Metric name.

    Returns:
        bool: True for error metrics (RMSE, MAE, MSE, NRMSE, neg_* metrics),
            False for score metrics (R², accuracy, etc.).

    Raises:
        ValueError: If the metric is unknown to both the registry and sklearn.
    """
    lname = name.lower()
    if lname == "global_nrmse":
        return True
    scorer = _resolve_scorer(lname)
    sign = scorer_sign(scorer)
    return sign is not None and sign < 0


def direction_label(name: str) -> str:
    """Return a human-readable metric direction for logs.

    User-facing metric values (``to_user_value``) in logs must come with their
    direction: ``"min better"`` for errors, ``"max better"`` for score
    metrics. The direction is taken from ``user_direction`` (user semantics),
    not from the optimizer flag ``greater_is_better`` — for neg_ metrics these
    semantics diverge (the optimizer maximizes -RMSE, while a smaller value is
    better for the user).

    Args:
        name: Metric name.

    Returns:
        str: ``"min better"`` for errors, ``"max better"`` for score metrics.

    Raises:
        ValueError: If the metric is unknown to both the registry and sklearn.
    """
    return "min better" if user_direction(name) == "minimize" else "max better"


def user_direction(name: str) -> Literal["minimize", "maximize"]:
    """Determine the metric direction in user semantics.

    Unlike ``is_greater_better`` (optimizer semantics — "higher is better"
    for all scorers), returns the direction for values in the user-facing
    representation (``to_user_value``):

    - error metrics (RMSE, MAE, MSE, NRMSE, global_nrmse and all neg_ metrics)
      → ``"minimize"``: in user semantics a smaller value is better;
    - score metrics (R², accuracy, etc.) → ``"maximize"``: a larger value
      is better.

    The direction is required by the finalist-pool corridor formula:
    the multiplicative corridor form depends on which value is better —
    smaller or larger (for R² with a negative leader the multiplicative form
    is incorrect, see ``select_finalists``).

    Args:
        name: Metric name.

    Returns:
        Literal["minimize", "maximize"]: Direction in user semantics:
            "minimize" for errors, "maximize" for score metrics.

    Raises:
        ValueError: If the metric is unknown to both the registry and sklearn.
    """
    lname = name.lower()
    # Errors are inverted by the scorer but returned to the user as natural
    # values ("lower is better"): this has priority over greater_is_better,
    # which is true for neg_ metrics (optimizer semantics). For all other
    # metrics the user semantics is "higher is better".
    if is_error_metric(lname):
        return "minimize"
    return "maximize"


def to_user_value(name: str, raw_value: float) -> float:
    """Convert a "raw" scorer value to user semantics.

    Error scorers (including all neg_ metrics) return an inverted value
    (-RMSE, -MAE, ...) so that the optimizer can maximize. The natural metric
    value is returned to the user: RMSE → positive RMSE, MAE → positive MAE,
    R² → ordinary R².

    Note: non-finite values (e.g. -inf from NRMSE on a constant target) are
    inverted as usual — this is the existing contract of
    ``ModelTrainer.val_score``/``additional_scores``. Protection against the
    worst-score sentinel leaking into the report is provided by the final
    winner-score invariant at the orchestrator level
    (``component.is_valid_winner_score``), not by this function.

    Args:
        name: Metric name.
        raw_value: "Raw" value returned by the scorer object.

    Returns:
        float: The metric value in the user-facing representation.
    """
    value = float(raw_value)
    if name.lower() == "global_nrmse":
        # Dynamic NRMSE scorer: an error, always returns -NRMSE.
        return -value
    scorer = _resolve_scorer(name)
    sign = scorer_sign(scorer)
    if sign is not None and sign < 0:
        return -value
    return value


def get_scorer_object(name: str, global_y: Array | None = None) -> Scorer | str:
    """Get a scorer object ready for use in sklearn tools.
    Lookup logic:
    1. Handle 'global_nrmse': requires `global_y` to be present
    for creating the dynamic scorer.
    2. Search the `SCORER_OBJECTS` registry: returns the preconfigured custom scorers.
    3. Fallback: if the name is not in the registry, the
    standard `sklearn.metrics.get_scorer` is used.
    Args:
        name: Name of the requested scorer.
        global_y: Optional target array for global metrics.
    Returns:
        A scorer callable (a custom scorer or an sklearn scorer object).
    """
    custom = lookup_custom_metric(name)
    if custom is not None:
        return build_custom_scorer(custom)
    lname = name.lower()

    # Special handling for the global NRMSE
    if lname == "global_nrmse":
        if global_y is None:
            raise ValueError(
                "For 'global_nrmse', 'global_y' must be passed to get_scorer_object"
            )
        return get_global_nrmse_scorer(global_y)

    # If this is our custom metric (nrmse, rmse, etc.)
    if lname in SCORER_OBJECTS:
        return SCORER_OBJECTS[lname][0]

    # Otherwise return the name as is
    # (sklearn will find the built-in metric itself)
    scorer = sklearn_get_scorer(lname)
    return cast(Scorer | str, scorer)


# --------------------------------------------------------------------------- #
#  Custom metrics declared by a dotted import path
# --------------------------------------------------------------------------- #
#: A custom metric name: lowercase letters, digits and underscores.
_CUSTOM_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")

ERR_CUSTOM_NAME_COLLISION = "custom_metric_name_collision"


def reserved_metric_names() -> frozenset[str]:
    """The names a custom metric must not take.

    The built-in metrics and their aliases, ``global_nrmse`` and every
    scorer name known to ``sklearn.metrics.get_scorer`` — a custom metric
    must never shadow (or be shadowed by) a metric the engine resolves
    without it.
    """
    return frozenset(
        {
            *SCORER_OBJECTS,
            *_METRICS,
            *ALIAS_TO_SKLEARN,
            *ALIAS_TO_SKLEARN.values(),
            "global_nrmse",
            *get_scorer_names(),
        }
    )


def check_custom_metric_name(name: object) -> None:
    """Check that ``name`` can name a custom metric.

    Raises:
        PydanticCustomError: ``custom_metric_invalid_name`` — not a string
            matching ``^[a-z][a-z0-9_]*$``; ``custom_metric_name_collision`` —
            a name from ``reserved_metric_names``.
    """
    if not isinstance(name, str) or not _CUSTOM_NAME_RE.match(name):
        raise PydanticCustomError(
            ERR_CUSTOM_NAME_INVALID,
            "custom metric name {name} must match ^[a-z][a-z0-9_]*$",
            {"name": repr(name)},
        )
    if name in reserved_metric_names():
        raise PydanticCustomError(
            ERR_CUSTOM_NAME_COLLISION,
            "custom metric name '{name}' is already a built-in or sklearn "
            "metric name; choose another name",
            {"name": name},
        )


def validate_custom_metrics(
    custom_metrics: Mapping[str, CustomMetricSpec | Mapping[str, object]] | None,
) -> dict[str, CustomMetricSpec]:
    """Validate custom metric declarations keyed by their metric name.

    Args:
        custom_metrics: Metric name → ``CustomMetricSpec`` or a dict with
            its fields (validated, which imports the callable). ``None`` —
            no custom metrics.

    Returns:
        dict[str, CustomMetricSpec]: The validated declarations.

    Raises:
        PydanticCustomError: A ``ValueError`` with the code
            ``custom_metric_invalid_name`` (a name not matching
            ``^[a-z][a-z0-9_]*$``), ``custom_metric_name_collision`` (a name
            of a built-in or sklearn metric) or a spec validation code (see
            ``CustomMetricSpec``).
    """
    if not custom_metrics:
        return {}
    result: dict[str, CustomMetricSpec] = {}
    for name, raw in custom_metrics.items():
        check_custom_metric_name(name)
        spec = (
            raw
            if isinstance(raw, CustomMetricSpec)
            else CustomMetricSpec.model_validate(raw)
        )
        try:
            result[name] = validate_custom_metric_spec(spec)
        except PydanticCustomError as err:
            raise PydanticCustomError(
                err.type,
                f"general.custom_metrics.{name}: {err.message()}",
                err.context,
            ) from err
    return result


def register_custom_metrics(
    custom_metrics: Mapping[str, CustomMetricSpec] | None,
) -> None:
    """Make validated custom metrics resolvable by name in this process.

    Every helper of this module (scorer, direction, user value, additivity)
    resolves a registered custom name before the built-in metrics. The
    engine entry points (``train_best_model``, the HPO run, ``ModelTrainer``)
    call this with the declarations they receive, so the registry is rebuilt
    in every worker process from the pickled specs.

    Args:
        custom_metrics: Metric name → validated declaration (``None`` or
            empty — nothing to register).
    """
    for name, spec in (custom_metrics or {}).items():
        register_custom_metric(name, spec)


# BBC-CV lives in a cohesive module of its own (split out of this file by the
# module-size limit); the public names are re-exported here so the documented
# import path (``configurable_automl_engine.common.metrics``) keeps working.
from configurable_automl_engine.common.bbc_cv import (
    BBC_MAX_OOF_CELLS,
    BBC_N_BOOTSTRAP,
    BBC_TIME_BUDGET_SECONDS,
    bbc_cv_score,
)

__all__ = [
    "AVAILABLE_METRICS",
    "BBC_MAX_OOF_CELLS",
    "BBC_N_BOOTSTRAP",
    "BBC_TIME_BUDGET_SECONDS",
    "BUILTIN_METRIC_DIRECTIONS",
    "bbc_cv_score",
    "oof_rmse",
    "pooled_scorer_value",
    "to_sklearn_name",
]
