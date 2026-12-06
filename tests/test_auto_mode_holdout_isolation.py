"""Hold-out isolation of the remaining ``auto`` modes (G4).

The suite pins the third honesty invariant of
``skills/metric-honesty-invariants/SKILL.md`` ("no holdout or future
information in decisions made before verification") for the ``auto`` modes
that were not covered by the target-transform suite
(``tests/test_target_transform_auto.py``):

* the class-based scaling / outlier preset choice
  (``resolve_preprocessing_preset`` with an empty override -- the
  "automatic selection" documented in :class:`PreprocessingOverride`);
* ``general.validation_strategy: "auto"`` -- resolved from the number of rows
  of the TRAIN part of the outer split, never from the full data;
* ``general.sanity_gate.corridor_mode: "auto"`` -- resolved from the metric
  type (error vs signed score);
* ``general.target_transform: "auto"`` -- a regression link to
  ``test_auto_decision_ignores_holdout_target_values``.

Each mode is checked twice, following the "leak poisoning" pattern 3 of the
skill:

1. the positive test asserts that the *observable* choice is unchanged when
   the reserved hold-out is poisoned (extreme / NaN / Inf values), is absent
   (``holdout_fraction: null``) or is degenerate;
2. the negative-control test monkeypatches the public decision seam so that
   the ``auto`` choice *does* read the hold-out, and asserts that the very
   same invariant assertion then fails -- proving the positive test has
   teeth and is not tautological.

The documented carve-out ``_fallback_transform_for_full_y`` (a domain-safety
guard of the final refit that reads the full target by design) is NOT
poisoned against: the tests pin the *method choice*, not the guard.

The hold-out row labels are computed with the shared
``tests.honesty_spies.resolve_holdout_indices`` helper (the infrastructure of
the G1 suite): the split is reproduced from the RAW data with the same public
rule and seed, so the reference is independent of ``PreparedData`` and of the
engine's own bookkeeping.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

import configurable_automl_engine.preprocessing_presets as preprocessing_presets
import configurable_automl_engine.training_engine.data_prep as data_prep
import configurable_automl_engine.training_engine.finalists as finalists
from configurable_automl_engine.common.definitions import (
    TargetTransform,
    ValidationStrategy,
)
from configurable_automl_engine.preprocessing import resolve_target_transform
from configurable_automl_engine.preprocessing_presets import (
    RobustScaling,
    format_outliers,
    resolve_preprocessing_preset,
    scaling_type,
)
from configurable_automl_engine.training_engine.config_parser import Config
from configurable_automl_engine.training_engine.data_prep import prepare_dataset
from configurable_automl_engine.training_engine.finalists import select_finalists
from configurable_automl_engine.training_engine.state import PhaseResult
from configurable_automl_engine.validation import make_cv
from tests.honesty_spies import resolve_holdout_indices


# ==========================================================================
# Fixtures and helpers
# ==========================================================================

#: Probe-channel the leaky negative-control seams read from. The production
#: code never touches it; only the monkeypatched wrappers do.
_LAST_HOLDOUT: dict[str, Any] = {"values": np.array([0.0]), "target": pd.Series([0.0])}


def _base_config(**general: Any) -> dict[str, Any]:
    """Return a minimal valid engine config with the given general overrides."""
    general.setdefault("random_state", 42)
    return {
        "general": {
            "phases": [
                {"name": "p1", "n_trials": 1, "action": "all_algorithms"},
                {
                    "name": "final",
                    "n_trials": 1,
                    "action": "select",
                    "strategy": "cv_best",
                    "output": "winner",
                },
            ],
            **general,
        },
        "algorithms": {"ridge": {"enable": True}},
        "oversampling": {"enable": False},
    }


def _regression_df(n_rows: int = 60, n_features: int = 3, seed: int = 7) -> pd.DataFrame:
    """Return a deterministic numeric regression frame with a ``target`` column."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({f"f{i}": rng.normal(size=n_rows) for i in range(n_features)})
    df["target"] = 2.0 * df["f0"] + rng.normal(scale=0.1, size=n_rows)
    return df


def _holdout_labels(df: pd.DataFrame, cfg: Config) -> tuple[int, ...]:
    """Return the outer hold-out row labels (an independent reference).

    Reuses the shared ``tests.honesty_spies.resolve_holdout_indices`` helper,
    which recomputes the split from the RAW data with the same public rule and
    seed -- never from ``PreparedData`` (a bug that handed the hold-out rows to
    the pipeline could also corrupt that container). An empty tuple means no
    hold-out is reserved.
    """
    return tuple(sorted(resolve_holdout_indices(df, cfg, target="target")))


def _record_holdout(df: pd.DataFrame, labels: tuple[int, ...]) -> None:
    """Expose the current hold-out rows on the leak-probe channel."""
    if not labels:
        _LAST_HOLDOUT["values"] = np.array([0.0])
        _LAST_HOLDOUT["target"] = pd.Series([0.0])
        return
    rows = df.loc[list(labels)]
    _LAST_HOLDOUT["values"] = rows[_feature_columns(df)].to_numpy()
    _LAST_HOLDOUT["target"] = rows["target"].reset_index(drop=True)


def _feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the feature (non-target) column names."""
    return [column for column in df.columns if column != "target"]


def _poison_features(
    df: pd.DataFrame, labels: tuple[int, ...], value: float
) -> pd.DataFrame:
    """Return a copy of ``df`` with the hold-out feature rows set to ``value``."""
    poisoned = df.copy()
    columns = _feature_columns(poisoned)
    poisoned.loc[list(labels), columns] = value
    return poisoned


def _poison_target(
    df: pd.DataFrame, labels: tuple[int, ...], value: float
) -> pd.DataFrame:
    """Return a copy of ``df`` with the hold-out target rows set to ``value``."""
    poisoned = df.copy()
    poisoned.loc[list(labels), "target"] = value
    return poisoned


def _preset_signature(preset: Any) -> tuple[str, str, str, str]:
    """Return the observable identity of a resolved preprocessing preset."""
    return (
        preset.algorithm_class,
        scaling_type(preset.scaling),
        format_outliers(preset.outliers),
        preset.imputation_strategy,
    )


# ==========================================================================
# 1. Scaling / outlier preset choice (``resolve_preprocessing_preset``)
# ==========================================================================

_PRESET_ALGORITHMS = (
    "ridge",  # scale-sensitive -> standard scaling
    "random_forest",  # trees -> no scaling
    "poissonregressor",  # GLM skewed -> robust scaling
    "isotonic_regression",  # univariate -> no scaling
)


def _preset_choice(
    df: pd.DataFrame, cfg: Config
) -> tuple[tuple[str, str, str, str], ...]:
    """Resolve the automatic preset for every probe algorithm.

    ``prepare_dataset`` is called first so the run "sees" the poisoned
    hold-out through the same public pipeline entry point as the other modes;
    the real preset resolver is a pure function of ``(algorithm, override)``
    and never reads the data it was prepared with.
    """
    labels = _holdout_labels(df, cfg)
    _record_holdout(df, labels)
    prepare_dataset(cfg.model_copy(deep=True), df.copy(), "target")
    return tuple(
        _preset_signature(preprocessing_presets.resolve_preprocessing_preset(algorithm))
        for algorithm in _PRESET_ALGORITHMS
    )


def test_scaling_and_outlier_preset_choice_ignores_holdout() -> None:
    """The automatic preset is class-based and independent of the hold-out.

    The choice is pinned to concrete class presets (so a future data-driven
    regression is caught) and re-checked after the hold-out rows are poisoned
    with extreme / NaN / Inf feature values: the choice must be identical.
    This mode is class-based by construction, so the test is a deliberate
    invariant pin rather than a behavioural regression -- the negative
    control below proves it is sensitive to a leak.
    """
    df = _regression_df()
    cfg = Config.model_validate(_base_config(holdout_fraction=0.25))
    labels = _holdout_labels(df, cfg)
    assert len(labels) == 15

    clean = _preset_choice(df, cfg)
    # Regression pin: the automatic selection resolves to the class presets.
    assert clean[0][1] == "standard"  # ridge
    assert clean[1][1] == "none"  # random_forest
    assert clean[2][1] == "robust"  # poissonregressor
    assert clean[3][1] == "none"  # isotonic_regression

    for poison in (1e9, -1e9, np.nan, np.inf):
        poisoned = _poison_features(df, labels, float(poison))
        assert _preset_choice(poisoned, cfg) == clean


def test_scaling_and_outlier_preset_choice_negative_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hold-out-dependent preset choice breaks the invariant assertion.

    The seam is monkeypatched with a leaky resolver that reads the poisoned
    hold-out extremes and downgrades the scaling -- exactly the leak the
    positive test forbids. The positive invariant assertion then fails.
    """
    df = _regression_df()
    cfg = Config.model_validate(_base_config(holdout_fraction=0.25))
    labels = _holdout_labels(df, cfg)
    clean = _preset_choice(df, cfg)

    real_resolve = resolve_preprocessing_preset

    def leaky_resolve(
        algorithm: str,
        override: Any = None,
        *,
        default_override: Any = None,
    ) -> Any:
        preset = real_resolve(algorithm, override, default_override=default_override)
        # Deliberate leak: a hold-out extreme flips the scaling choice.
        if float(np.nanmax(_LAST_HOLDOUT["values"])) > 1e6:
            return preset.model_copy(update={"scaling": RobustScaling()})
        return preset

    monkeypatch.setattr(
        preprocessing_presets, "resolve_preprocessing_preset", leaky_resolve
    )

    poisoned = _poison_features(df, labels, 1e9)
    poisoned_choice = _preset_choice(poisoned, cfg)
    with pytest.raises(AssertionError):
        assert poisoned_choice == clean


def test_scaling_and_outlier_preset_choice_without_holdout() -> None:
    """With no reserved hold-out the automatic preset is unchanged."""
    df = _regression_df()
    with_holdout = Config.model_validate(_base_config(holdout_fraction=0.25))
    without_holdout = Config.model_validate(_base_config(holdout_fraction=None))
    assert _preset_choice(df, without_holdout) == _preset_choice(df, with_holdout)


# ==========================================================================
# 2. ``general.validation_strategy: "auto"``
# ==========================================================================


def _validation_choice(df: pd.DataFrame, cfg: Config) -> tuple[Any, int, int]:
    """Return the resolved validation strategy, fold count and train size.

    The train size is the observable the ``auto`` decision must be based on:
    it is the number of rows of the TRAIN part of the outer split.
    """
    prepared = prepare_dataset(cfg.model_copy(deep=True), df.copy(), "target")
    return prepared.resolved_validation, prepared.resolved_n_folds, len(prepared.X)


def _full_data_auto_method(n_rows: int) -> str:
    """Return the method ``auto`` would pick on the full (unsplit) data."""
    method, _, _ = make_cv(
        n_samples=n_rows,
        validation_strategy="auto",
        n_folds=5,
        random_state=42,
        test_size=0.2,
        n_features=3,
    )
    return method


def test_validation_strategy_auto_ignores_holdout() -> None:
    """``auto`` is resolved from the TRAIN-part row count, not the full data.

    On this fixture the train part has 15 rows (LOO) while the full data has
    60 (continuous k-fold): a leak that resolves ``auto`` before the hold-out
    is removed would pick a different strategy. The hold-out values are then
    poisoned and the choice must stay LOO.
    """
    df = _regression_df(n_rows=60)
    cfg = Config.model_validate(
        _base_config(validation_strategy="auto", holdout_fraction=0.75)
    )
    strategy, n_folds, train_rows = _validation_choice(df, cfg)
    assert train_rows == 15
    assert strategy is ValidationStrategy.loo

    # The full-data decision differs: the test would catch a size leak.
    assert _full_data_auto_method(len(df)) != "loo"

    labels = _holdout_labels(df, cfg)
    for poison in (1e12, -1e12, np.nan, np.inf):
        poisoned = _poison_features(df, labels, float(poison))
        assert _validation_choice(poisoned, cfg) == (strategy, n_folds, train_rows)


def test_validation_strategy_auto_negative_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolving ``auto`` on the full data (a size leak) breaks the invariant."""
    df = _regression_df(n_rows=60)
    cfg = Config.model_validate(
        _base_config(validation_strategy="auto", holdout_fraction=0.75)
    )
    expected = _validation_choice(df, cfg)
    assert expected[0] is ValidationStrategy.loo

    real_make_cv = make_cv

    def leaky_make_cv(n_samples: int, **kwargs: Any) -> Any:
        # Deliberate leak: resolve ``auto`` on the full data, before the
        # outer hold-out is split off.
        return real_make_cv(n_samples=len(df), **kwargs)

    monkeypatch.setattr(data_prep, "make_cv", leaky_make_cv)

    leaked = _validation_choice(df, cfg)
    assert leaked[0] is ValidationStrategy.k_fold
    with pytest.raises(AssertionError):
        assert leaked == expected


def test_validation_strategy_auto_without_holdout() -> None:
    """Without a hold-out ``auto`` is resolved on the full data (no split)."""
    df = _regression_df(n_rows=60)
    cfg = Config.model_validate(
        _base_config(validation_strategy="auto", holdout_fraction=None)
    )
    strategy, _, train_rows = _validation_choice(df, cfg)
    assert train_rows == len(df)
    assert strategy.value == _full_data_auto_method(len(df))


def test_validation_strategy_auto_uniform_holdout() -> None:
    """A degenerate (constant) hold-out does not change the resolved strategy."""
    df = _regression_df(n_rows=60)
    cfg = Config.model_validate(
        _base_config(validation_strategy="auto", holdout_fraction=0.75)
    )
    expected = _validation_choice(df, cfg)
    labels = _holdout_labels(df, cfg)
    degenerate = _poison_features(df, labels, 0.0)
    assert _validation_choice(degenerate, cfg) == expected


# ==========================================================================
# 3. ``general.sanity_gate.corridor_mode: "auto"``
# ==========================================================================

#: Scores of the corridor probe. On the signed ``r2`` metric the automatic
#: (additive) form keeps only the leader, while the multiplicative form would
#: also keep ``b`` -- so the two forms are distinguishable through the pool.
_CORRIDOR_SCORES: dict[str, float] = {"a": 0.9, "b": 0.75, "c": 0.5}


def _corridor_pool(
    df: pd.DataFrame,
    cfg: Config,
    *,
    metric_user: str = "r2",
    corridor_mode: str = "auto",
) -> list[str]:
    """Return the finalists pool of the corridor probe (public observable)."""
    labels = _holdout_labels(df, cfg)
    _record_holdout(df, labels)
    prepare_dataset(cfg.model_copy(deep=True), df.copy(), "target")
    results = {
        name: PhaseResult(score=score, params={})
        for name, score in _CORRIDOR_SCORES.items()
    }
    return select_finalists(
        results,
        metric_user=metric_user,
        top_k_candidates=3,
        corridor_delta=0.2,
        corridor_mode=corridor_mode,  # type: ignore[arg-type]
    )


def test_corridor_mode_auto_ignores_holdout() -> None:
    """``corridor_mode: "auto"`` is resolved by the metric type only.

    For the signed ``r2`` metric the automatic resolution is the additive
    form (equal to the explicit ``additive`` pool, different from the
    multiplicative one). Poisoning the hold-out features must not change the
    pool: the mode resolution never reads the data.
    """
    df = _regression_df()
    cfg = Config.model_validate(_base_config(holdout_fraction=0.25))
    labels = _holdout_labels(df, cfg)

    auto = _corridor_pool(df, cfg, corridor_mode="auto")
    additive = _corridor_pool(df, cfg, corridor_mode="additive")
    multiplicative = _corridor_pool(df, cfg, corridor_mode="multiplicative")
    assert auto == additive == ["a"]
    assert multiplicative == ["a", "b"]  # the forms really differ

    for poison in (1e9, np.nan, np.inf):
        poisoned = _poison_features(df, labels, float(poison))
        assert _corridor_pool(poisoned, cfg, corridor_mode="auto") == auto


def test_corridor_mode_auto_negative_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hold-out-dependent metric classification breaks the invariant.

    ``is_error_metric`` (the seam of the ``auto`` resolution) is monkeypatched
    to report a hold-out extreme as an error metric, flipping the signed
    ``r2`` metric from the additive to the multiplicative form. The positive
    pool assertion then fails.
    """
    df = _regression_df()
    cfg = Config.model_validate(_base_config(holdout_fraction=0.25))
    labels = _holdout_labels(df, cfg)
    clean = _corridor_pool(df, cfg, corridor_mode="auto")

    real_is_error_metric = finalists.is_error_metric

    def leaky_is_error_metric(metric_user: str) -> bool:
        # Deliberate leak: a hold-out extreme reclassifies the metric.
        if float(np.nanmax(_LAST_HOLDOUT["values"])) > 1e6:
            return True
        return real_is_error_metric(metric_user)

    monkeypatch.setattr(finalists, "is_error_metric", leaky_is_error_metric)

    poisoned = _poison_features(df, labels, 1e9)
    leaked = _corridor_pool(poisoned, cfg, corridor_mode="auto")
    assert leaked == ["a", "b"]
    with pytest.raises(AssertionError):
        assert leaked == clean


def test_corridor_mode_auto_without_holdout() -> None:
    """Without a hold-out the automatic corridor mode is unchanged."""
    df = _regression_df()
    with_holdout = Config.model_validate(_base_config(holdout_fraction=0.25))
    without_holdout = Config.model_validate(_base_config(holdout_fraction=None))
    assert _corridor_pool(df, without_holdout) == _corridor_pool(df, with_holdout)


# ==========================================================================
# 4. ``general.target_transform: "auto"`` (regression link)
# ==========================================================================


def _target_transform_choice(df: pd.DataFrame, cfg: Config) -> TargetTransform:
    """Return the target transform the pipeline is built with."""
    labels = _holdout_labels(df, cfg)
    _record_holdout(df, labels)
    run_cfg = cfg.model_copy(deep=True)
    prepare_dataset(run_cfg, df.copy(), "target")
    return run_cfg.general.target_transform


def test_auto_target_transform_choice_ignores_holdout() -> None:
    """Regression link to ``test_auto_decision_ignores_holdout_target_values``.

    The train part of the outer split stays symmetric while a large positive
    hold-out poison makes the FULL target right-skewed -- a pre-#143 decision
    on the full vector would resolve ``log1p``. The resolved method must stay
    ``none`` (the decision sample is the train part). The existing test covers
    the same scenario; this test re-pins it next to the other ``auto`` modes
    and adds a NaN/Inf hold-out edge case.
    """
    df = _regression_df(n_rows=60)
    df["target"] = df["target"] + 10.0  # min(y) > -1: log1p stays in-domain
    cfg = Config.model_validate(
        _base_config(target_transform="auto", holdout_fraction=0.25)
    )
    labels = _holdout_labels(df, cfg)

    train_part = df["target"].drop(list(labels))
    assert abs(float(pd.Series(train_part).skew())) < 1.0

    poisoned = _poison_target(df, labels, 1e6)
    full_skew = float(pd.Series(poisoned["target"]).skew())
    assert full_skew > 1.0  # the poison really skews the full vector
    assert float(poisoned["target"].min()) > -1.0  # log1p stays legal

    assert _target_transform_choice(df, cfg) is TargetTransform.none
    assert _target_transform_choice(poisoned, cfg) is TargetTransform.none

    # Edge case: a NaN/Inf hold-out *feature* (the target is validated
    # upstream) must not change the decision either.
    for poison in (np.nan, np.inf):
        feature_poisoned = _poison_features(df, labels, float(poison))
        assert _target_transform_choice(feature_poisoned, cfg) is TargetTransform.none


def test_auto_target_transform_choice_negative_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Deciding on the full target (a leak) breaks the invariant assertion."""
    df = _regression_df(n_rows=60)
    df["target"] = df["target"] + 10.0
    cfg = Config.model_validate(
        _base_config(target_transform="auto", holdout_fraction=0.25)
    )
    labels = _holdout_labels(df, cfg)
    clean = _target_transform_choice(df, cfg)
    assert clean is TargetTransform.none

    real_resolve = resolve_target_transform

    def leaky_resolve(
        y: Any,
        method: TargetTransform,
        *,
        skew_threshold: float = 1.0,
    ) -> TargetTransform:
        # Deliberate leak: append the hold-out target to the decision sample.
        if method is TargetTransform.auto:
            y = pd.concat([pd.Series(y), _LAST_HOLDOUT["target"]])
        return real_resolve(y, method, skew_threshold=skew_threshold)

    monkeypatch.setattr(data_prep, "resolve_target_transform", leaky_resolve)

    poisoned = _poison_target(df, labels, 1e6)
    leaked = _target_transform_choice(poisoned, cfg)
    assert leaked is TargetTransform.log1p
    with pytest.raises(AssertionError):
        assert leaked == clean


def test_auto_target_transform_choice_without_holdout() -> None:
    """Without a hold-out the ``auto`` placeholder stays for the fold-local path."""
    df = _regression_df(n_rows=60)
    cfg = Config.model_validate(
        _base_config(target_transform="auto", holdout_fraction=None)
    )
    assert _target_transform_choice(df, cfg) is TargetTransform.auto


def test_auto_target_transform_choice_uniform_holdout() -> None:
    """A constant hold-out target does not change the resolved method."""
    df = _regression_df(n_rows=60)
    df["target"] = df["target"] + 10.0
    cfg = Config.model_validate(
        _base_config(target_transform="auto", holdout_fraction=0.25)
    )
    labels = _holdout_labels(df, cfg)
    expected = _target_transform_choice(df, cfg)
    degenerate = _poison_target(df, labels, 10.0)
    assert _target_transform_choice(degenerate, cfg) is expected
