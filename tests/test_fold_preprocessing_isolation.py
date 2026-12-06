"""Fold isolation of preprocessing statistics and feature selection (G3).

Every data-driven decision taken before the external estimate — imputation
statistics, scaling statistics, winsorization bounds, the feature-selection
mask — must be computed from the fold's train rows only. This suite uses the
**leak-poisoning** pattern (pattern 3 of the metric-honesty skill): the
validation rows are replaced with an extreme value (``1e6``); if the decision
were computed on train ∪ validation, the fitted statistics would change.

The engine builds the preprocessor through ``hpo.trial_pipeline`` and the
feature selector through ``hpo.trial_pipeline._fs_transformer_factory``. The
tests reuse the shared spy infrastructure (``tests/honesty_spies.py``): the
preprocessor spy records the original row labels every ``fit``/``fit_transform``
sees, and the shared ``fingerprint_preprocessor`` hashes a fitted transformer's
statistics. Two thin local extensions cover scenarios the shared infrastructure
does not:

* the shared fingerprint hashes only the *top-level* transformers of a
  ``ColumnTransformer``; the numerical block is a nested ``Pipeline``, so a
  recursive wrapper applies the shared fingerprint to every leaf step;
* the shared spy does not capture the produced transform output, so a subclass
  additionally records the transform of a fixed clean probe (the model's input
  — with identical fitted statistics and an identical model, the predictions
  are identical too).

Feature selection has no shared spy (only the preprocessor/model/oversampler
seams are covered), so a small local ``FeatureSelector`` subclass records the
public ``support_`` mask and the fitted row count.

The validation strategy is ``train_test_split`` with a fixed seed so there is
a single, stable train/validation partition: poisoning the validation rows
leaves the train rows (and therefore every honest decision) unchanged.
"""

from __future__ import annotations

import hashlib
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from configurable_automl_engine.feature_selection import (
    FeatureSelectionCfg,
    FeatureSelector,
)
from configurable_automl_engine.hpo import evaluation, trial_pipeline
from configurable_automl_engine.tuner import optimize
from configurable_automl_engine.validation import iter_splits
from tests.honesty_spies import (
    PreprocessorSpy,
    clear_recording,
    fingerprint_preprocessor,
    recorded_calls,
    start_recording,
)
from tests.hpo_spec_factory import make_hpo_request

# ──────────────────────────────────────────────────────────────────────────────
#  Fingerprint of nested pipelines
# ──────────────────────────────────────────────────────────────────────────────


def _nested_fingerprint(preprocessor: Any) -> str:
    """A sensitive fingerprint of a preprocessor with nested pipelines.

    The shared ``fingerprint_preprocessor`` hashes a transformer's own
    attributes but not the fitted statistics of the steps of a nested
    ``Pipeline`` (its ``steps`` are hashed by object identity). This wrapper
    recurses through every nested ``Pipeline``/``ColumnTransformer`` and
    applies the shared fingerprint to the leaf steps only, so a change in the
    fitted winsorizer/imputer/scaler statistics changes the digest. Composite
    transformers are never hashed themselves: their ``transformers_`` list
    embeds the column selectors, whose default ``repr`` carries a memory
    address and is not run-stable.
    """
    parts: list[str] = []
    _collect_leaf_fingerprints(preprocessor, parts)
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _collect_leaf_fingerprints(transformer: Any, parts: list[str]) -> None:
    """Recursively append the shared fingerprint of every leaf transformer."""
    if isinstance(transformer, Pipeline):
        for _step_name, step in transformer.steps:
            _collect_leaf_fingerprints(step, parts)
        return
    nested = getattr(transformer, "transformers_", None)
    if nested:
        for _name, sub_transformer, _cols in nested:
            _collect_leaf_fingerprints(sub_transformer, parts)
        return
    parts.append(fingerprint_preprocessor(transformer))


# ──────────────────────────────────────────────────────────────────────────────
#  Preprocessor spy: shared row recording + local capture
# ──────────────────────────────────────────────────────────────────────────────

#: Per-fit captures (fingerprint + probe) of the local subclass below.
_PREPROCESSOR_CAPTURES: list[dict[str, Any]] = []


class _CapturingPreprocessorSpy(PreprocessorSpy):
    """The shared preprocessor spy plus a per-fit fingerprint/probe capture."""

    _captures: ClassVar[list[dict[str, Any]]] = _PREPROCESSOR_CAPTURES
    _probe: ClassVar[pd.DataFrame | None] = None

    def fit(self, X: Any, y: Any = None, **params: Any) -> _CapturingPreprocessorSpy:
        """Fit (recording the rows via the shared spy) and capture the state."""
        result = super().fit(X, y, **params)
        self._capture()
        return result

    def fit_transform(self, X: Any, y: Any = None, **params: Any) -> Any:
        """Fit/transform (recording the rows) and capture the fitted state."""
        result = super().fit_transform(X, y, **params)
        self._capture()
        return result

    def _capture(self) -> None:
        capture: dict[str, Any] = {"fingerprint": _nested_fingerprint(self.inner)}
        features = getattr(self.inner, "feature_names_in_", None)
        if features is not None:
            capture["features"] = [str(v) for v in features]
        probe = type(self)._probe
        if probe is not None:
            capture["probe"] = np.asarray(self.inner.transform(probe), dtype=float)
        type(self)._captures.append(capture)


def _install_preprocessor_spy(
    monkeypatch: pytest.MonkeyPatch, run_id: str, probe: pd.DataFrame
) -> None:
    """Patch the trial-pipeline preprocessor seam with the capturing spy."""
    original = trial_pipeline.build_preprocessor
    _CapturingPreprocessorSpy._probe = probe
    _CapturingPreprocessorSpy._captures.clear()

    def factory(*args: Any, **kwargs: Any) -> _CapturingPreprocessorSpy | None:
        inner = original(*args, **kwargs)
        if inner is None:
            return None
        return _CapturingPreprocessorSpy(inner=inner, run_id=run_id)

    monkeypatch.setattr(trial_pipeline, "build_preprocessor", factory)


# ──────────────────────────────────────────────────────────────────────────────
#  Feature-selection spy (no shared equivalent)
# ──────────────────────────────────────────────────────────────────────────────

_SELECTOR_RECORDS: list[dict[str, Any]] = []


class _SelectorSpy(FeatureSelector):
    """A ``FeatureSelector`` recording the fitted mask and the fit row count."""

    _records: ClassVar[list[dict[str, Any]]] = _SELECTOR_RECORDS

    def fit(self, X: Any, y: Any = None) -> _SelectorSpy:
        """Fit the selector and record ``support_`` and the input row count."""
        super().fit(X, y)
        self._records.append(
            {
                "n_rows": int(np.asarray(X).shape[0]),
                "support": np.asarray(self.support_, dtype=bool).copy(),
            }
        )
        return self


def _install_selector_spy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch the feature-selector seam with the recording subclass."""
    _SELECTOR_RECORDS.clear()
    monkeypatch.setattr(trial_pipeline, "FeatureSelector", _SelectorSpy)


# ──────────────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _regression_frame(
    n: int = 50,
    *,
    seed: int = 1,
    with_nan: bool = False,
    constant_column: bool = False,
) -> pd.DataFrame:
    """A small numeric dataset with a target column ``t``.

    Args:
        n: The number of rows.
        seed: The generation seed.
        with_nan: When True, sprinkle missing values into the features.
        constant_column: When True, add a constant feature ``const``.

    Returns:
        pd.DataFrame: The features plus the ``t`` target column.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "a": rng.normal(size=n),
            "b": rng.normal(size=n),
            "c": rng.normal(size=n) * 0.5,
        },
        index=range(n),
    )
    if constant_column:
        df["const"] = 7.0
    df["t"] = df["a"] * 2.0 - df["b"] + rng.normal(size=n)
    if with_nan:
        df.loc[df.index[: max(1, n // 10)], "a"] = np.nan
        df.loc[df.index[-max(1, n // 10) :], "b"] = np.nan
    return df


def _validation_indices(df: pd.DataFrame, *, test_size: float = 0.3) -> list[int]:
    """The validation row labels of the fixed ``train_test_split`` partition."""
    X = df.drop(columns="t")
    y = df["t"]
    for _X_tr, X_te, _y_tr, _y_te, _idx in iter_splits(
        X,
        y,
        method="train_test_split",
        test_size=test_size,
        random_state=42,
        include_indices=True,
    ):
        return list(X_te.index)
    raise AssertionError("iter_splits yielded no split")


def _poison(df: pd.DataFrame, indices: list[int]) -> pd.DataFrame:
    """Return a copy with the feature values of ``indices`` set to ``1e6``."""
    poisoned = df.copy()
    feature_cols = [c for c in poisoned.columns if c != "t"]
    poisoned.loc[indices, feature_cols] = 1e6
    return poisoned


def _poison_columns(
    df: pd.DataFrame, indices: list[int], columns: list[str]
) -> pd.DataFrame:
    """Return a copy with only ``columns`` of ``indices`` set to ``1e6``."""
    poisoned = df.copy()
    poisoned.loc[indices, columns] = 1e6
    return poisoned


def _run_train_test_split(
    df: pd.DataFrame,
    *,
    preprocessing_override: dict[str, Any] | None = None,
    feature_selection: FeatureSelectionCfg | None = None,
    test_size: float = 0.3,
) -> None:
    """Run one HPO phase with the ``train_test_split`` validation strategy."""
    X = df.drop(columns="t")
    y = df["t"]
    request = make_hpo_request(
        "ridge",
        validation_strategy="train_test_split",
        train_test_split_test_size=test_size,
        n_trials=1,
        random_state=42,
        fit_best_model=False,
        preprocessing_override=preprocessing_override,
        feature_selection_cfg=feature_selection,
    )
    optimize("ridge", X, y, request)


def _capture_run(
    df: pd.DataFrame,
    *,
    run_id: str | None = None,
    preprocessing_override: dict[str, Any] | None = None,
    feature_selection: FeatureSelectionCfg | None = None,
    test_size: float = 0.3,
) -> tuple[list[Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one phase and return (fit records, preprocessor captures, selectors)."""
    before = len(recorded_calls(run_id)) if run_id is not None else 0
    _CapturingPreprocessorSpy._captures.clear()
    _SELECTOR_RECORDS.clear()
    _run_train_test_split(
        df,
        preprocessing_override=preprocessing_override,
        feature_selection=feature_selection,
        test_size=test_size,
    )
    new_records = recorded_calls(run_id)[before:] if run_id is not None else ()
    fit_records = [
        record
        for record in new_records
        if record.spy == "preprocessor" and record.op in ("fit", "fit_transform")
    ]
    return (
        fit_records,
        list(_CapturingPreprocessorSpy._captures),
        list(_SELECTOR_RECORDS),
    )


def _leaky_iter_splits(original: Any) -> Any:
    """Wrap ``iter_splits`` so the train part becomes train ∪ validation."""

    def leaky(X: Any, y: Any = None, **kwargs: Any) -> Any:
        for split in original(X, y, **kwargs):
            if len(split) == 5:
                _X_tr, X_te, _y_tr, y_te, idx = split
                yield X, X_te, y, y_te, idx
            else:
                _X_tr, X_te, _y_tr, y_te = split
                yield X, X_te, y, y_te

    return leaky


# ──────────────────────────────────────────────────────────────────────────────
#  G3 — imputer / scaler / winsorizer statistics are fold-local
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("imputation", "scaling", "outliers"),
    [
        ("mean", "standard", "quantile"),
        ("median", "standard", "quantile"),
        ("mean", "robust", "iqr"),
        ("median", "robust", "iqr"),
        ("mean", "quantile", "quantile"),
        ("median", "quantile", "iqr"),
    ],
)
def test_imputer_scaler_winsorizer_ignore_poisoned_validation(
    monkeypatch: pytest.MonkeyPatch,
    imputation: str,
    scaling: str,
    outliers: str,
) -> None:
    """Fitted statistics and probe transform are invariant to poisoned validation.

    The imputer, scaler and winsorizer are fitted on the fold's train rows only;
    replacing the validation rows with ``1e6`` must not change the fitted
    statistics (fingerprint), the rows seen in ``fit``, or the transform of a
    fixed clean probe (the model's input — with an identical model this makes
    the predictions identical too).
    """
    df = _regression_frame(n=50, with_nan=True)
    probe = df.drop(columns="t").iloc[:5].copy()
    val_idx = _validation_indices(df)
    override = {
        "imputation_strategy": imputation,
        "scaling": scaling,
        "outliers": outliers,
    }
    run_id = start_recording()
    try:
        _install_preprocessor_spy(monkeypatch, run_id, probe)
        clean_rows, clean_captures, _ = _capture_run(
            df, run_id=run_id, preprocessing_override=override
        )
        poison_rows, poison_captures, _ = _capture_run(
            _poison(df, val_idx), run_id=run_id, preprocessing_override=override
        )

        assert len(clean_rows) == 1 and len(poison_rows) == 1
        train_idx = {i for i in df.index if i not in set(val_idx)}
        assert set(clean_rows[0].indices or ()) == train_idx
        assert clean_captures[0]["fingerprint"] == poison_captures[0]["fingerprint"]
        np.testing.assert_array_equal(
            clean_captures[0]["probe"], poison_captures[0]["probe"]
        )
    finally:
        clear_recording(run_id)


def test_outlier_preset_fitted_bounds_ignore_poisoned_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The winsorizer preset bounds are fitted on the fold train rows only."""
    df = _regression_frame(n=50)
    probe = df.drop(columns="t").iloc[:5].copy()
    val_idx = _validation_indices(df)
    run_id = start_recording()
    try:
        _install_preprocessor_spy(monkeypatch, run_id, probe)
        for method in ("quantile", "iqr"):
            override = {"outliers": method, "scaling": "none"}
            _, clean_captures, _ = _capture_run(
                df, run_id=run_id, preprocessing_override=override
            )
            _, poison_captures, _ = _capture_run(
                _poison(df, val_idx), run_id=run_id, preprocessing_override=override
            )
            assert clean_captures[0]["fingerprint"] == poison_captures[0]["fingerprint"]
    finally:
        clear_recording(run_id)


def test_single_row_validation_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partition with a single validation row still keeps statistics fold-local."""
    df = _regression_frame(n=50, with_nan=True)
    probe = df.drop(columns="t").iloc[:5].copy()
    val_idx = _validation_indices(df, test_size=0.02)
    assert len(val_idx) == 1
    override = {"imputation_strategy": "median", "scaling": "robust"}
    run_id = start_recording()
    try:
        _install_preprocessor_spy(monkeypatch, run_id, probe)
        _, clean_captures, _ = _capture_run(
            df, run_id=run_id, preprocessing_override=override, test_size=0.02
        )
        _, poison_captures, _ = _capture_run(
            _poison(df, val_idx),
            run_id=run_id,
            preprocessing_override=override,
            test_size=0.02,
        )
        assert clean_captures[0]["fingerprint"] == poison_captures[0]["fingerprint"]
    finally:
        clear_recording(run_id)


# ──────────────────────────────────────────────────────────────────────────────
#  G3 — the feature-selection mask is fold-local
# ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "method", ["variance", "importance", "percentile", "mutual_info"]
)
def test_feature_selection_mask_ignores_poisoned_validation(
    monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """``support_`` is invariant to poisoned validation for every method.

    The selector sits after the preprocessor and receives the fold's train rows
    only; its mask (and the number of rows it was fitted on) must not change
    when the validation rows are poisoned.
    """
    df = _regression_frame(n=60)
    val_idx = _validation_indices(df)
    fs_cfg = FeatureSelectionCfg(
        mode="always", method=method, percentile=40, min_features=1, n_estimators=10
    )
    _install_selector_spy(monkeypatch)
    _, _, clean = _capture_run(df, feature_selection=fs_cfg)
    _, _, poisoned = _capture_run(_poison(df, val_idx), feature_selection=fs_cfg)

    assert len(clean) == 1 and len(poisoned) == 1
    n_train = len(df) - len(val_idx)
    assert clean[0]["n_rows"] == n_train
    np.testing.assert_array_equal(clean[0]["support"], poisoned[0]["support"])


def test_feature_selection_min_features_guard_stays_fold_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``min_features`` guard activates on train and stays invariant."""
    df = _regression_frame(n=60)
    val_idx = _validation_indices(df)
    fs_cfg = FeatureSelectionCfg(
        mode="always", method="percentile", percentile=10, min_features=2
    )
    _install_selector_spy(monkeypatch)
    _, _, clean = _capture_run(df, feature_selection=fs_cfg)
    _, _, poisoned = _capture_run(_poison(df, val_idx), feature_selection=fs_cfg)

    assert int(clean[0]["support"].sum()) >= 2
    np.testing.assert_array_equal(clean[0]["support"], poisoned[0]["support"])


def test_pre_fold_constant_column_drop_keeps_mask_invariant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A constant column is dropped before the fold; the mask stays invariant.

    ``plan_preprocessing`` runs ``_clean_uninformative_features`` on the full
    frame and removes strictly constant columns before any fold, so the
    selector never receives ``const``. The test asserts the column set the
    preprocessor was fitted on (``const`` absent) and that the mask is
    invariant to poisoned validation.
    """
    df = _regression_frame(n=60, with_nan=True, constant_column=True)
    probe = df.drop(columns="t").iloc[:5].copy()
    val_idx = _validation_indices(df)
    fs_cfg = FeatureSelectionCfg(
        mode="always", method="variance", variance_threshold=0.0, min_features=1
    )
    run_id = start_recording()
    _install_preprocessor_spy(monkeypatch, run_id, probe)
    _install_selector_spy(monkeypatch)
    try:
        _, clean_captures, clean = _capture_run(
            df, run_id=run_id, feature_selection=fs_cfg
        )
        _, _, poisoned = _capture_run(
            _poison_columns(df, val_idx, ["a", "b", "c"]),
            run_id=run_id,
            feature_selection=fs_cfg,
        )

        # The constant column is dropped before the fold: the selector never
        # sees it, and the mask is invariant to poisoned validation.
        assert "const" not in clean_captures[0]["features"]
        np.testing.assert_array_equal(clean[0]["support"], poisoned[0]["support"])
    finally:
        clear_recording(run_id)


# ──────────────────────────────────────────────────────────────────────────────
#  Negative controls: a point leak through the split seam is detected
# ──────────────────────────────────────────────────────────────────────────────


def test_preprocessing_negative_control_detects_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fitting the preprocessor on train ∪ validation changes the fingerprint."""
    df = _regression_frame(n=50, with_nan=True)
    probe = df.drop(columns="t").iloc[:5].copy()
    val_idx = _validation_indices(df)
    override = {"imputation_strategy": "median", "scaling": "robust"}
    run_id = start_recording()
    try:
        _install_preprocessor_spy(monkeypatch, run_id, probe)
        monkeypatch.setattr(
            evaluation, "iter_splits", _leaky_iter_splits(evaluation.iter_splits)
        )
        clean_rows, clean_captures, _ = _capture_run(
            df, run_id=run_id, preprocessing_override=override
        )
        _, poison_captures, _ = _capture_run(
            _poison(df, val_idx), run_id=run_id, preprocessing_override=override
        )

        # The leak lets the poisoned validation rows into the fit: the detector
        # fires on the fitted rows and on the fitted statistics.
        assert set(clean_rows[0].indices or ()) == set(df.index)
        assert clean_captures[0]["fingerprint"] != poison_captures[0]["fingerprint"]
    finally:
        clear_recording(run_id)


def test_feature_selection_negative_control_detects_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fitting the selector on train ∪ validation is detected by the row count."""
    df = _regression_frame(n=60)
    val_idx = _validation_indices(df)
    fs_cfg = FeatureSelectionCfg(mode="always", method="percentile", percentile=40)
    _install_selector_spy(monkeypatch)
    monkeypatch.setattr(
        evaluation, "iter_splits", _leaky_iter_splits(evaluation.iter_splits)
    )
    _, _, clean = _capture_run(df, feature_selection=fs_cfg)
    _, _, poisoned = _capture_run(_poison(df, val_idx), feature_selection=fs_cfg)

    # The leak feeds the full matrix to the selector: the detector fires.
    assert clean[0]["n_rows"] == len(df)
    assert poisoned[0]["n_rows"] == len(df)


__all__ = [
    "test_feature_selection_mask_ignores_poisoned_validation",
    "test_feature_selection_min_features_guard_stays_fold_local",
    "test_feature_selection_negative_control_detects_leak",
    "test_imputer_scaler_winsorizer_ignore_poisoned_validation",
    "test_outlier_preset_fitted_bounds_ignore_poisoned_validation",
    "test_pre_fold_constant_column_drop_keeps_mask_invariant",
    "test_preprocessing_negative_control_detects_leak",
    "test_single_row_validation_is_ignored",
]
