"""Fold-safety of oversampling: the sampler must see only the fold train rows.

Oversampling is a data-driven transformation of the training part of a fold.
If the sampler were fitted on the fold's train *and* validation rows, synthetic
rows would be generated from (and could duplicate) validation observations —
the fold's estimate would no longer be honest.

The engine assembles the ``DataOversampler`` step inside the trial pipeline
(``hpo.trial_pipeline``) and inside the final ``ModelTrainer`` pipeline
(``trainer_data``). The tests reuse the shared spy infrastructure
(``tests/honesty_spies.py``): ``install_oversampler_spy`` patches both seams
and ``recorded_calls`` returns the original row labels every ``fit_resample``
saw. The fold-train rows are recomputed independently from
``validation.iter_splits`` with the same seed.

Observable behaviour only: the recorded row labels (row identity by ``y``) and
the number of rows. No private engine structure is inspected.

The final refit on the full data (``ModelTrainer.fit`` / the HPO best-model
refit) legitimately sees every row — this documented exception is pinned by
``test_final_refit_sampler_sees_all_rows``.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest

from configurable_automl_engine.hpo import evaluation
from configurable_automl_engine.oversampling import DataOversampler
from configurable_automl_engine.tuner import optimize
from configurable_automl_engine.validation import iter_splits
from tests.honesty_spies import (
    OversamplerSpy,
    clear_recording,
    install_oversampler_spy,
    recorded_calls,
    start_recording,
)
from tests.hpo_spec_factory import make_hpo_request

# ──────────────────────────────────────────────────────────────────────────────
#  Fixtures and helpers
# ──────────────────────────────────────────────────────────────────────────────


@pytest.fixture
def spy_run(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Install the shared oversampler spy on both seams; yield the run id."""
    run_id = start_recording()
    install_oversampler_spy(monkeypatch, run_id)
    try:
        yield run_id
    finally:
        clear_recording(run_id)


def _regression_frame(
    n: int = 60, *, unique_target: bool = True, seed: int = 0
) -> tuple[pd.DataFrame, pd.Series]:
    """A small numeric regression dataset.

    Args:
        n: The number of rows.
        unique_target: When True, the target values are pairwise distinct so
            a row can be identified by its ``y`` alone.
        seed: The feature-generation seed.

    Returns:
        tuple[pd.DataFrame, pd.Series]: The features ``X`` and the target ``y``.
    """
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {"a": rng.normal(size=n), "b": rng.normal(size=n)},
        index=range(n),
    )
    if unique_target:
        y = pd.Series(np.arange(n, dtype=float), index=X.index, name="t")
    else:
        y = pd.Series(X["a"] * 2.0 + rng.normal(size=n), index=X.index, name="t")
    return X, y


def _fold_labels(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    method: str = "k_fold",
    n_folds: int = 3,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """The train and validation row labels of the run's folds, recomputed."""
    train_labels: list[tuple[int, ...]] = []
    val_labels: list[tuple[int, ...]] = []
    for X_tr, X_te, _y_tr, _y_te, _idx in iter_splits(
        X,
        y,
        method=method,
        n_folds=n_folds,
        test_size=test_size,
        random_state=random_state,
        include_indices=True,
    ):
        train_labels.append(tuple(int(v) for v in X_tr.index.tolist()))
        val_labels.append(tuple(int(v) for v in X_te.index.tolist()))
    return train_labels, val_labels


def _oversampler_records(run_id: str) -> list[Any]:
    """The ``fit_resample`` records produced by the oversampler spy."""
    return [
        record
        for record in recorded_calls(run_id)
        if record.spy == "oversampler" and record.op == "fit_resample"
    ]


def _inputs_are_fold_train(
    records: list[Any], fold_train: list[tuple[int, ...]]
) -> bool:
    """Whether every recorded sampler input equals one fold's train rows."""
    for record in records:
        if record.indices is None:
            return False
        labels = tuple(int(v) for v in record.indices)
        if not any(
            record.n_rows == len(fold) and set(labels) == set(fold)
            for fold in fold_train
        ):
            return False
    return bool(records)


def _run_optimize(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_folds: int = 3,
    n_trials: int = 1,
    multiplier: float = 1.5,
    algorithm: str = "random",
    fit_best_model: bool = False,
    validation_strategy: str = "k_fold",
    test_size: float = 0.2,
) -> None:
    """Run the HPO phase with oversampling enabled on the trial seam."""
    request = make_hpo_request(
        "ridge",
        validation_strategy=validation_strategy,
        n_folds=n_folds,
        train_test_split_test_size=test_size,
        n_trials=n_trials,
        random_state=42,
        data_oversampling=True,
        data_oversampling_multiplier=multiplier,
        data_oversampling_algorithm=algorithm,
        fit_best_model=fit_best_model,
    )
    optimize("ridge", X, y, request)


# ──────────────────────────────────────────────────────────────────────────────
#  G2 — the sampler sees only the fold train rows
# ──────────────────────────────────────────────────────────────────────────────


def test_fold_sampler_sees_only_fold_train_rows(spy_run: str) -> None:
    """Every ``fit_resample`` receives exactly one fold's train rows.

    The folds are rebuilt independently with the same seed; the recorded row
    labels must equal a fold's train labels and the row count must equal
    ``len(fold_train)``.
    """
    X, y = _regression_frame(n=60)
    _run_optimize(X, y, n_folds=3, n_trials=1)

    records = _oversampler_records(spy_run)
    fold_train, _fold_val = _fold_labels(X, y, n_folds=3)
    assert len(records) == len(fold_train)
    assert _inputs_are_fold_train(records, fold_train)


@pytest.mark.parametrize("multiplier", [1.0, 1.5])
def test_fold_sampler_respects_multiplier_boundaries(
    spy_run: str, multiplier: float
) -> None:
    """``multiplier=1.0`` (no-op) and ``multiplier>1`` both stay fold-local."""
    X, y = _regression_frame(n=60)
    _run_optimize(X, y, n_folds=3, n_trials=1, multiplier=multiplier)

    records = _oversampler_records(spy_run)
    fold_train, _fold_val = _fold_labels(X, y, n_folds=3)
    assert _inputs_are_fold_train(records, fold_train)


def test_engine_single_row_validation_fold_keeps_sampler_on_train(spy_run: str) -> None:
    """A fold with a single validation row is still fold-local at the engine seam.

    The engine's ``train_test_split`` strategy is run with a fraction that
    reserves exactly one row, and the sampler spy must see the remaining train
    rows only (disjoint from the single validation row).
    """
    X, y = _regression_frame(n=8, unique_target=True)
    _run_optimize(
        X, y, n_trials=1, validation_strategy="train_test_split", test_size=0.125
    )

    records = _oversampler_records(spy_run)
    fold_train, fold_val = _fold_labels(
        X, y, method="train_test_split", test_size=0.125
    )
    assert len(records) == 1
    assert len(fold_val[0]) == 1
    assert set(records[0].indices or ()) == set(fold_train[0])
    assert set(records[0].indices or ()).isdisjoint(set(fold_val[0]))


def test_sampler_balance_true_output_stays_within_train() -> None:
    """A sampler-level check: ``balance=True`` keeps the output on train rows.

    ``balance`` is not exposed through the engine request, so this drives the
    sampler directly on a fold split recomputed with the engine seed. The
    produced target must stay within the fold-train target.
    """
    X, y = _regression_frame(n=8, unique_target=True)
    for X_tr, _X_te, y_tr, y_te, _idx in iter_splits(
        X,
        y,
        method="loo",
        random_state=42,
        include_indices=True,
    ):
        assert len(y_te) == 1
        sampler = DataOversampler(
            algorithm="random", multiplier=1.5, balance=True, random_state=42
        )
        _X_res, y_res = sampler.fit_resample(X_tr, y_tr)
        assert set(np.asarray(y_res).reshape(-1)).issubset(set(np.asarray(y_tr)))


def test_final_refit_sampler_sees_all_rows(spy_run: str) -> None:
    """The documented exception: the final refit sees every row.

    The HPO best-model refit (``fit_best_model=True``) is trained on the full
    data, so exactly one recorded ``fit_resample`` call has the full row count;
    every other call is a fold-train fit.
    """
    X, y = _regression_frame(n=60)
    _run_optimize(X, y, n_folds=3, n_trials=1, fit_best_model=True)

    records = _oversampler_records(spy_run)
    fold_train, _fold_val = _fold_labels(X, y, n_folds=3)
    full_fits = [r for r in records if r.n_rows == len(y)]
    assert len(full_fits) == 1
    assert set(full_fits[0].indices or ()) == {int(v) for v in y.index}
    fold_fits = [r for r in records if r.n_rows != len(y)]
    assert _inputs_are_fold_train(fold_fits, fold_train)


# ──────────────────────────────────────────────────────────────────────────────
#  Output check: the resampled rows never duplicate a validation row
# ──────────────────────────────────────────────────────────────────────────────

#: The shared ``OversamplerSpy`` records only the rows the sampler *sees*, not
#: the rows it *produces*. The duplication invariant needs the produced target,
#: so a thin subclass reusing the shared spy records ``fit_resample``'s output
#: as well.
_RESAMPLED_OUTPUTS: list[np.ndarray] = []


class _OutputOversampler(OversamplerSpy):
    """The shared oversampler spy plus a recording of the produced target."""

    def fit_resample(self, X: Any, y: Any = None, **params: Any) -> Any:
        """Record the produced target and delegate to the shared spy."""
        result = super().fit_resample(X, y, **params)
        _RESAMPLED_OUTPUTS.append(np.asarray(result[1], dtype=float).reshape(-1))
        return result


def _install_output_oversampler_spy(
    monkeypatch: pytest.MonkeyPatch, run_id: str
) -> None:
    """Patch the trial-pipeline sampler seam with the output-recording spy."""
    from configurable_automl_engine.hpo import trial_pipeline

    original = trial_pipeline.DataOversampler

    def factory(*args: Any, **kwargs: Any) -> _OutputOversampler:
        return _OutputOversampler(inner=original(*args, **kwargs), run_id=run_id)

    _RESAMPLED_OUTPUTS.clear()
    monkeypatch.setattr(trial_pipeline, "DataOversampler", factory)


def test_oversampling_does_not_duplicate_validation_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The resampled output never contains a validation row.

    With a unique target the validation rows are identifiable by ``y`` alone.
    The random sampler reproduces original rows, so its output target must be
    a subset of the fold-train target and disjoint from the fold-validation
    target.
    """
    X, y = _regression_frame(n=60, unique_target=True)
    run_id = start_recording()
    try:
        _install_output_oversampler_spy(monkeypatch, run_id)
        _run_optimize(X, y, n_folds=3, n_trials=1, algorithm="random")
        records = _oversampler_records(run_id)
        fold_train, fold_val = _fold_labels(X, y, n_folds=3)

        assert _RESAMPLED_OUTPUTS
        for record, produced in zip(records, _RESAMPLED_OUTPUTS, strict=True):
            labels = tuple(int(v) for v in record.indices or ())
            match = next(
                (
                    (train, val)
                    for train, val in zip(fold_train, fold_val, strict=True)
                    if set(labels) == set(train)
                ),
                None,
            )
            assert match is not None
            train, val = match
            assert set(produced).issubset(set(y.loc[list(train)]))
            assert set(produced).isdisjoint(set(y.loc[list(val)]))
    finally:
        clear_recording(run_id)


# ──────────────────────────────────────────────────────────────────────────────
#  Negative control: a point leak through the split seam is detected
# ──────────────────────────────────────────────────────────────────────────────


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


def test_fold_sampler_negative_control_detects_leak(
    spy_run: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A leak that fits the sampler on train ∪ validation is detected.

    The negative control injects a point leak through the public split seam
    (``hpo.evaluation.iter_splits``): the train part becomes the full data, so
    the sampler sees validation rows as well. The fold-locality detector used
    by the positive test must then report the violation.
    """
    X, y = _regression_frame(n=60)
    monkeypatch.setattr(
        evaluation, "iter_splits", _leaky_iter_splits(evaluation.iter_splits)
    )
    _run_optimize(X, y, n_folds=3, n_trials=1)

    records = _oversampler_records(spy_run)
    fold_train, _fold_val = _fold_labels(X, y, n_folds=3)
    # The leak makes the sampler see every row: the invariant no longer holds.
    assert not _inputs_are_fold_train(records, fold_train)
    assert any(record.n_rows == len(y) for record in records)


__all__ = [
    "test_engine_single_row_validation_fold_keeps_sampler_on_train",
    "test_final_refit_sampler_sees_all_rows",
    "test_fold_sampler_negative_control_detects_leak",
    "test_fold_sampler_respects_multiplier_boundaries",
    "test_fold_sampler_sees_only_fold_train_rows",
    "test_oversampling_does_not_duplicate_validation_rows",
    "test_sampler_balance_true_output_stays_within_train",
]
