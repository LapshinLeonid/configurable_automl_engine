"""Shared spy infrastructure for the metric-honesty (leak) regression tests.

The honesty invariants (see ``skills/metric-honesty-invariants/SKILL.md``) are
about *which rows a component is allowed to see*. A score can be formally
correct, tests green and lint clean, and the estimate still be wrong because a
``fit``/``transform``/``predict`` call touched rows it must never touch
(hold-out rows, validation rows of a fold, ...). Reading the diff cannot
reliably catch this, so the tests observe the *public seams* the engine uses to
assemble its components and record the **row indices** every call sees.

The infrastructure deliberately depends only on the public seams and the
observable fitted outputs — never on private structures:

* ``build_preprocessor`` (imported by ``hpo.trial_pipeline`` and
  ``trainer_data``) — the preprocessor seam;
* ``create_model`` (imported by ``hpo.runner`` and ``trainer``) — the model
  seam;
* ``DataOversampler`` (imported by ``hpo.trial_pipeline`` and
  ``trainer_data``) — the sampler seam.

The spies are sklearn-compatible estimators (``clone``/``get_params`` work), so
they survive the ``clone(preprocessor)``/``clone(base_model)`` calls the
trainer makes per fold. Records go to a module-level registry keyed by a run id
stored on the spy as a plain string — cloning deep-copies the string but keeps
pointing at the same registry, so every clone of a spy reports into the same
run.

The ``stage`` of every record is the name pushed by ``install_stage_markers``:
``engine`` by default (HPO phases, select steps, finalist training, Sanity
Gate) and ``artifact`` for the whole ``persist_artifact`` step (the final refit
on all rows plus the honest hold-out score). This lets a test scope an
assertion to the stage under test and name the documented exception instead of
weakening the assertion.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

# ──────────────────────────────────────────────────────────────────────────────
#  Record registry
# ──────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class CallRecord:
    """One observed call of a spy.

    Attributes:
        stage: The stage label active when the call happened (``engine`` for
            HPO/select/sanity-gate; ``artifact`` for the documented exception —
            the whole ``persist_artifact`` step).
        spy: Which spy produced the record (``preprocessor`` / ``model`` /
            ``oversampler``).
        op: The operation (``fit`` / ``transform`` / ``fit_transform`` /
            ``predict`` / ``fit_resample``).
        indices: The original row labels observed, or ``None`` when the input
            carries no pandas index (a numpy array / sparse matrix) and the
            original rows are therefore not observable at this seam.
        n_rows: The number of rows observed.
    """

    stage: str
    spy: str
    op: str
    indices: tuple[int, ...] | None
    n_rows: int


_RECORDS: dict[str, list[CallRecord]] = {}
_STAGE_STACK: list[str] = []


def start_recording() -> str:
    """Start a fresh recording and return its run id."""
    run_id = uuid.uuid4().hex
    _RECORDS[run_id] = []
    return run_id


def recorded_calls(run_id: str) -> tuple[CallRecord, ...]:
    """Return an immutable snapshot of the records of a run."""
    return tuple(_RECORDS.get(run_id, ()))


def clear_recording(run_id: str) -> None:
    """Drop the records of a run (keeps the registry bounded in long suites)."""
    _RECORDS.pop(run_id, None)


def _current_stage() -> str:
    """The innermost active stage label (``engine`` when none is pushed)."""
    return _STAGE_STACK[-1] if _STAGE_STACK else "engine"


class stage:
    """Context manager pushing a stage label onto the (single-thread) stack.

    The engine runs the HPO phases and the finalists of a select step
    sequentially for a single-algorithm run, so a plain module-level stack is
    sufficient and deterministic for the tests that use it.
    """

    def __init__(self, name: str) -> None:
        """Store the stage label to push."""
        self._name = name

    def __enter__(self) -> str:
        """Push the label and return it."""
        _STAGE_STACK.append(self._name)
        return self._name

    def __exit__(self, *exc: object) -> None:
        """Pop the label."""
        _STAGE_STACK.pop()


def _row_labels(obj: object) -> tuple[int, ...] | None:
    """The original row labels of ``obj`` or ``None`` when not observable.

    A pandas ``DataFrame``/``Series`` carries the original index labels (the
    engine never resets the index), so it is the authoritative source. A numpy
    array or sparse matrix carries no labels: returning positional indices
    would create false positives (position 0 may coincide with a hold-out
    label), so ``None`` is returned and the record is skipped by the hold-out
    checks.
    """
    index = getattr(obj, "index", None)
    if index is None:
        return None
    try:
        return tuple(int(v) for v in index.tolist())
    except (AttributeError, TypeError, ValueError):
        return None


def _record(run_id: str, spy: str, op: str, obj: object) -> None:
    """Append a record for one call of a spy."""
    _RECORDS.setdefault(run_id, []).append(
        CallRecord(
            stage=_current_stage(),
            spy=spy,
            op=op,
            indices=_row_labels(obj),
            n_rows=len(obj),
        )
    )


# ──────────────────────────────────────────────────────────────────────────────
#  Spies
# ──────────────────────────────────────────────────────────────────────────────


class PreprocessorSpy(BaseEstimator):
    """Transparent wrapper around a preprocessor recording the rows it sees.

    ``fit``/``transform``/``fit_transform`` receive pandas objects with the
    original index in the engine path, so the recorded labels are the original
    row labels. Every other attribute (``n_features_out_``,
    ``get_feature_names_out``, fitted transformer state, ...) is delegated to
    the wrapped preprocessor.
    """

    def __init__(self, inner: Any, run_id: str) -> None:
        """Wrap ``inner`` reporting into the run ``run_id``."""
        self.inner = inner
        self.run_id = run_id

    def fit(self, X: Any, y: Any = None, **params: Any) -> PreprocessorSpy:
        """Record the fitted rows and delegate."""
        _record(self.run_id, "preprocessor", "fit", X)
        self.inner.fit(X, y, **params)
        return self

    def transform(self, X: Any) -> Any:
        """Record the transformed rows and delegate."""
        _record(self.run_id, "preprocessor", "transform", X)
        return self.inner.transform(X)

    def fit_transform(self, X: Any, y: Any = None, **params: Any) -> Any:
        """Record the fitted rows and delegate (a single fit+transform call)."""
        _record(self.run_id, "preprocessor", "fit_transform", X)
        return self.inner.fit_transform(X, y, **params)

    def get_feature_names_out(self, *args: Any, **kwargs: Any) -> Any:
        """Delegate the output feature names."""
        return self.inner.get_feature_names_out(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else to the wrapped preprocessor."""
        if name in ("inner", "run_id"):
            raise AttributeError(name)
        return getattr(self.inner, name)


class ModelSpy(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """Transparent wrapper around a regressor recording the rows it sees.

    The final estimator of a pipeline receives the target ``y`` unchanged
    (sklearn/imblearn pipelines only transform ``X`` between steps), so a
    ``fit`` call records the original rows from ``y``'s index. ``predict``
    receives the preprocessed ``X`` (a numpy array in the engine path), where
    the original rows are not observable — such records carry ``indices=None``
    and are skipped by the hold-out checks (the preprocessor spy covers those
    rows). When the model is used directly with a pandas ``X`` (the focused
    Sanity Gate permutation test) the original labels are recorded.
    """

    _estimator_type = "regressor"

    def __init__(self, inner: Any, run_id: str) -> None:
        """Wrap ``inner`` reporting into the run ``run_id``."""
        self.inner = inner
        self.run_id = run_id

    def fit(self, X: Any, y: Any = None, **params: Any) -> ModelSpy:
        """Record the fitted rows (from ``y`` when labelled) and delegate."""
        _record(self.run_id, "model", "fit", y if _row_labels(y) is not None else X)
        self.inner.fit(X, y, **params)
        return self

    def predict(self, X: Any) -> Any:
        """Record the predicted rows and delegate."""
        _record(self.run_id, "model", "predict", X)
        return self.inner.predict(X)

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else to the wrapped regressor."""
        if name in ("inner", "run_id"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def __sklearn_tags__(self) -> Any:
        """Report the wrapped regressor's tags (pipeline compatibility)."""
        return self.inner.__sklearn_tags__()


class OversamplerSpy(BaseEstimator):
    """Transparent wrapper around ``DataOversampler`` recording its rows.

    ``fit_resample`` receives the fold's train rows (``X`` is preprocessed, so
    the original rows come from ``y``'s index), which is exactly the evidence
    the fold-safety tests need: synthetic rows must be generated only from
    the fold's train part, never from its validation rows.
    """

    def __init__(self, inner: Any, run_id: str) -> None:
        """Wrap ``inner`` reporting into the run ``run_id``."""
        self.inner = inner
        self.run_id = run_id

    def fit_resample(self, X: Any, y: Any = None, **params: Any) -> Any:
        """Record the resampled rows (from ``y``) and delegate."""
        _record(
            self.run_id,
            "oversampler",
            "fit_resample",
            y if _row_labels(y) is not None else X,
        )
        return self.inner.fit_resample(X, y, **params)

    def __getattr__(self, name: str) -> Any:
        """Delegate everything else to the wrapped sampler."""
        if name in ("inner", "run_id"):
            raise AttributeError(name)
        return getattr(self.inner, name)


# ──────────────────────────────────────────────────────────────────────────────
#  Monkeypatch installers (public seams)
# ──────────────────────────────────────────────────────────────────────────────


def install_preprocessor_spy(monkeypatch: Any, run_id: str) -> None:
    """Patch the two ``build_preprocessor`` seams with the preprocessor spy."""
    from configurable_automl_engine import trainer_data
    from configurable_automl_engine.hpo import trial_pipeline

    def _wrap(original: Any) -> Any:
        def factory(*args: Any, **kwargs: Any) -> Any:
            inner = original(*args, **kwargs)
            if inner is None:
                return None
            return PreprocessorSpy(inner=inner, run_id=run_id)

        return factory

    monkeypatch.setattr(
        trial_pipeline, "build_preprocessor", _wrap(trial_pipeline.build_preprocessor)
    )
    monkeypatch.setattr(
        trainer_data, "build_preprocessor", _wrap(trainer_data.build_preprocessor)
    )


def install_model_spy(monkeypatch: Any, run_id: str) -> None:
    """Patch the two ``create_model`` seams with the model spy."""
    from configurable_automl_engine import trainer
    from configurable_automl_engine.hpo import runner

    def _wrap(original: Any) -> Any:
        def factory(*args: Any, **kwargs: Any) -> Any:
            return ModelSpy(inner=original(*args, **kwargs), run_id=run_id)

        return factory

    monkeypatch.setattr(runner, "create_model", _wrap(runner.create_model))
    monkeypatch.setattr(trainer, "create_model", _wrap(trainer.create_model))


def install_oversampler_spy(monkeypatch: Any, run_id: str) -> None:
    """Patch the two ``DataOversampler`` seams with the oversampler spy."""
    from configurable_automl_engine import trainer_data
    from configurable_automl_engine.hpo import trial_pipeline

    def _wrap(original: Any) -> Any:
        def factory(*args: Any, **kwargs: Any) -> Any:
            return OversamplerSpy(inner=original(*args, **kwargs), run_id=run_id)

        return factory

    monkeypatch.setattr(
        trial_pipeline, "DataOversampler", _wrap(trial_pipeline.DataOversampler)
    )
    monkeypatch.setattr(
        trainer_data, "DataOversampler", _wrap(trainer_data.DataOversampler)
    )


def install_stage_markers(monkeypatch: Any, run_id: str) -> None:
    """Label the documented-exception stages of the pipeline.

    The whole artifact step (``component.persist_artifact`` — the public
    pipeline step that refits the winner on ALL rows and computes the honest
    hold-out score) is labelled ``artifact``. Those two behaviors are the
    documented exceptions: the final refit sees the hold-out by design, and the
    hold-out score *predicts* the reserved rows (its ``fit`` stays on the train
    part). The HPO phases, the select steps, the Sanity Gate finalists and the
    gate audit stay in the default ``engine`` stage. Marking the exception
    stage keeps the positive assertion scoped instead of weakening it.

    The marker patches the pipeline-step boundary (``persist_artifact``), not a
    private helper: the spy infrastructure must not depend on the private
    structure of the artifact module.
    """
    from configurable_automl_engine.training_engine import component

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with stage("artifact"):
            return original(*args, **kwargs)

    original = component.persist_artifact
    monkeypatch.setattr(component, "persist_artifact", wrapper)


# ──────────────────────────────────────────────────────────────────────────────
#  Utilities
# ──────────────────────────────────────────────────────────────────────────────


def resolve_holdout_indices(
    df: Any, cfg: Any, target: str = "target"
) -> frozenset[int]:
    """Recompute the outer hold-out row labels independently of ``prepare_dataset``.

    Reading the labels off ``PreparedData.holdout_X`` would make the leak test
    circular: a bug that hands the hold-out rows to HPO could also corrupt that
    container. Instead the split is reproduced from the RAW data with the same
    public rule and seed (``train_test_split`` with ``general.random_state``),
    so the labels are an independent reference. Row order and count are
    preserved by the input diagnostics (only columns are dropped), so the raw
    frame yields the same labels.

    Args:
        df: The raw input DataFrame (with the target column).
        cfg: The validated ``Config``.
        target: The target column name.

    Returns:
        The set of hold-out row labels (empty when no hold-out is reserved).
    """
    from sklearn.model_selection import train_test_split

    from configurable_automl_engine.common.validation_utils import prepare_X_y
    from configurable_automl_engine.training_engine.config.general import (
        AUTO_HOLDOUT_FRACTION,
        AUTO_HOLDOUT_MIN_ROWS,
    )

    X, y = prepare_X_y(df, target)
    configured = cfg.general.holdout_fraction
    if configured == "auto":
        fraction = AUTO_HOLDOUT_FRACTION if len(X) >= AUTO_HOLDOUT_MIN_ROWS else None
    else:
        fraction = configured
    if fraction is None:
        return frozenset()
    _, holdout_X, _, _ = train_test_split(
        X,
        y,
        test_size=fraction,
        shuffle=True,
        random_state=cfg.general.random_state,
    )
    return frozenset(int(v) for v in holdout_X.index.tolist())


def fold_iter(prepared: Any) -> Any:
    """Yield the ``(train_positions, val_positions)`` pairs of the run's splits.

    Uses the engine's public split factory with the resolved validation
    settings, so the folds are the ones the run actually used. The positional
    index pairs let a test map the fold design onto the original row labels
    (``prepared.X.index``).
    """
    from configurable_automl_engine.validation import iter_splits

    for split in iter_splits(
        prepared.X,
        prepared.y,
        method=prepared.resolved_validation,
        n_folds=prepared.resolved_n_folds,
        test_size=prepared.resolved_test_size,
        random_state=prepared.random_state,
        include_indices=True,
    ):
        _x_tr, _x_val, _y_tr, _y_val, val_idx = split
        all_positions = np.arange(len(prepared.X))
        train_positions = np.setdiff1d(all_positions, np.asarray(val_idx))
        yield train_positions, np.asarray(val_idx)


def _stable_value(value: Any) -> Any:
    """Convert a fitted attribute into a hashable, deterministic value."""
    if isinstance(value, np.ndarray):
        return ("ndarray", value.shape, value.dtype.str, value.tobytes())
    if isinstance(value, (list, tuple)):
        return ("seq", tuple(_stable_value(v) for v in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((str(k), _stable_value(v)) for k, v in value.items())),
        )
    tobytes = getattr(value, "tobytes", None)
    if tobytes is not None:
        try:
            return (
                "arraylike",
                getattr(value, "shape", None),
                value.dtype.str,
                tobytes(),
            )
        except Exception:  # noqa: BLE001 — fall back to repr
            return repr(value)
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def fingerprint_preprocessor(preprocessor: Any) -> str:
    """A deterministic fingerprint of a fitted preprocessor's statistics.

    Hashes the fitted attributes of every sub-transformer (and of the
    ``ColumnTransformer`` itself). Two preprocessors fit on the same training
    data produce the same fingerprint; a preprocessor whose fitted statistics
    changed (because a validation row leaked into ``fit``) produces a different
    one. Used by the fold-isolation tests (G3) to assert that poisoning the
    validation part does not change the fitted statistics.
    """
    parts: list[Any] = []
    transformers = getattr(preprocessor, "transformers_", None) or getattr(
        preprocessor, "transformers", None
    )
    if transformers:
        for entry in transformers:
            name, transformer = entry[0], entry[1]
            attrs = sorted(getattr(transformer, "__dict__", {}).items())
            parts.append(
                (
                    "transformer",
                    str(name),
                    tuple((k, _stable_value(v)) for k, v in attrs),
                )
            )
    own_attrs = sorted(getattr(preprocessor, "__dict__", {}).items())
    parts.append(("self", tuple((k, _stable_value(v)) for k, v in own_attrs)))
    return hashlib.sha256(repr(parts).encode("utf-8")).hexdigest()


@dataclass
class HoldoutLeakChecker:
    """Helper collecting the hold-out rows observed in a given stage."""

    holdout: frozenset[int]
    stage: str = "engine"
    offenders: list[CallRecord] = field(default_factory=list)

    def feed(self, records: tuple[CallRecord, ...]) -> HoldoutLeakChecker:
        """Collect records of the stage whose rows intersect the hold-out."""
        for record in records:
            if record.stage != self.stage or record.indices is None:
                continue
            if set(record.indices) & self.holdout:
                self.offenders.append(record)
        return self


__all__ = [
    "CallRecord",
    "HoldoutLeakChecker",
    "ModelSpy",
    "OversamplerSpy",
    "PreprocessorSpy",
    "clear_recording",
    "fingerprint_preprocessor",
    "fold_iter",
    "install_model_spy",
    "install_oversampler_spy",
    "install_preprocessor_spy",
    "install_stage_markers",
    "recorded_calls",
    "resolve_holdout_indices",
    "stage",
    "start_recording",
]
