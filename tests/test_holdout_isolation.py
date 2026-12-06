"""The outer hold-out is invisible to HPO, selection and the Sanity Gate.

The engine reserves the outer hold-out BEFORE the search
(``prepare_dataset`` → ``_reserve_outer_holdout``): the HPO phases, the
finalist training and the Sanity Gate audit must run on the TRAIN part only,
so the reported ``holdout_score`` is an honest out-of-sample estimate. The
existing ``tests/test_honest_scores.py::test_holdout_rows_reserved_before_hpo``
checks the index disjointness of ``prepare_dataset``'s OUTPUT; it does not
check that the downstream components never call ``fit``/``predict`` on a
hold-out row. This module closes that gap end to end.

Mechanism: the spies in ``tests/honesty_spies.py`` wrap the public seams
(``build_preprocessor`` / ``create_model`` / ``DataOversampler``) and record
the original row labels of every ``fit``/``transform``/``predict`` call. The
hold-out labels are recomputed independently from the raw data with the same
seed (``resolve_holdout_indices``), never read off ``PreparedData`` — a bug
that handed the hold-out to the search could corrupt that container too.

Documented exceptions (deliberately NOT flagged):

* the final artifact refit (``training_engine/artifact.py``) trains on ALL
  rows (train + hold-out) — the artifact must generalize over the full input,
  and its internal CV folds touch every row of the full matrix;
* ``_compute_holdout_score`` fits the winner on the TRAIN part and only
  predicts the reserved rows (``fit`` never sees them, ``predict`` must);
* ``_fallback_transform_for_full_y`` (``training_engine/data_prep.py``) reads
  the full ``y`` to guard a domain-restricted transform — no ``fit``/``predict``
  is involved and it is exempt by design (see the skill's invariant 3).

The spies label the whole artifact step (final refit + hold-out score) with the
``artifact`` stage (``install_stage_markers``, patched at the public
``persist_artifact`` pipeline-step boundary); the positive assertion is scoped
to the ``engine`` stage (HPO phases, select steps, finalist training, Sanity
Gate), so the exceptions are named rather than weakening the assertion.

Negative controls inject a point leak through a public seam (the full matrix
handed to the HPO/select stage) and assert that the very same assertion fails
on the hold-out invariant.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from configurable_automl_engine.training_engine import component
from configurable_automl_engine.training_engine.component import (
    execute_phases,
    train_best_model,
)
from configurable_automl_engine.training_engine.config_parser import Config
from configurable_automl_engine.training_engine.data_prep import prepare_dataset
from tests.honesty_spies import (
    HoldoutLeakChecker,
    ModelSpy,
    OversamplerSpy,
    PreprocessorSpy,
    clear_recording,
    install_model_spy,
    install_oversampler_spy,
    install_preprocessor_spy,
    install_stage_markers,
    recorded_calls,
    resolve_holdout_indices,
    start_recording,
)

# ──────────────────────────────────────────────────────────────────────────────
#  Helpers
# ──────────────────────────────────────────────────────────────────────────────


def _noisy_regression(n: int = 120, p: int = 6, seed: int = 7) -> pd.DataFrame:
    """A small noisy regression frame (the first feature is informative)."""
    rng = np.random.RandomState(seed)
    X = pd.DataFrame(rng.randn(n, p))
    df = X.copy()
    df["target"] = X.iloc[:, 0] * 2.0 + rng.randn(n) * 3.0
    return df


def _cfg(
    *,
    algorithm: str = "ridge",
    hyperparameters: dict[str, list[object]] | None = None,
    holdout_fraction: float | str | None = 0.2,
    validation_strategy: str = "k_fold",
    select_strategy: str = "cv_best",
    n_trials: int = 2,
) -> Config:
    """A minimal valid config with an outer hold-out and a terminal select."""
    if hyperparameters is None:
        hyperparameters = {"alpha": [0.1, 1.0]}
    return Config.model_validate(
        {
            "general": {
                "comparison_metric": "r2",
                "validation_strategy": validation_strategy,
                "n_folds": 4,
                "holdout_fraction": holdout_fraction,
                "path_to_model": "model.pkl",
                "phases": [
                    {
                        "name": "search",
                        "n_trials": n_trials,
                        "action": "all_algorithms",
                    },
                    {
                        "name": "final_select",
                        "n_trials": 1,
                        "action": "select",
                        "strategy": select_strategy,
                        "output": "winner",
                    },
                ],
            },
            "algorithms": {
                algorithm: {
                    "enable": True,
                    "limit_hyperparameters": True,
                    "hyperparameters": hyperparameters,
                }
            },
        }
    )


def _assert_engine_stage_disjoint(
    records: tuple[object, ...], holdout: frozenset[int]
) -> None:
    """Assert no ``engine``-stage call touched a hold-out row.

    The assertion is deliberately narrow: it fires ONLY on a record of the
    ``engine`` stage (HPO phases / select steps / finalist training / Sanity
    Gate) whose observed row labels intersect the independently recomputed
    hold-out. The documented exceptions (artifact refit, hold-out scoring) are
    a different stage and are not inspected here.
    """
    checker = HoldoutLeakChecker(holdout=holdout, stage="engine").feed(records)
    assert not checker.offenders, (
        "A non-refit pipeline stage saw hold-out rows (the hold-out isolation invariant is broken): "
        + repr(checker.offenders[:5])
    )


def _engine_stage_records(records: tuple[object, ...]) -> list[object]:
    """The records of the ``engine`` stage."""
    return [r for r in records if getattr(r, "stage", None) == "engine"]


@pytest.fixture
def spy_run(monkeypatch):
    """Install all spies and stage markers; yield the run id."""
    run_id = start_recording()
    install_preprocessor_spy(monkeypatch, run_id)
    install_model_spy(monkeypatch, run_id)
    install_stage_markers(monkeypatch, run_id)
    try:
        yield run_id
    finally:
        clear_recording(run_id)


# ──────────────────────────────────────────────────────────────────────────────
#  0. Self-check of the spy mechanisms
# ──────────────────────────────────────────────────────────────────────────────


def test_spies_record_original_row_labels():
    """The spies record the ORIGINAL labels and a clone keeps the run id."""
    from sklearn.base import clone as sklearn_clone

    run_id = start_recording()
    try:
        df = _noisy_regression(n=10, p=3)
        X = df.drop(columns="target")
        y = df["target"]

        pre = PreprocessorSpy(inner=_FittedPassthrough(), run_id=run_id)
        pre.fit(X.iloc[:6], y.iloc[:6])
        # A real sklearn clone keeps the run id (shared registry), so a
        # per-fold clone of a spy still reports into the same run.
        cloned = sklearn_clone(pre)
        assert cloned.run_id == run_id
        cloned.transform(X.iloc[6:])

        model = ModelSpy(inner=_FittedPassthrough(), run_id=run_id)
        model.fit(X.iloc[:6], y.iloc[:6])
        model.predict(X.iloc[6:])

        sampler = OversamplerSpy(inner=_FittedPassthrough(), run_id=run_id)
        sampler.fit_resample(X.iloc[:6], y.iloc[:6])

        records = recorded_calls(run_id)
        by_op = {(r.spy, r.op): r for r in records}
        assert by_op[("preprocessor", "fit")].indices == (0, 1, 2, 3, 4, 5)
        assert by_op[("preprocessor", "transform")].indices == (6, 7, 8, 9)
        assert by_op[("model", "fit")].indices == (0, 1, 2, 3, 4, 5)
        assert by_op[("model", "predict")].indices == (6, 7, 8, 9)
        assert by_op[("oversampler", "fit_resample")].indices == (0, 1, 2, 3, 4, 5)
        # A numpy input carries no labels: the record is not a false positive.
        pre.transform(np.zeros((4, 3)))
        assert recorded_calls(run_id)[-1].indices is None
    finally:
        clear_recording(run_id)


class _FittedPassthrough:
    """A trivial estimator/transformer used by the spy self-check."""

    def fit(self, X, y=None, **params):
        return self

    def transform(self, X):
        return X

    def fit_transform(self, X, y=None, **params):
        return X

    def fit_resample(self, X, y=None, **params):
        return X, y

    def predict(self, X):
        return np.zeros(len(X))


def test_spy_utilities_fold_iter_and_fingerprint():
    """Self-check of the shared utilities reused by the other honesty suites."""
    from types import SimpleNamespace

    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import StandardScaler

    from tests.honesty_spies import fingerprint_preprocessor, fold_iter

    # fold_iter reproduces the run's splits and covers every row in k_fold.
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.randn(12, 3))
    y = pd.Series(rng.randn(12))
    prepared = SimpleNamespace(
        X=X,
        y=y,
        resolved_validation="k_fold",
        resolved_n_folds=4,
        resolved_test_size=0.2,
        random_state=42,
    )
    val_positions = [v for _tr, v in fold_iter(prepared)]
    assert sorted(int(p) for chunk in val_positions for p in chunk) == list(range(12))

    # fingerprint_preprocessor is a deterministic function of the fitted stats.
    def build(data: pd.DataFrame) -> ColumnTransformer:
        return ColumnTransformer(
            [("num", StandardScaler(), list(range(data.shape[1])))]
        ).fit(data)

    a = build(X)
    b = build(X)
    c = build(X * 2.0)
    assert fingerprint_preprocessor(a) == fingerprint_preprocessor(b)
    assert fingerprint_preprocessor(a) != fingerprint_preprocessor(c)


def test_oversampler_spy_installer_smoke(monkeypatch):
    """The oversampler installer patches both seams and records their rows."""
    from configurable_automl_engine import trainer_data
    from configurable_automl_engine.hpo import trial_pipeline

    run_id = start_recording()
    try:
        install_oversampler_spy(monkeypatch, run_id)
        df = _noisy_regression(n=30, p=3, seed=3)
        X = df.drop(columns="target")
        y = df["target"]
        for seam in (trial_pipeline, trainer_data):
            sampler = seam.DataOversampler(
                multiplier=1.0, algorithm="random", random_state=42
            )
            sampler.fit_resample(X, y)
        records = [r for r in recorded_calls(run_id) if r.spy == "oversampler"]
        assert len(records) == 2
        assert all(r.op == "fit_resample" for r in records)
        assert all(r.indices == tuple(X.index) for r in records)
    finally:
        clear_recording(run_id)


# ──────────────────────────────────────────────────────────────────────────────
#  1. End to end: HPO + selection never touch the hold-out
# ──────────────────────────────────────────────────────────────────────────────


def test_hpo_never_fits_or_predicts_holdout_rows(spy_run, tmp_path):
    """End to end: no HPO/select call touches a hold-out row; the refit does.

    Runs the full ``train_best_model`` (all_algorithms → select) with the
    preprocessor and model spies installed. Every ``engine``-stage
    ``fit``/``transform``/``predict`` call must be disjoint from the
    independently recomputed hold-out labels. The only full-matrix model fit
    is the single documented artifact refit (``artifact`` stage), which proves
    the spy is sensitive rather than blind.
    """
    df = _noisy_regression(n=120, p=6, seed=7)
    cfg = _cfg(holdout_fraction=0.2)
    cfg.general.path_to_model = str(tmp_path / "model.pkl")
    holdout = resolve_holdout_indices(df, cfg)
    assert holdout, "the fixture must reserve a non-empty outer hold-out"

    train_best_model(config=cfg, df=df, target="target")
    records = recorded_calls(spy_run)

    # Non-vacuous: the HPO/select stage actually fitted and predicted.
    engine = _engine_stage_records(records)
    assert any(
        r.spy == "preprocessor" and r.op in ("fit", "fit_transform") for r in engine
    )
    assert any(r.spy == "model" and r.op == "fit" for r in engine)
    assert any(r.spy == "model" and r.op == "predict" for r in engine)

    _assert_engine_stage_disjoint(records, holdout)

    # Exactly ONE final refit on all rows: the documented exception, observed
    # by the spy (a sensitivity proof, not a weakened assertion). The artifact
    # stage also holds the hold-out score, whose fit stays on the train part,
    # so only the refit's final fit sees the full row set.
    full = frozenset(int(v) for v in df.index)
    refits = [
        r
        for r in records
        if r.stage == "artifact"
        and r.spy == "model"
        and r.op == "fit"
        and r.indices is not None
        and set(r.indices) == full
    ]
    assert len(refits) == 1


def test_negative_control_full_x_in_hpo_is_detected(monkeypatch, spy_run):
    """Negative control: a point leak of the full matrix into HPO is caught.

    ``prepare_dataset`` is patched at its public seam to hand the HPO/select
    stage the FULL matrix (train + hold-out). The hold-out invariant must then
    fail on the SAME assertion used by the positive test — proving the test is
    sensitive to the invariant it pins and not to an unrelated break.
    """
    df = _noisy_regression(n=120, p=6, seed=7)
    cfg = _cfg(holdout_fraction=0.2)
    holdout = resolve_holdout_indices(df, cfg)

    prepared = prepare_dataset(cfg, df, "target")
    leaky = replace(
        prepared,
        X=pd.concat([prepared.X, prepared.holdout_X]),
        y=pd.concat([prepared.y, prepared.holdout_y]),
    )
    monkeypatch.setattr(component, "prepare_dataset", lambda *a, **k: leaky)

    execute_phases(cfg, component.prepare_dataset(cfg, df, "target"))
    records = recorded_calls(spy_run)

    with pytest.raises(AssertionError, match="hold-out isolation invariant is broken"):
        _assert_engine_stage_disjoint(records, holdout)


# ──────────────────────────────────────────────────────────────────────────────
#  2. The Sanity Gate stage never touches the hold-out
# ──────────────────────────────────────────────────────────────────────────────


def test_sanity_gate_stage_does_not_see_holdout(spy_run):
    """A ``sanity_gate`` select step audits and ranks on the TRAIN part only.

    The finalists are trained on the train part and the audit (including the
    permutation path of circuit C) predicts only train rows. A nonlinear model
    (``decision_tree``, no ``coef_``) forces the permutation path to run, so
    the assertion is non-vacuous for the gate.
    """
    df = _noisy_regression(n=120, p=6, seed=7)
    cfg = _cfg(
        algorithm="decision_tree",
        hyperparameters={"max_depth": [3, 5]},
        select_strategy="sanity_gate",
        n_trials=3,
    )
    holdout = resolve_holdout_indices(df, cfg)
    prepared = prepare_dataset(cfg, df, "target")

    execute_phases(cfg, prepared)
    records = recorded_calls(spy_run)

    # The permutation path actually predicted (non-vacuous).
    assert any(
        r.stage == "engine" and r.spy == "model" and r.op == "predict" for r in records
    )
    _assert_engine_stage_disjoint(records, holdout)


def test_sanity_gate_permutation_path_does_not_see_holdout():
    """Focused: ``check_dead_features`` permutes only the rows it is given.

    The model spy is passed directly (a bare estimator receives the pandas
    ``X``), so the permutation path's ``predict`` calls are observable at the
    row-label level. The check must never predict a hold-out row.
    """
    from configurable_automl_engine.training_engine.sanity_circuits import (
        DeadFeatureSettings,
        check_dead_features,
    )

    df = _noisy_regression(n=40, p=5, seed=11)
    X = df.drop(columns="target")
    y = df["target"].to_numpy()
    train, y_train = X.iloc[:30], y[:30]
    holdout = frozenset(int(v) for v in X.index[30:])

    run_id = start_recording()
    try:
        spy = ModelSpy(inner=_MeanRegressor(), run_id=run_id).fit(train, y_train)
        settings = DeadFeatureSettings(
            check_diversity=True,
            check_permutation_sensitivity=True,
            zero_coef_tolerance=1e-12,
            max_dead_feature_ratio=0.4,
            dead_features_require_low_diversity=True,
            permutation_max_rows=5000,
            permutation_max_features=100,
            permutation_repeats=3,
            permutation_seed=42,
            permutation_tolerance=1e-3,
        )
        check_dead_features(
            model=spy, X=train, y=y_train, diversity_failed=False, settings=settings
        )
        predicts = [r for r in recorded_calls(run_id) if r.op == "predict"]
        assert predicts, "the permutation path must have predicted"
        assert all(r.indices is not None for r in predicts)
        assert all(not (set(r.indices) & holdout) for r in predicts)

        # Negative control: hand the gate the FULL matrix and the same
        # assertion fails on the hold-out invariant.
        run_id2 = start_recording()
        try:
            spy2 = ModelSpy(inner=_MeanRegressor(), run_id=run_id2).fit(X, y)
            check_dead_features(
                model=spy2, X=X, y=y, diversity_failed=False, settings=settings
            )
            predicts2 = [r for r in recorded_calls(run_id2) if r.op == "predict"]
            assert any(set(r.indices) & holdout for r in predicts2)
        finally:
            clear_recording(run_id2)
    finally:
        clear_recording(run_id)


class _MeanRegressor:
    """A nonlinear (no ``coef_``) regressor for the permutation path."""

    def fit(self, X, y=None, **params):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


# ──────────────────────────────────────────────────────────────────────────────
#  3. Boundary cases
# ──────────────────────────────────────────────────────────────────────────────


def test_train_test_split_strategy_keeps_outer_holdout_isolated(spy_run):
    """A ``train_test_split`` fold's INNER hold-out is not the OUTER hold-out.

    With ``validation_strategy='train_test_split'`` every fold draws its own
    inner hold-out on the train part; none of those rows may be an outer
    hold-out row.
    """
    df = _noisy_regression(n=120, p=6, seed=13)
    cfg = _cfg(validation_strategy="train_test_split", holdout_fraction=0.2)
    holdout = resolve_holdout_indices(df, cfg)
    prepared = prepare_dataset(cfg, df, "target")

    execute_phases(cfg, prepared)
    records = recorded_calls(spy_run)
    assert any(r.stage == "engine" and r.op == "predict" for r in records)
    _assert_engine_stage_disjoint(records, holdout)


def test_no_outer_holdout_reserves_nothing(spy_run):
    """``holdout_fraction=None`` reserves no hold-out; the search sees all rows.

    Boundary: with no outer hold-out the independent reference is empty and
    the engine stage legitimately touches every row (the "leak" set is empty,
    so the assertion holds trivially — no false positive).
    """
    df = _noisy_regression(n=60, p=5, seed=17)
    cfg = _cfg(holdout_fraction=None)
    assert resolve_holdout_indices(df, cfg) == frozenset()
    prepared = prepare_dataset(cfg, df, "target")

    execute_phases(cfg, prepared)
    records = recorded_calls(spy_run)
    fitted_rows = {
        r.indices
        for r in records
        if r.stage == "engine" and r.op in ("fit", "fit_transform")
    }
    assert fitted_rows, "the HPO stage must have fitted"
    _assert_engine_stage_disjoint(records, frozenset())


def test_auto_holdout_on_small_data_reserves_nothing(spy_run):
    """``holdout_fraction='auto'`` on small data reserves no hold-out.

    Below ``AUTO_HOLDOUT_MIN_ROWS`` the outer split is skipped, so the
    independent reference is empty and the engine stage must run clean.
    """
    from configurable_automl_engine.training_engine.config.general import (
        AUTO_HOLDOUT_MIN_ROWS,
    )

    df = _noisy_regression(n=AUTO_HOLDOUT_MIN_ROWS - 40, p=4, seed=19)
    cfg = _cfg(holdout_fraction="auto")
    holdout = resolve_holdout_indices(df, cfg)
    assert holdout == frozenset()
    prepared = prepare_dataset(cfg, df, "target")
    assert prepared.holdout_X is None

    execute_phases(cfg, prepared)
    _assert_engine_stage_disjoint(recorded_calls(spy_run), holdout)
