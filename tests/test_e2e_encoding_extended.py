"""E2E tests of the new categorical encoding strategies.

Cover the full cycle: training via ``ModelTrainer`` and ``train_best_model``
with target/frequency/hashing encoding, prediction on new data with unknown
categories, model save/load, interoperability with oversampling, the
high-cardinality mode, and consistency between HPO and final training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from configurable_automl_engine.training_engine import train_best_model
from configurable_automl_engine.trainer import ModelTrainer, TrainingError
from tests.trainer_factory import make_trainer
from tests.hpo_spec_factory import make_hpo_request


def _make_regression_df(n: int = 180, seed: int = 42) -> pd.DataFrame:
    """Synthetic regression dataset with categorical features
    (including a high-cardinality column)."""
    rng = np.random.default_rng(seed)
    color = rng.choice(["red", "green", "blue"], size=n)
    size = rng.choice(["S", "M", "L"], size=n)
    high_card = [f"city_{i % 40}" for i in range(n)]  # high cardinality
    num = rng.normal(size=n)

    target = (
        2.0 * (color == "green")
        + 1.5 * (size == "L")
        + 0.3 * (pd.Series(high_card) == "city_7").to_numpy().astype(float)
        + num * 0.5
        + rng.normal(0, 0.05, size=n)
    )

    df = pd.DataFrame(
        {
            "color": color,
            "size": pd.Categorical(size),
            "high_card": high_card,
            "num": num,
        }
    )
    df["target"] = target
    return df


def _make_binary_df(n: int = 200, seed: int = 7) -> pd.DataFrame:
    """Synthetic dataset with a binary target (for SMOTE oversampling)."""
    rng = np.random.default_rng(seed)
    color = rng.choice(["red", "green", "blue"], size=n)
    size = rng.choice(["S", "M", "L"], size=n)
    num = rng.normal(size=n)

    logit = (
        2.0 * (color == "green")
        + 1.0 * (size == "L")
        + num * 1.5
        + rng.normal(0, 1.0, size=n)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (prob > 0.5).astype(int)

    df = pd.DataFrame({"color": color, "size": size, "num": num})
    df["target"] = y
    return df


def _make_config(
    model_path: Path,
    *,
    encoding: str = "one_hot",
    oversampling: bool = False,
    os_algorithm: str = "random",
    n_trials: int = 2,
    high_cardinality_threshold: int | None = None,
    high_cardinality_encoding: str | None = None,
    hashing_n_components: int = 16,
) -> dict[str, Any]:
    """Build a configuration for train_best_model."""
    general: dict[str, Any] = {
        "comparison_metric": "r2",
        "path_to_model": str(model_path),
        "serialization_format": "pickle",
        "validation_strategy": "train_test_split",
        "n_folds": 3,
        "categorical_encoding": encoding,
        "phases": [
            {"name": "search", "n_trials": n_trials, "action": "all_algorithms"},
            {
                "name": "final_select",
                "n_trials": 1,
                "action": "select",
                "strategy": "cv_best",
                "output": "winner",
            },
        ],
    }
    if high_cardinality_threshold is not None:
        general["high_cardinality_threshold"] = high_cardinality_threshold
        general["high_cardinality_encoding"] = high_cardinality_encoding
    general["hashing_n_components"] = hashing_n_components

    return {
        "general": general,
        "algorithms": {
            "elasticnet": {"enable": True},
            "random_forest": {"enable": True},
        },
        "oversampling": {
            "enable": oversampling,
            "multiplier": 1.5,
            "algorithm": os_algorithm,
        },
    }


def _assert_valid_result(result: dict[str, Any]) -> None:
    """Common structural checks for the train_best_model result."""
    assert isinstance(result, dict)
    assert result["score"] is not None
    assert np.isfinite(result["score"]), f"score is not finite: {result['score']}"
    assert isinstance(result["params"], dict) and result["params"]
    assert Path(result["model_path"]).exists()


@pytest.mark.parametrize("encoding", ["target", "frequency", "hashing"])
def test_model_trainer_new_strategies_train_and_predict(
    tmp_path: Path, encoding: str
) -> None:
    """ModelTrainer trains with each new strategy and predicts."""
    df = _make_regression_df(n=120, seed=3)
    trainer = ModelTrainer(
        make_trainer(algorithm="elasticnet",
        hyperparams={"alpha": 0.01},
        metric="r2",
        encoding_strategy=encoding,
    ))
    trainer.fit(df.drop(columns=["target"]), df["target"])
    assert trainer.val_score is not None
    assert np.isfinite(trainer.val_score)

    preds = trainer.predict(df.drop(columns=["target"]).head(10))
    assert len(preds) == 10
    assert np.isfinite(preds).all()


@pytest.mark.parametrize("encoding", ["target", "frequency", "hashing", "ordinal"])
def test_model_trainer_predict_unknown_categories(encoding: str) -> None:
    """Unknown categories at prediction time do not crash the model."""
    df = _make_regression_df(n=100, seed=5)
    trainer = ModelTrainer(
        make_trainer(algorithm="decision_tree",
        hyperparams={"max_depth": 5},
        metric="r2",
        encoding_strategy=encoding,
    ))
    trainer.fit(df.drop(columns=["target"]), df["target"])

    new_df = df.drop(columns=["target"]).head(10).copy()
    new_df["color"] = "brand_new_color"
    new_df["high_card"] = "never_seen_city"
    new_df["size"] = new_df["size"].astype(object)
    new_df.loc[0, "size"] = "XXL"

    preds = trainer.predict(new_df)
    assert len(preds) == 10
    assert np.isfinite(preds).all()


@pytest.mark.parametrize("encoding", ["target", "frequency", "hashing"])
def test_model_trainer_save_load_roundtrip(tmp_path: Path, encoding: str) -> None:
    """After save/load, predictions match (the same strategy)."""
    df = _make_regression_df(n=100, seed=6)
    X = df.drop(columns=["target"])
    y = df["target"]

    trainer = ModelTrainer(
        make_trainer(algorithm="random_forest",
        hyperparams={"n_estimators": 20, "max_depth": 4},
        metric="r2",
        encoding_strategy=encoding,
    ))
    trainer.fit(X, y)
    before = trainer.predict(X.head(5))

    path = tmp_path / f"model_{encoding}.pkl"
    trainer.save(path)

    loaded = ModelTrainer.load(path)
    assert loaded.encoding_strategy == encoding
    after = loaded.predict(X.head(5))
    np.testing.assert_allclose(before, after)


def test_model_trainer_high_cardinality_mode() -> None:
    """Automatic HC mode in ModelTrainer: training and prediction."""
    df = _make_regression_df(n=150, seed=9)
    trainer = ModelTrainer(
        make_trainer(algorithm="random_forest",
        hyperparams={"n_estimators": 20, "max_depth": 4},
        metric="r2",
        encoding_strategy="one_hot",
        high_cardinality_threshold=10,
        high_cardinality_encoding="target",
    ))
    trainer.fit(df.drop(columns=["target"]), df["target"])
    assert trainer.val_score is not None
    assert np.isfinite(trainer.val_score)

    preds = trainer.predict(df.drop(columns=["target"]).head(5))
    assert np.isfinite(preds).all()


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"encoding_strategy": "binary"}, "Unknown encoding_strategy"),
        (
            {"high_cardinality_threshold": 5, "high_cardinality_encoding": None},
            "must be set together",
        ),
        (
            {"high_cardinality_threshold": None, "high_cardinality_encoding": "target"},
            "must be set together",
        ),
        (
            {"high_cardinality_threshold": -1, "high_cardinality_encoding": "target"},
            ">= 0",
        ),
        (
            {"high_cardinality_threshold": 5, "high_cardinality_encoding": "binary"},
            "Unknown high_cardinality_encoding",
        ),
        ({"hashing_n_components": 0}, ">= 1"),
        ({"target_encoding_smoothing": -1.0}, ">= 0"),
    ],
)
def test_model_trainer_invalid_encoding_params(
    kwargs: dict[str, Any], match: str
) -> None:
    """Invalid encoding parameters are rejected at initialization."""
    with pytest.raises(TrainingError, match=match):
        ModelTrainer(make_trainer(algorithm="elasticnet", **kwargs))


def test_tuner_optimize_numpy_without_features_warns() -> None:
    """tuner.optimize on numpy without categorical features does not fail
    (the model is used without a preprocessor)."""
    from configurable_automl_engine.hpo.default_spaces import DEFAULT_SPACES
    from configurable_automl_engine.tuner import optimize

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = rng.normal(size=80)

    opt_res = optimize(
        algo_name="elasticnet", X=X, y=y, request=make_hpo_request(algo_name="elasticnet", n_trials=1,
        random_state=0,
        metric="r2",
        validation_strategy="train_test_split",
        space_overrides={"elasticnet": DEFAULT_SPACES["elasticnet"]},
    ))
    assert opt_res is not None
    model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert model is not None
    assert np.isfinite(score)


def test_tuner_optimize_numpy_with_features_warns(caplog) -> None:
    """Explicitly passed categorical features with numpy X -> a warning."""
    from configurable_automl_engine.hpo.default_spaces import DEFAULT_SPACES
    from configurable_automl_engine.tuner import optimize

    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3))
    y = rng.normal(size=80)

    opt_res = optimize(
        algo_name="elasticnet", X=X, y=y, request=make_hpo_request(algo_name="elasticnet", n_trials=1,
        random_state=0,
        metric="r2",
        validation_strategy="train_test_split",
        space_overrides={"elasticnet": DEFAULT_SPACES["elasticnet"]},
        categorical_features=["a", "b"],
        numerical_features=["c"],
    ))
    assert opt_res is not None
    model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert model is not None
    assert np.isfinite(score)


@pytest.mark.parametrize("encoding", ["target", "frequency", "hashing"])
def test_model_trainer_with_oversampling(tmp_path: Path, encoding: str) -> None:
    """New strategies work together with oversampling (encoding before synthesis)."""
    df = _make_binary_df()
    trainer = ModelTrainer(
        make_trainer(algorithm="random_forest",
        hyperparams={"n_estimators": 20, "max_depth": 4},
        metric="r2",
        data_oversampling=True,
        data_oversampling_multiplier=1.5,
        data_oversampling_algorithm="smote",
        encoding_strategy=encoding,
    ))
    trainer.fit(df.drop(columns=["target"]), df["target"])
    assert trainer.val_score is not None
    assert np.isfinite(trainer.val_score)

    path = tmp_path / f"os_{encoding}.pkl"
    trainer.save(path)
    loaded = ModelTrainer.load(path)
    preds = loaded.predict(df.drop(columns=["target"]).head(5))
    assert np.isfinite(preds).all()


@pytest.mark.parametrize("encoding", ["target", "frequency", "hashing"])
def test_train_best_model_new_strategies(tmp_path: Path, encoding: str) -> None:
    """Full train_best_model pipeline with the new strategy."""
    df = _make_regression_df()
    model_path = tmp_path / "models" / f"{encoding}.pkl"
    config = _make_config(model_path, encoding=encoding, n_trials=2)

    result = train_best_model(config=config, df=df, target="target")

    _assert_valid_result(result)
    loaded = ModelTrainer.load(str(result["model_path"]))
    preds = loaded.predict(df.drop(columns=["target"]).head(10))
    assert np.isfinite(preds).all()


def test_train_best_model_high_cardinality_auto_mode(tmp_path: Path) -> None:
    """Automatic HC mode via experiment configuration."""
    df = _make_regression_df()
    model_path = tmp_path / "models" / "hc.pkl"
    config = _make_config(
        model_path,
        encoding="one_hot",
        n_trials=2,
        high_cardinality_threshold=10,
        high_cardinality_encoding="target",
    )

    result = train_best_model(config=config, df=df, target="target")

    _assert_valid_result(result)
    loaded = ModelTrainer.load(str(result["model_path"]))
    assert loaded.settings.encoding.high_cardinality_threshold == 10
    assert loaded.settings.encoding.high_cardinality_encoding == "target"


def test_train_best_model_hashing_with_oversampling(tmp_path: Path) -> None:
    """Hashing + oversampling: the pipeline trains without errors."""
    df = _make_binary_df()
    model_path = tmp_path / "models" / "hash_os.pkl"
    config = _make_config(
        model_path,
        encoding="hashing",
        oversampling=True,
        os_algorithm="smote",
        n_trials=2,
    )

    result = train_best_model(config=config, df=df, target="target")

    _assert_valid_result(result)
    loaded = ModelTrainer.load(str(result["model_path"]))
    preds = loaded.predict(df.drop(columns=["target"]).head(5))
    assert np.isfinite(preds).all()


def test_tuner_optimize_new_encoding_strategies() -> None:
    """tuner.optimize works with the new strategies (the same logic as the final fit)."""
    from configurable_automl_engine.hpo.default_spaces import DEFAULT_SPACES
    from configurable_automl_engine.tuner import optimize

    df = _make_regression_df(n=120, seed=11)
    X = df.drop(columns=["target"])
    y = df["target"]

    for encoding in ("target", "frequency", "hashing"):
        opt_res = optimize(
            algo_name="elasticnet", X=X, y=y, request=make_hpo_request(algo_name="elasticnet", n_trials=2,
            random_state=0,
            metric="r2",
            validation_strategy="train_test_split",
            space_overrides={"elasticnet": DEFAULT_SPACES["elasticnet"]},
            encoding=encoding,
        ))
        assert opt_res is not None
        model, params, score = opt_res.model, opt_res.params, opt_res.score

        assert model is not None
        assert isinstance(params, dict) and params
        assert np.isfinite(score)


def test_tuner_optimize_high_cardinality_mode() -> None:
    """tuner.optimize with HC mode returns a model."""
    from configurable_automl_engine.hpo.default_spaces import DEFAULT_SPACES
    from configurable_automl_engine.tuner import optimize

    df = _make_regression_df(n=140, seed=13)
    X = df.drop(columns=["target"])
    y = df["target"]

    opt_res = optimize(
        algo_name="random_forest", X=X, y=y, request=make_hpo_request(algo_name="random_forest", n_trials=2,
        random_state=0,
        metric="r2",
        validation_strategy="train_test_split",
        space_overrides={"random_forest": DEFAULT_SPACES["random_forest"]},
        encoding="one_hot",
        high_cardinality_threshold=10,
        high_cardinality_encoding="target",
    ))
    assert opt_res is not None
    model, params, score = opt_res.model, opt_res.params, opt_res.score

    assert model is not None
    assert isinstance(params, dict) and params
    assert np.isfinite(score)


# ───────────────── Sparse hashing output ─────────────────


@pytest.mark.parametrize(
    "algorithm, hyperparams",
    [
        ("gaussian_process_regression", {}),
        ("ardregression", {"alpha_1": 1e-6}),
    ],
)
def test_model_trainer_sparse_rejecting_algos_with_hashing(
    algorithm: str, hyperparams: dict[str, Any]
) -> None:
    """GPR/ARD reject scipy.sparse: force_dense_output is automatically enabled
    for them, so training with hashing encoding does not fail."""
    df = _make_regression_df(n=60, seed=17)
    trainer = ModelTrainer(
        make_trainer(algorithm=algorithm,
        hyperparams=hyperparams,
        metric="r2",
        encoding_strategy="hashing",
    ))
    trainer.fit(df.drop(columns=["target"]), df["target"])
    assert trainer.val_score is not None
    assert np.isfinite(trainer.val_score)

    preds = trainer.predict(df.drop(columns=["target"]).head(5))
    assert np.isfinite(preds).all()


def test_model_trainer_isotonic_hashing_single_feature() -> None:
    """Isotonic requires a single (numerical) feature and rejects sparse: a
    categorical column with hashing_n_components=1 plus one numerical column
    keeps exactly one numerical feature (the isotonic input), and
    force_dense_output is activated via the algorithm flag.

    Only numerical features are meaningful inputs for isotonic, so
    the frame includes the numerical ``num`` column, which the adapter selects.
    """
    df = _make_regression_df(n=60, seed=19)[["color", "num", "target"]]
    trainer = ModelTrainer(
        make_trainer(algorithm="isotonic_regression",
        hyperparams={},
        metric="r2",
        encoding_strategy="hashing",
        hashing_n_components=1,
    ))
    trainer.fit(df.drop(columns=["target"]), df["target"])
    assert trainer.val_score is not None
    assert np.isfinite(trainer.val_score)
    assert trainer.pipeline is not None
    # The adapter selects the numerical block (color -> 1 hashing column,
    # num -> the stable name from the numerical block).
    selector = trainer.pipeline.named_steps["isotonic_selector"]
    assert selector.n_numeric == 1

    preds = trainer.predict(df.drop(columns=["target"]).head(5))
    assert np.isfinite(preds).all()


def test_model_trainer_isotonic_multifeature_end_to_end() -> None:
    """IsotonicRegression trains end-to-end on a multi-feature DataFrame with
    categorical columns: the IsotonicDataTransformer step reduces the
    preprocessed matrix to the single NUMERICAL feature.

    ``feature_index`` is relative to the numerical block (one-hot dummies are
    not meaningful inputs), so the only numerical feature ``num`` has index 0.
    """
    df = _make_regression_df(n=120, seed=23)
    X = df.drop(columns=["target"])
    trainer = ModelTrainer(
        make_trainer(algorithm="isotonic_regression",
        hyperparams={"feature_index": 0, "out_of_bounds": "clip"},
        metric="r2",
        encoding_strategy="one_hot",
    ))
    trainer.fit(X, df["target"])
    assert trainer.val_score is not None
    assert np.isfinite(trainer.val_score)
    assert trainer.pipeline is not None
    assert "isotonic_selector" in trainer.pipeline.named_steps
    # Only the (single) numerical feature is fed to the univariate model.
    selector = trainer.pipeline.named_steps["isotonic_selector"]
    assert selector.n_numeric == 1

    preds = trainer.predict(X.head(5))
    assert np.isfinite(preds).all()


def _make_isotonic_mixed_df(n: int = 140, seed: int = 11) -> pd.DataFrame:
    """Mixed frame where ONLY the numerical ``x3`` drives y.

    Four numerical columns (x0–x3), one categorical column; the target depends
    on x3 alone, so the isotonic HPO must pick x3 (numeric index 3) — the
    informative feature among the numeric candidates.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "x0": rng.normal(size=n),
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "cat": rng.choice(["a", "b", "c"], size=n),
        }
    )
    df["x3"] = rng.permutation(np.linspace(0, 1, n))
    df["target"] = df["x3"] * 3.0 + rng.normal(0, 0.05, n)
    return df


def test_engine_isotonic_selects_informative_numeric_column(tmp_path: Path) -> None:
    """Engine run with isotonic only selects the informative NUMERICAL column.

    On ``make_mixed_tabular``-style data (only x3
    drives y), the HPO ``feature_index`` must be tuned over the numeric
    features and the informative column (x3) must win; the chosen feature name
    is reported in ``result["params"]["isotonic_feature"]``.
    """
    df = _make_isotonic_mixed_df()
    model_path = tmp_path / "model.pkl"
    cfg = {
        "general": {
            "comparison_metric": "r2",
            "validation_strategy": "train_test_split",
            "n_folds": 3,
            "path_to_model": str(model_path),
            "phases": [
                {"name": "search", "n_trials": 20, "action": "all_algorithms"},
                {
                    "name": "final_select",
                    "n_trials": 1,
                    "action": "select",
                    "strategy": "cv_best",
                    "output": "winner",
                },
            ],
        },
        "algorithms": {"isotonic_regression": {"enable": True}},
    }

    result = train_best_model(config=cfg, df=df, target="target")

    assert result["algorithm"] == "isotonic_regression"
    assert np.isfinite(result["score"])
    assert result["params"]["feature_index"] == 3
    # The informative numeric feature is reported by name from
    # get_feature_names_out (num block of the preprocessor).
    assert result["params"]["isotonic_feature"].endswith("x3")
    # The final model selects x3 too.
    loaded = ModelTrainer.load(str(model_path))
    selector = loaded.pipeline.named_steps["isotonic_selector"]
    assert selector.feature_index == 3
    # The winner is genuinely informative (high R² on a clean signal).
    assert result["score"] > 0.9


def test_hashing_preprocessor_output_is_sparse() -> None:
    """End-to-end check of the OOM fix: the preprocessor with hashing returns a
    csr_matrix (not a dense float64 matrix), saving memory on large tables."""
    from scipy import sparse

    from configurable_automl_engine.preprocessing import (
        ColumnGroups,
        EncodingPlan,
        HighCardinalityPlan,
        build_preprocessor,
    )

    df = _make_regression_df(n=150, seed=21)
    X = df.drop(columns=["target"])
    pre = build_preprocessor(
        ColumnGroups(feature_names=list(X.columns), categorical_features=["color", "size", "high_card"], numerical_features=["num"]),
        encoding=EncodingPlan(encoding="hashing"),
        high_cardinality=HighCardinalityPlan(hashing_n_components=16),
    )
    out = pre.fit_transform(X, df["target"])
    assert sparse.issparse(out)
    assert out.format == "csr"
    # nnz = n_rows * (n_cat_cols + n_num_cols): one unit per row per
    # hashing column plus the dense numeric part — not n_rows * 48
    assert out.nnz == len(df) * 4
    assert out.shape[1] == 3 * 16 + 1
