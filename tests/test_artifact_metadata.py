"""Tests for artifact metadata, the container header and load-time checks.

Covers:
- ``ModelTrainer.save`` populates ``artifact_metadata_`` (engine version,
  dependency versions, UTC timestamp, algorithm, params, config hash).
- ``ModelTrainer.load(path)`` reads the serialization format from the
  container header (no extension guessing).
- A WARNING is emitted when the major/minor version of the engine or
  scikit-learn differs from the current ones (from the container header,
  before deserialization).
- An artifact of another format version is refused with a "save the model
  again" / "retrain the model" message.
- ``__version__`` is exported from the package ``__init__``.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import configurable_automl_engine
from configurable_automl_engine.common.artifact_container import (
    KIND_TRAINER,
    installed_module_version,
    write_container,
)
from configurable_automl_engine.common.definitions import SerializationFormat
from configurable_automl_engine.trainer import ModelTrainer, TrainingError
from configurable_automl_engine.trainer_state import ARTIFACT_FORMAT_VERSION
from tests.trainer_factory import make_trainer

_CONTAINER_LOGGER = "configurable_automl_engine.common.artifact_container"


@pytest.fixture
def trained_trainer() -> ModelTrainer:
    """A cheap, fitted ModelTrainer (elasticnet, tiny synthetic data)."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame(
        {"a": rng.random(40), "b": rng.random(40), "c": rng.choice(["x", "y"], 40)}
    )
    y = pd.Series(X["a"] * 2 - X["b"] + rng.normal(0, 0.01, 40))
    trainer = ModelTrainer(
        make_trainer(algorithm="elasticnet",
        hyperparams={"alpha": 0.1, "l1_ratio": 0.5},
        metric="r2",
        random_state=42,
    ))
    trainer.fit(X, y)
    return trainer


def _df_for_predict() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {"a": rng.random(5), "b": rng.random(5), "c": rng.choice(["x", "y"], 5)}
    )


def _records_from_container_logger(
    caplog: pytest.LogCaptureFixture,
) -> list[Any]:
    """Log records only from the artifact container module."""
    return [r for r in caplog.records if r.name == _CONTAINER_LOGGER]


# ══════════════════════════════════════════════════════════════════════════
# Package __version__ export
# ══════════════════════════════════════════════════════════════════════════


def test_package_exports_version() -> None:
    """``configurable_automl_engine.__version__`` is exported."""
    assert hasattr(configurable_automl_engine, "__version__")
    assert isinstance(configurable_automl_engine.__version__, str)
    assert configurable_automl_engine.__version__


# ══════════════════════════════════════════════════════════════════════════
# Metadata population on save
# ══════════════════════════════════════════════════════════════════════════


def test_save_populates_artifact_metadata(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """save() fills artifact_metadata_ with the documented fields."""
    assert trained_trainer.artifact_metadata_ is None
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)

    meta = trained_trainer.artifact_metadata_
    assert meta is not None
    assert meta["engine_version"] == configurable_automl_engine.__version__
    assert "python_version" in meta
    assert meta["algorithm"] == "elasticnet"
    assert meta["params"] == {"alpha": 0.1, "l1_ratio": 0.5}

    versions = meta["versions"]
    for key in (
        "python",
        "numpy",
        "pandas",
        "scikit-learn",
        "optuna",
        "imbalanced-learn",
        "xgboost",
    ):
        assert key in versions

    # The timestamp is an ISO-8601 UTC datetime string.
    parsed = dt.datetime.fromisoformat(meta["created_at_utc"])
    assert parsed.tzinfo is not None
    assert parsed.utcoffset() is not None

    # The config hash is a stable hex digest.
    assert isinstance(meta["config_hash"], str)
    assert len(meta["config_hash"]) == 64


def test_save_load_roundtrip_metadata_preserved(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """The metadata written by save() survives a load()."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)
    loaded = ModelTrainer.load(path)
    assert loaded.artifact_metadata_ == trained_trainer.artifact_metadata_


def test_save_untrained_model_does_not_touch_metadata(tmp_path: Path) -> None:
    """save() on an untrained trainer raises and does not set metadata."""
    trainer = ModelTrainer(make_trainer())
    assert trainer.artifact_metadata_ is None
    with pytest.raises(TrainingError, match="Nothing to save"):
        trainer.save(tmp_path / "model.pkl")
    assert trainer.artifact_metadata_ is None


def test_metadata_is_not_set_before_save(trained_trainer: ModelTrainer) -> None:
    """artifact_metadata_ is None before the first save()."""
    assert trained_trainer.artifact_metadata_ is None


# ══════════════════════════════════════════════════════════════════════════
# Format recorded in the container header
# ══════════════════════════════════════════════════════════════════════════


def test_load_joblib_round_trip(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """A .joblib artifact loads without an explicit format."""
    trained_trainer.settings = dataclasses.replace(
        trained_trainer.settings, serialization_format=SerializationFormat.joblib
    )
    path = tmp_path / "model.joblib"
    trained_trainer.save(path)

    loaded = ModelTrainer.load(path)
    assert isinstance(loaded, ModelTrainer)
    assert np.allclose(
        loaded.predict(_df_for_predict()), trained_trainer.predict(_df_for_predict())
    )


def test_load_pickle_round_trip(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """A .pkl artifact loads without an explicit format."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)

    loaded = ModelTrainer.load(path)
    assert isinstance(loaded, ModelTrainer)
    assert np.allclose(
        loaded.predict(_df_for_predict()), trained_trainer.predict(_df_for_predict())
    )


def test_load_format_comes_from_the_header_not_the_extension(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """A joblib payload with a .pkl extension still loads (header wins)."""
    trained_trainer.settings = dataclasses.replace(
        trained_trainer.settings, serialization_format=SerializationFormat.joblib
    )
    path = tmp_path / "model.pkl"  # misleading extension
    trained_trainer.save(path)

    loaded = ModelTrainer.load(path)
    assert isinstance(loaded, ModelTrainer)
    assert np.allclose(
        loaded.predict(_df_for_predict()), trained_trainer.predict(_df_for_predict())
    )


# ══════════════════════════════════════════════════════════════════════════
# Version mismatch warnings (from the header, before deserialization)
# ══════════════════════════════════════════════════════════════════════════


def test_load_warns_on_sklearn_major_minor_mismatch(
    trained_trainer: ModelTrainer, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A different scikit-learn major/minor triggers a WARNING."""
    trained_trainer.save(tmp_path / "seed.pkl")
    path = tmp_path / "model.pkl"
    write_container(
        trained_trainer,
        path,
        fmt=SerializationFormat.pickle,
        kind=KIND_TRAINER,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
        sklearn_version="1.0.0",
    )

    with caplog.at_level(logging.WARNING, logger=_CONTAINER_LOGGER):
        ModelTrainer.load(path)

    records = _records_from_container_logger(caplog)
    assert any(
        "scikit-learn" in r.message and "1.0.0" in r.message and "current" in r.message
        for r in records
    )


def test_load_warns_on_engine_major_minor_mismatch(
    trained_trainer: ModelTrainer, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A different engine major/minor triggers a WARNING."""
    trained_trainer.save(tmp_path / "seed.pkl")
    path = tmp_path / "model.pkl"
    write_container(
        trained_trainer,
        path,
        fmt=SerializationFormat.pickle,
        kind=KIND_TRAINER,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
        engine_version="9.9.9",
    )

    with caplog.at_level(logging.WARNING, logger=_CONTAINER_LOGGER):
        ModelTrainer.load(path)

    records = _records_from_container_logger(caplog)
    assert any(
        "configurable_automl_engine" in r.message
        and "9.9.9" in r.message
        and "current" in r.message
        for r in records
    )


def test_load_no_warning_on_matching_versions(
    trained_trainer: ModelTrainer, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Matching major/minor versions produce no version-mismatch warning."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)

    with caplog.at_level(logging.WARNING, logger=_CONTAINER_LOGGER):
        ModelTrainer.load(path)

    records = _records_from_container_logger(caplog)
    assert not any("Artifact was created with" in r.message for r in records)


def test_load_patch_level_difference_no_warning(
    trained_trainer: ModelTrainer, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A patch-level difference (same major.minor) does not warn."""
    trained_trainer.save(tmp_path / "seed.pkl")
    path = tmp_path / "model.pkl"
    sklearn_version = installed_module_version("sklearn")
    assert sklearn_version is not None
    major_minor = sklearn_version.rsplit(".", 1)[0]
    write_container(
        trained_trainer,
        path,
        fmt=SerializationFormat.pickle,
        kind=KIND_TRAINER,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
        sklearn_version=f"{major_minor}.0",
    )

    with caplog.at_level(logging.WARNING, logger=_CONTAINER_LOGGER):
        ModelTrainer.load(path)

    records = _records_from_container_logger(caplog)
    assert not any("Artifact was created with" in r.message for r in records)


# ══════════════════════════════════════════════════════════════════════════
# Artifact format version
# ══════════════════════════════════════════════════════════════════════════


def test_saved_artifact_records_the_format_version(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)
    loaded = ModelTrainer.load(path)
    assert loaded.artifact_metadata_["artifact_format_version"] == (
        ARTIFACT_FORMAT_VERSION
    )


def test_load_refuses_a_raw_pickle_with_save_again_message(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """A raw pickle (no container) is refused with a "save the model again"."""
    path = tmp_path / "old_model.pkl"
    with path.open("wb") as f:
        pickle.dump({"engine_version": "0.4.1"}, f)

    with pytest.raises(TrainingError, match="save the model again"):
        ModelTrainer.load(path)


def test_load_refuses_an_unsupported_header_format_version(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """A container of another format version is refused before deserialization."""
    path = tmp_path / "dev_model.pkl"
    write_container(
        trained_trainer,
        path,
        fmt=SerializationFormat.pickle,
        kind=KIND_TRAINER,
        artifact_format_version=ARTIFACT_FORMAT_VERSION - 1,
    )

    with pytest.raises(TrainingError, match="save the model again"):
        ModelTrainer.load(path)


def test_load_rechecks_the_payload_metadata_version(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """A payload whose metadata records an older version is refused after load."""
    path = tmp_path / "dev_model.pkl"
    trained_trainer.artifact_metadata_ = {
        **(
            trained_trainer.artifact_metadata_
            or {"versions": {}, "engine_version": "0.5.0.dev1"}
        ),
        "artifact_format_version": ARTIFACT_FORMAT_VERSION - 1,
        "engine_version": "0.5.0.dev1",
    }
    write_container(
        trained_trainer,
        path,
        fmt=SerializationFormat.pickle,
        kind=KIND_TRAINER,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
    )

    with pytest.raises(TrainingError) as excinfo:
        ModelTrainer.load(path)

    message = str(excinfo.value)
    assert (
        f"saved by engine 0.5.0.dev1 (artifact format {ARTIFACT_FORMAT_VERSION - 1})"
        in message
    )
    assert "retrain the model" in message


# ══════════════════════════════════════════════════════════════════════════
# Load error handling
# ══════════════════════════════════════════════════════════════════════════


def test_load_file_not_found(tmp_path: Path) -> None:
    """Loading a missing file raises TrainingError with a clear message."""
    with pytest.raises(TrainingError, match="File not found"):
        ModelTrainer.load(tmp_path / "missing.pkl")


def test_load_not_a_trainer(tmp_path: Path) -> None:
    """A valid container whose payload is not a trainer raises TrainingError."""
    path = tmp_path / "dummy.pkl"
    write_container(
        {"not": "a trainer"},
        path,
        fmt=SerializationFormat.pickle,
        kind=KIND_TRAINER,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
    )
    with pytest.raises(TrainingError, match="Loaded object is not a ModelTrainer"):
        ModelTrainer.load(path)


def test_load_corrupted_file_raises(tmp_path: Path) -> None:
    """A corrupted artifact raises TrainingError (not a raw exception)."""
    path = tmp_path / "corrupt.pkl"
    path.write_bytes(b"this is not a valid container stream")
    with pytest.raises(TrainingError, match="Error loading artifact"):
        ModelTrainer.load(path)
