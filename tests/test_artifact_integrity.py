"""Tests for the SHA-256 integrity sidecar of saved trainer artifacts.

``ModelTrainer.save`` writes a ``<name>.sha256`` file next to the artifact;
``ModelTrainer.load`` verifies it before deserializing. The checks cover the
sidecar format, a successful round trip, a corrupted artifact, a malformed
or mismatched sidecar, and the backward-compatible path without a sidecar.
"""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from configurable_automl_engine.common import serialization_utils
from configurable_automl_engine.common.definitions import SerializationFormat
from configurable_automl_engine.common.errors import TrainingError
from configurable_automl_engine.common.serialization_utils import (
    artifact_checksum_path,
    compute_sha256,
    load_artifact,
    save_artifact,
    verify_artifact_checksum,
    write_artifact_checksum,
)
from configurable_automl_engine.trainer import ModelTrainer


@pytest.fixture
def trained_trainer() -> ModelTrainer:
    """A cheap, fitted ModelTrainer (elasticnet, tiny synthetic data)."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.random(30), "b": rng.random(30)})
    y = pd.Series(X["a"] * 2 - X["b"] + rng.normal(0, 0.01, 30))
    trainer = ModelTrainer(
        algorithm="elasticnet",
        hyperparams={"alpha": 0.1, "l1_ratio": 0.5},
        metric="r2",
        random_state=42,
    )
    trainer.fit(X, y)
    return trainer


def test_artifact_checksum_path_appends_suffix(tmp_path: Path) -> None:
    """The sidecar path appends .sha256 to the artifact file name."""
    assert artifact_checksum_path(tmp_path / "model.pkl") == (
        tmp_path / "model.pkl.sha256"
    )


def test_save_writes_checksum_sidecar(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """save() writes a sidecar whose digest matches the artifact bytes."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)

    sidecar = artifact_checksum_path(path)
    assert sidecar.exists()
    digest, name = sidecar.read_text(encoding="utf-8").split()
    assert digest == compute_sha256(path)
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert name == "model.pkl"
    assert len(digest) == 64


def test_save_writes_checksum_sidecar_for_joblib(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """The sidecar is written regardless of the serialization format."""
    trained_trainer.settings = dataclasses.replace(
        trained_trainer.settings, serialization_format=SerializationFormat.joblib
    )
    path = tmp_path / "model.joblib"
    trained_trainer.save(path)

    sidecar = artifact_checksum_path(path)
    assert sidecar.exists()
    assert compute_sha256(path) in sidecar.read_text(encoding="utf-8")


def test_load_succeeds_with_intact_sidecar(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """An unchanged artifact passes verification and loads."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)

    loaded = ModelTrainer.load(path)
    assert isinstance(loaded, ModelTrainer)


def test_load_rejects_corrupted_artifact(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """A truncated or modified artifact fails the integrity check."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)
    path.write_bytes(b"truncated artifact")

    with pytest.raises(TrainingError, match="integrity check failed"):
        ModelTrainer.load(path)


def test_corrupted_artifact_is_not_deserialized(
    trained_trainer: ModelTrainer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The digest is verified before the first deserialization attempt."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)
    path.write_bytes(b"corrupted")

    deserialize_calls: list[object] = []

    def fake_pickle_load(*args: object, **kwargs: object) -> object:
        deserialize_calls.append(args)
        return object()

    monkeypatch.setattr(serialization_utils.pickle, "load", fake_pickle_load)

    with pytest.raises(TrainingError, match="integrity check failed"):
        ModelTrainer.load(path)
    assert deserialize_calls == []


def test_load_without_sidecar_is_allowed(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """An artifact without a sidecar (legacy or copied) still loads."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)
    artifact_checksum_path(path).unlink()

    loaded = ModelTrainer.load(path)
    assert isinstance(loaded, ModelTrainer)


def test_verify_ignores_missing_artifact(tmp_path: Path) -> None:
    """A missing artifact is left to the loader's own error message."""
    verify_artifact_checksum(tmp_path / "missing.pkl")


def test_verify_rejects_malformed_sidecar(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """An empty or unreadable sidecar raises a clear error."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)
    artifact_checksum_path(path).write_text("", encoding="utf-8")

    with pytest.raises(TrainingError, match="Cannot read the artifact checksum"):
        verify_artifact_checksum(path)


def test_verify_rejects_mismatched_sidecar(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """A recorded digest that differs from the file raises."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)
    artifact_checksum_path(path).write_text(
        f"{'0' * 64}  model.pkl\n", encoding="utf-8"
    )

    with pytest.raises(TrainingError, match="integrity check failed"):
        verify_artifact_checksum(path)


def test_write_artifact_checksum_returns_digest(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """write_artifact_checksum returns the digest it records."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)
    # save() already wrote a sidecar; rewriting it must be idempotent.
    assert write_artifact_checksum(path) == compute_sha256(path)


def test_save_artifact_writes_checksum_sidecar(tmp_path: Path) -> None:
    """save_artifact records the digest for every serialization format."""
    payload = {"key": "value"}
    for suffix, fmt in (
        (".pkl", SerializationFormat.pickle),
        (".joblib", SerializationFormat.joblib),
    ):
        path = tmp_path / f"artifact{suffix}"
        save_artifact(payload, path, fmt)

        sidecar = artifact_checksum_path(path)
        assert sidecar.exists()
        assert compute_sha256(path) in sidecar.read_text(encoding="utf-8")


def test_load_artifact_rejects_corrupted_file(tmp_path: Path) -> None:
    """load_artifact refuses a modified file before deserializing it."""
    path = tmp_path / "artifact.pkl"
    save_artifact({"key": "value"}, path, SerializationFormat.pickle)
    path.write_bytes(b"corrupted")

    with pytest.raises(TrainingError, match="integrity check failed"):
        load_artifact(path, SerializationFormat.pickle)


def test_load_artifact_without_sidecar_is_allowed(tmp_path: Path) -> None:
    """Artifacts copied without a sidecar stay loadable."""
    path = tmp_path / "artifact.pkl"
    save_artifact({"key": "value"}, path, SerializationFormat.pickle)
    artifact_checksum_path(path).unlink()

    assert load_artifact(path, SerializationFormat.pickle) == {"key": "value"}
