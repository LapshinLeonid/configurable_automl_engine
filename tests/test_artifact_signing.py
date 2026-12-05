"""Tests for HMAC-SHA256 signing of artifact containers.

Covers the signed round trip with an explicit key and with the environment
key, the distinct load outcomes (signed with the right key, signed without a
key, unsigned with a key, wrong key), the attacker scenario (payload replaced
together with the header digest), header-only tampering, verification before
any deserialization, the signing key never leaking into logs, exceptions, the
header, metadata or result serialization, and the export copying a signed
artifact as-is.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from configurable_automl_engine.common import artifact_container
from configurable_automl_engine.common.artifact_container import (
    AUTH_ALG_HMAC_SHA256,
    HMAC_KEY_ENV_VAR,
    KIND_TRAINER,
    SIGNATURE,
    ArtifactContainerError,
    load_container,
    read_container_header,
    verify_container,
    write_container,
)
from configurable_automl_engine.common.definitions import (
    MetricDirection,
    RunStatus,
    RunStepStatus,
    SerializationFormat,
)
from tests.trainer_factory import make_trainer
from configurable_automl_engine.experiment.ensemble import (
    EnsembleMember,
    EnsembleModel,
    EnsembleModelError,
)
from configurable_automl_engine.experiment.result import (
    AlgorithmRun,
    ExperimentResult,
)
from configurable_automl_engine.trainer import ModelTrainer, TrainingError
from configurable_automl_engine.trainer_state import ARTIFACT_FORMAT_VERSION
from tests.trainer_factory import make_trainer

_KEY = b"unit-test-signing-key"


@pytest.fixture
def trained_trainer() -> ModelTrainer:
    """A cheap, fitted ModelTrainer (elasticnet, tiny synthetic data)."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.random(30), "b": rng.random(30)})
    y = pd.Series(X["a"] * 2 - X["b"] + rng.normal(0, 0.01, 30))
    trainer = ModelTrainer(
        make_trainer(
            algorithm="elasticnet",
            hyperparams={"alpha": 0.1, "l1_ratio": 0.5},
            metric="r2",
            random_state=0,
        )
    )
    trainer.fit(X, y)
    return trainer


def _write(path: Path, payload: object, *, key: bytes | None = None) -> None:
    """Write a trainer container, optionally signed."""
    write_container(
        payload,
        path,
        fmt=SerializationFormat.pickle,
        kind=KIND_TRAINER,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
        hmac_key=key,
    )


def _load(path: Path, key: bytes | None = None) -> object:
    """Load a trainer container, optionally with a key."""
    return load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
        hmac_key=key,
    )


def _header_bytes(path: Path) -> bytes:
    """Return the raw header bytes of a container file."""
    raw = path.read_bytes()
    length = int.from_bytes(raw[8:12], "big")
    return raw[12 : 12 + length]


def _payload_offset(path: Path) -> int:
    """Return the byte offset of the payload in a container file."""
    return 12 + len(_header_bytes(path))


def _rebuild(path: Path, header: dict[str, object], payload: bytes) -> None:
    """Rewrite a container from a (possibly modified) header and payload."""
    encoded = json.dumps(
        header, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    path.write_bytes(SIGNATURE + len(encoded).to_bytes(4, "big") + encoded + payload)


def _parsed_header(path: Path) -> dict[str, object]:
    """Return the parsed JSON header of a container file."""
    parsed = json.loads(_header_bytes(path).decode("utf-8"))
    assert isinstance(parsed, dict)
    return parsed


# ─────────────────────────── round trip ─────────────────────────── #


def test_signed_round_trip_with_explicit_key(tmp_path: Path) -> None:
    """A signed container round-trips and carries an ``auth`` block."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, key=_KEY)

    auth = _parsed_header(path)["auth"]
    assert isinstance(auth, dict)
    assert auth["alg"] == AUTH_ALG_HMAC_SHA256
    assert isinstance(auth["tag"], str) and len(auth["tag"]) == 64

    assert _load(path, _KEY) == {"a": 1}
    header = read_container_header(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
        hmac_key=_KEY,
    )
    assert header.auth is not None
    assert header.auth["alg"] == AUTH_ALG_HMAC_SHA256


def test_unsigned_round_trip_has_no_auth(tmp_path: Path) -> None:
    """Without a key the container is written unsigned."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    assert "auth" not in _parsed_header(path)
    assert _load(path) == {"a": 1}


def test_signature_comes_from_environment_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The environment key signs on save and verifies on load."""
    monkeypatch.setenv(HMAC_KEY_ENV_VAR, "env-secret")
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    assert "auth" in _parsed_header(path)
    assert _load(path) == {"a": 1}

    monkeypatch.delenv(HMAC_KEY_ENV_VAR)
    with pytest.raises(ArtifactContainerError, match="signed but no signing key"):
        _load(path)


def test_explicit_key_overrides_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit key wins over the environment variable."""
    monkeypatch.setenv(HMAC_KEY_ENV_VAR, "env-secret")
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, key=_KEY)
    assert _load(path, _KEY) == {"a": 1}
    with pytest.raises(ArtifactContainerError, match="signature does not match"):
        _load(path, b"env-secret")


# ─────────────────────── distinct error messages ─────────────────────── #


def test_load_outcomes_have_distinct_messages(tmp_path: Path) -> None:
    """Signed/no-key, unsigned/key and wrong-key produce distinct errors."""
    signed = tmp_path / "signed.pkl"
    unsigned = tmp_path / "unsigned.pkl"
    _write(signed, {"a": 1}, key=_KEY)
    _write(unsigned, {"a": 1})

    with pytest.raises(ArtifactContainerError, match="signed but no signing key"):
        _load(signed)
    with pytest.raises(ArtifactContainerError, match="not signed but a signing key"):
        _load(unsigned, _KEY)
    with pytest.raises(ArtifactContainerError, match="signature does not match"):
        _load(signed, b"another-key")
    assert _load(signed, _KEY) == {"a": 1}


# ─────────────────────── attacker scenarios ─────────────────────── #


def test_payload_replaced_with_recomputed_digest_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replaced payload with a recomputed header digest is rejected."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, key=_KEY)

    header = _parsed_header(path)
    new_payload = b"an attacker's payload"
    header["payload_size"] = len(new_payload)
    header["payload_sha256"] = hashlib.sha256(new_payload).hexdigest()
    _rebuild(path, header, new_payload)

    calls: list[int] = []
    monkeypatch.setattr(
        artifact_container.pickle, "load", lambda *a, **k: calls.append(1)
    )
    with pytest.raises(ArtifactContainerError, match="signature does not match"):
        _load(path, _KEY)
    assert calls == []


def test_header_only_tampering_rejected(tmp_path: Path) -> None:
    """Changing only the header (versions, kind) is rejected."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, key=_KEY)
    payload = path.read_bytes()[_payload_offset(path) :]

    for field, value in (("engine_version", "9.9.9"), ("kind", "ensemble")):
        header = _parsed_header(path)
        header[field] = value
        _rebuild(path, header, payload)
        with pytest.raises(ArtifactContainerError, match="signature does not match"):
            _load(path, _KEY)


def test_signature_checked_before_payload_and_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bad signature fails before hashing or deserializing the payload."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, key=_KEY)
    header = _parsed_header(path)
    header["engine_version"] = "9.9.9"
    _rebuild(path, header, path.read_bytes()[_payload_offset(path) :])

    hashed: list[int] = []
    deserialized: list[int] = []
    monkeypatch.setattr(
        artifact_container, "_hash_payload", lambda *a, **k: hashed.append(1)
    )
    monkeypatch.setattr(
        artifact_container.pickle, "load", lambda *a, **k: deserialized.append(1)
    )
    with pytest.raises(ArtifactContainerError, match="signature does not match"):
        _load(path, _KEY)
    assert hashed == []
    assert deserialized == []


def test_read_container_header_verifies_signature_without_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A provided key verifies the signature without reading the payload."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, key=_KEY)
    calls: list[int] = []
    monkeypatch.setattr(
        artifact_container, "_hash_payload", lambda *a, **k: calls.append(1)
    )
    read_container_header(path, hmac_key=_KEY)
    assert calls == []


def test_tampered_joblib_container_rejected_before_joblib_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A signed joblib container with a tampered header is not deserialized."""
    path = tmp_path / "artifact.joblib"
    write_container(
        [1, 2, 3],
        path,
        fmt=SerializationFormat.joblib,
        kind=KIND_TRAINER,
        artifact_format_version=ARTIFACT_FORMAT_VERSION,
        hmac_key=_KEY,
    )
    header = _parsed_header(path)
    header["kind"] = "ensemble"
    _rebuild(path, header, path.read_bytes()[_payload_offset(path) :])

    calls: list[int] = []
    monkeypatch.setattr(
        artifact_container.joblib, "load", lambda *a, **k: calls.append(1)
    )
    with pytest.raises(ArtifactContainerError, match="signature does not match"):
        _load(path, _KEY)
    assert calls == []


def test_compare_digest_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tag comparison goes through ``hmac.compare_digest``."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, key=_KEY)
    calls: list[object] = []
    real = artifact_container.hmac.compare_digest

    def spy(left: object, right: object) -> bool:
        calls.append(left)
        return real(left, right)  # type: ignore[arg-type]

    monkeypatch.setattr(artifact_container.hmac, "compare_digest", spy)
    assert _load(path, _KEY) == {"a": 1}
    assert calls


# ─────────────────────── malformed auth ─────────────────────── #


def test_unsupported_algorithm_rejected(tmp_path: Path) -> None:
    """An unknown signature algorithm is rejected."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    header = _parsed_header(path)
    header["auth"] = {"alg": "md5", "tag": "0" * 64}
    _rebuild(path, header, path.read_bytes()[_payload_offset(path) :])
    with pytest.raises(ArtifactContainerError, match="unsupported signature algorithm"):
        read_container_header(path)


@pytest.mark.parametrize(
    ("auth", "match"),
    [
        ("not-an-object", "not a JSON object"),
        ({"alg": 5, "tag": "0" * 64}, "string 'alg' and 'tag'"),
        ({"alg": AUTH_ALG_HMAC_SHA256, "tag": "short"}, "64 hex characters"),
        ({"alg": AUTH_ALG_HMAC_SHA256, "tag": "z" * 64}, "64 hex characters"),
    ],
)
def test_malformed_auth_rejected(tmp_path: Path, auth: object, match: str) -> None:
    """A malformed ``auth`` block is rejected."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    header = _parsed_header(path)
    header["auth"] = auth
    _rebuild(path, header, path.read_bytes()[_payload_offset(path) :])
    with pytest.raises(ArtifactContainerError, match=match):
        read_container_header(path)


# ─────────────────────── public save/load API ─────────────────────── #


def test_trainer_save_and_load_with_key(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """``ModelTrainer.save``/``load`` sign and verify a real artifact."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path, hmac_key=_KEY)
    assert "auth" in _parsed_header(path)

    loaded = ModelTrainer.load(path, hmac_key=_KEY)
    assert isinstance(loaded, ModelTrainer)

    with pytest.raises(TrainingError, match="signature does not match"):
        ModelTrainer.load(path, hmac_key=b"wrong")
    with pytest.raises(TrainingError, match="signed but no signing key"):
        ModelTrainer.load(path)


def test_ensemble_save_and_load_with_key(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """``EnsembleModel.save``/``load`` sign and verify a real artifact."""
    ensemble = EnsembleModel(
        metric_user="r2",
        metric_direction=MetricDirection.maximize,
        members=[EnsembleMember(name="elasticnet", score=0.9, weight=1.0, rank=1)],
        predictors={"elasticnet": trained_trainer},
    )
    path = tmp_path / "ensemble.pkl"
    ensemble.save(path, hmac_key=_KEY)
    assert "auth" in _parsed_header(path)

    loaded = EnsembleModel.load(path, hmac_key=_KEY)
    assert isinstance(loaded, EnsembleModel)
    with pytest.raises(EnsembleModelError, match="signature does not match"):
        EnsembleModel.load(path, hmac_key=b"wrong")


def test_verify_container_accepts_signed_without_key(tmp_path: Path) -> None:
    """The export integrity check works on a signed artifact without a key."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, key=_KEY)
    assert verify_container(path).kind == KIND_TRAINER
    assert verify_container(path, hmac_key=_KEY).kind == KIND_TRAINER
    with pytest.raises(ArtifactContainerError, match="signature does not match"):
        verify_container(path, hmac_key=b"wrong")


# ─────────────────────── key never leaks ─────────────────────── #


def _completed_result(model_path: str) -> ExperimentResult:
    """A minimal completed ``ExperimentResult`` pointing at ``model_path``."""
    ts = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.UTC)
    run = AlgorithmRun(
        algorithm="elasticnet",
        phase_name="search",
        phase_action="all_algorithms",
        status=RunStepStatus.completed,
        score_raw=-0.5,
        score=0.5,
    )
    return ExperimentResult(
        run_id="11111111-1111-1111-1111-111111111111",
        label="signing",
        engine_version="0.0.0",
        started_at=ts,
        finished_at=ts,
        duration_seconds=0.0,
        status=RunStatus.completed,
        config={"general": {}},
        resolved_validation="k_fold",
        resolved_n_folds=5,
        resolved_test_size=0.2,
        random_state=0,
        metric_user="r2",
        metric_sklearn="r2",
        metric_direction=MetricDirection.maximize,
        runs=[run],
        winner="elasticnet",
        winner_score=0.5,
        winner_params={},
        model_path=model_path,
    )


def test_signing_key_never_leaks(
    trained_trainer: ModelTrainer,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The key is absent from the file, header, metadata and messages."""
    key = b"LEAK-ME-please-0123456789"
    path = tmp_path / "model.pkl"
    with caplog.at_level("DEBUG"):
        trained_trainer.save(path, hmac_key=key)
        with pytest.raises(TrainingError) as excinfo:
            ModelTrainer.load(path, hmac_key=b"LEAK-ME-wrong-0000000000")

    raw = path.read_bytes()
    assert key not in raw
    assert "LEAK-ME" not in _header_bytes(path).decode("utf-8")
    assert "LEAK-ME" not in caplog.text
    assert "LEAK-ME" not in str(excinfo.value)

    metadata = json.dumps(trained_trainer.artifact_metadata_, default=str)
    assert "LEAK-ME" not in metadata

    result = _completed_result(str(path))
    assert "LEAK-ME" not in result.model_dump_json()
    assert "LEAK-ME" not in result.to_json()
