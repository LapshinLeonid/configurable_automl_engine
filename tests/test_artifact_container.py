"""Tests for the self-contained artifact container format.

An artifact is a single file: an 8-byte signature, a big-endian ``uint32``
header length, a canonical UTF-8 JSON header (with the payload digest) and
the payload. The tests cover the round trip, the header contents, the
corruption matrix (each case must fail before deserialization), the kind and
version checks, the version-mismatch warning, the atomic write, the export
verification helper and the static guard that keeps deserialization in the
container module only.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from configurable_automl_engine.common import artifact_container
from configurable_automl_engine.common.artifact_container import (
    HEADER_OFFSET,
    KIND_ENSEMBLE,
    KIND_TRAINER,
    MAX_HEADER_SIZE,
    SIGNATURE,
    ArtifactContainerError,
    ContainerHeader,
    installed_module_version,
    load_container,
    major_minor,
    parse_version_tuple,
    read_container_header,
    verify_container,
    write_container,
)
from configurable_automl_engine.common.definitions import SerializationFormat
from configurable_automl_engine.common.errors import TrainingError
from configurable_automl_engine.trainer import ModelTrainer
from configurable_automl_engine.trainer_state import ARTIFACT_FORMAT_VERSION
from tests.trainer_factory import make_trainer

pytestmark = pytest.mark.platform_sensitive

_CONTAINER_LOGGER = "configurable_automl_engine.common.artifact_container"


def _write(
    path: Path,
    payload: object,
    *,
    fmt: SerializationFormat = SerializationFormat.pickle,
    kind: str = KIND_TRAINER,
    version: int = ARTIFACT_FORMAT_VERSION,
    engine_version: str | None = None,
    sklearn_version: str | None = None,
) -> None:
    """Write a container with the given payload and header overrides."""
    write_container(
        payload,
        path,
        fmt=fmt,
        kind=kind,
        artifact_format_version=version,
        engine_version=engine_version,
        sklearn_version=sklearn_version,
    )


def _header_bytes(path: Path) -> bytes:
    """Return the raw header bytes of a container file."""
    raw = path.read_bytes()
    length = int.from_bytes(raw[8:12], "big")
    return raw[12 : 12 + length]


def _payload_offset(path: Path) -> int:
    """Return the byte offset of the payload in a container file."""
    return HEADER_OFFSET + len(_header_bytes(path))


def _rebuild(path: Path, header: dict[str, Any], payload: bytes) -> None:
    """Rewrite a container from a (possibly modified) header and payload."""
    encoded = json.dumps(
        header, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    path.write_bytes(
        SIGNATURE + len(encoded).to_bytes(4, "big") + encoded + payload
    )


@pytest.fixture
def trained_trainer() -> ModelTrainer:
    """A cheap, fitted ModelTrainer (elasticnet, tiny synthetic data)."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.random(30), "b": rng.random(30)})
    y = pd.Series(X["a"] * 2 - X["b"] + rng.normal(0, 0.01, 30))
    trainer = ModelTrainer(
        make_trainer(
            algorithm="elasticnet",
            hyperparams={"alpha": 0.1, "l1_ratio": 0.5},
            metric="r2",
            random_state=42,
        )
    )
    trainer.fit(X, y)
    return trainer


# ─────────────────────────── round trip ─────────────────────────── #


@pytest.mark.smoke
def test_container_round_trip_pickle(tmp_path: Path) -> None:
    """A pickle container round-trips and is a single file."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"key": "value", "n": 42})

    assert {p.name for p in tmp_path.iterdir()} == {"artifact.pkl"}
    assert load_container(
        path, expected_kind=KIND_TRAINER, expected_format_version=ARTIFACT_FORMAT_VERSION
    ) == {"key": "value", "n": 42}


def test_container_round_trip_joblib(tmp_path: Path) -> None:
    """A joblib container round-trips and records its format in the header."""
    path = tmp_path / "artifact.joblib"
    _write(path, [1, 2, 3], fmt=SerializationFormat.joblib)

    header = read_container_header(path)
    assert header.serialization == "joblib"
    assert load_container(
        path, expected_kind=KIND_TRAINER, expected_format_version=ARTIFACT_FORMAT_VERSION
    ) == [1, 2, 3]


@pytest.mark.smoke
def test_trainer_round_trip_and_single_file(
    trained_trainer: ModelTrainer, tmp_path: Path
) -> None:
    """ModelTrainer.save writes exactly one file that loads back."""
    path = tmp_path / "model.pkl"
    trained_trainer.save(path)

    assert {p.name for p in tmp_path.iterdir()} == {"model.pkl"}
    loaded = ModelTrainer.load(path)
    assert isinstance(loaded, ModelTrainer)
    assert loaded.artifact_metadata_ == trained_trainer.artifact_metadata_


# ─────────────────────────── header ─────────────────────────── #


def test_header_fields_and_canonical_json(tmp_path: Path) -> None:
    """The header carries the documented fields and is canonical JSON."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})

    raw_header = _header_bytes(path)
    parsed = json.loads(raw_header.decode("utf-8"))
    assert parsed["kind"] == KIND_TRAINER
    assert parsed["serialization"] == "pickle"
    assert parsed["payload_size"] == len(path.read_bytes()) - _payload_offset(path)
    assert parsed["payload_sha256"] == hashlib.sha256(
        path.read_bytes()[_payload_offset(path) :]
    ).hexdigest()
    assert parsed["artifact_format_version"] == ARTIFACT_FORMAT_VERSION
    assert parsed["engine_version"]
    assert parsed["created_at"]
    # Canonical form: sorted keys and no spaces.
    assert b": " not in raw_header
    assert raw_header == json.dumps(
        parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def test_read_container_header_does_not_read_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading the header leaves the payload untouched."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    calls: list[int] = []
    real = artifact_container._hash_payload

    def spy(*args: object, **kwargs: object) -> None:
        calls.append(1)
        real(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(artifact_container, "_hash_payload", spy)
    header = read_container_header(path)
    assert header.kind == KIND_TRAINER
    assert calls == []


# ─────────────────────── corruption matrix ─────────────────────── #


def test_modified_payload_byte_fails_without_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A flipped payload byte is rejected before pickle.load/joblib.load."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))

    calls: list[object] = []
    monkeypatch.setattr(
        artifact_container.pickle, "load", lambda *a, **k: calls.append(1)
    )
    monkeypatch.setattr(
        artifact_container.joblib, "load", lambda *a, **k: calls.append(1)
    )

    with pytest.raises(ArtifactContainerError, match="integrity check failed"):
        load_container(
            path,
            expected_kind=KIND_TRAINER,
            expected_format_version=ARTIFACT_FORMAT_VERSION,
        )
    assert calls == []


def test_truncated_payload_fails_without_deserialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A truncated payload is rejected before deserialization."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    path.write_bytes(path.read_bytes()[:-3])

    monkeypatch.setattr(
        artifact_container.pickle, "load", lambda *a, **k: pytest.fail("deserialized")
    )
    with pytest.raises(ArtifactContainerError, match="size mismatch"):
        load_container(
            path,
            expected_kind=KIND_TRAINER,
            expected_format_version=ARTIFACT_FORMAT_VERSION,
        )


def test_modified_header_kind_rejected_before_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A wrong kind is rejected before the payload is read or hashed."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, kind=KIND_TRAINER)
    header = json.loads(_header_bytes(path).decode("utf-8"))
    header["kind"] = KIND_ENSEMBLE
    _rebuild(path, header, path.read_bytes()[_payload_offset(path) :])

    calls: list[int] = []
    monkeypatch.setattr(
        artifact_container, "_hash_payload", lambda *a, **k: calls.append(1)
    )
    with pytest.raises(ArtifactContainerError, match="not the expected"):
        load_container(
            path,
            expected_kind=KIND_TRAINER,
            expected_format_version=ARTIFACT_FORMAT_VERSION,
        )
    assert calls == []


def test_incompatible_format_version_rejected_before_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unsupported format version is rejected before the payload is read."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1}, version=ARTIFACT_FORMAT_VERSION - 1)

    calls: list[int] = []
    monkeypatch.setattr(
        artifact_container, "_hash_payload", lambda *a, **k: calls.append(1)
    )
    with pytest.raises(ArtifactContainerError, match="format version"):
        load_container(
            path,
            expected_kind=KIND_TRAINER,
            expected_format_version=ARTIFACT_FORMAT_VERSION,
        )
    assert calls == []


def test_huge_header_length_rejected_without_allocation(tmp_path: Path) -> None:
    """A declared header length over the limit is rejected immediately."""
    path = tmp_path / "artifact.pkl"
    path.write_bytes(SIGNATURE + (MAX_HEADER_SIZE + 1).to_bytes(4, "big"))

    with pytest.raises(ArtifactContainerError, match="invalid header length"):
        read_container_header(path)


def test_missing_signature_reports_save_again(tmp_path: Path) -> None:
    """A raw pickle without a container signature says to save again."""
    path = tmp_path / "model.pkl"
    with path.open("wb") as f:
        pickle.dump({"not": "a container"}, f)

    with pytest.raises(ArtifactContainerError, match="save the model again"):
        read_container_header(path)
    with pytest.raises(TrainingError, match="save the model again"):
        ModelTrainer.load(path)


def test_undeserializable_payload_is_reported(tmp_path: Path) -> None:
    """A payload with a valid digest that cannot be unpickled is reported."""
    path = tmp_path / "artifact.pkl"
    payload = b"not a pickle stream"
    header = {
        "kind": KIND_TRAINER,
        "serialization": "pickle",
        "payload_size": len(payload),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "artifact_format_version": ARTIFACT_FORMAT_VERSION,
        "engine_version": "0.0.0",
        "sklearn_version": None,
        "created_at": "2026-01-01T00:00:00+00:00",
    }
    _rebuild(path, header, payload)

    with pytest.raises(ArtifactContainerError, match="could not be deserialized"):
        load_container(
            path,
            expected_kind=KIND_TRAINER,
            expected_format_version=ARTIFACT_FORMAT_VERSION,
        )


def test_truncated_header_rejected(tmp_path: Path) -> None:
    """A header shorter than declared is rejected."""
    path = tmp_path / "artifact.pkl"
    path.write_bytes(SIGNATURE + (100).to_bytes(4, "big") + b"{")
    with pytest.raises(ArtifactContainerError, match="truncated"):
        read_container_header(path)


def test_missing_header_length_rejected(tmp_path: Path) -> None:
    """A container truncated before the header length is rejected."""
    path = tmp_path / "artifact.pkl"
    path.write_bytes(SIGNATURE + b"\x00")
    with pytest.raises(ArtifactContainerError, match="header length is missing"):
        read_container_header(path)


def test_missing_required_header_field_rejected(tmp_path: Path) -> None:
    """A header without a required field is rejected."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    header = json.loads(_header_bytes(path).decode("utf-8"))
    del header["payload_sha256"]
    _rebuild(path, header, path.read_bytes()[_payload_offset(path) :])
    with pytest.raises(ArtifactContainerError, match="payload_sha256"):
        read_container_header(path)


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    """A missing artifact raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        read_container_header(tmp_path / "missing.pkl")


# ─────────────────── version-mismatch warning ─────────────────── #


def test_version_mismatch_warns_without_deserialization(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A major/minor mismatch warns from the header, before any payload read."""
    path = tmp_path / "artifact.pkl"
    _write(
        path,
        {"a": 1},
        engine_version="9.9.9",
        sklearn_version="1.0.0",
    )
    with caplog.at_level("WARNING", logger=_CONTAINER_LOGGER):
        read_container_header(path)

    messages = [r.message for r in caplog.records if r.name == _CONTAINER_LOGGER]
    assert any("configurable_automl_engine" in m and "9.9.9" in m for m in messages)
    assert any("scikit-learn" in m and "1.0.0" in m for m in messages)


def test_matching_versions_do_not_warn(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Matching engine and scikit-learn versions produce no warning."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    with caplog.at_level("WARNING", logger=_CONTAINER_LOGGER):
        load_container(
            path,
            expected_kind=KIND_TRAINER,
            expected_format_version=ARTIFACT_FORMAT_VERSION,
        )
    assert not any(
        "Artifact was created with" in r.message for r in caplog.records
    )


# ─────────────────────────── atomicity ─────────────────────────── #


def test_write_failure_keeps_previous_and_no_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure while composing the file leaves the previous artifact intact."""
    path = tmp_path / "model.pkl"
    _write(path, {"version": 1})
    before = path.read_bytes()

    def boom(*args: object, **kwargs: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(artifact_container.shutil, "copyfileobj", boom)
    with pytest.raises(OSError, match="disk full"):
        _write(path, {"version": 2})

    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["model.pkl"]


def test_write_failure_during_dump_keeps_previous(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failure during serialization leaves no temporary file behind."""
    path = tmp_path / "model.pkl"
    _write(path, {"version": 1})
    before = path.read_bytes()

    def boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("cannot serialize")

    monkeypatch.setattr(artifact_container, "_dump_payload", boom)
    with pytest.raises(RuntimeError, match="cannot serialize"):
        _write(path, {"version": 2})

    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["model.pkl"]


# ─────────────────────────── verify ─────────────────────────── #


def test_verify_container_passes_and_fails(tmp_path: Path) -> None:
    """verify_container accepts an intact file and rejects a damaged one."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    header = verify_container(path)
    assert header.kind == KIND_TRAINER

    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    with pytest.raises(ArtifactContainerError):
        verify_container(path)


# ─────────────────────── version helpers ─────────────────────── #


def test_parse_version_tuple_keeps_non_numeric() -> None:
    assert parse_version_tuple("1.2rc1") == (1, "2rc1")
    assert parse_version_tuple("1.2.3.post1") == (1, 2, 3, "post1")
    assert parse_version_tuple("dev0") == ("dev0",)


def test_major_minor_unparseable_returns_none() -> None:
    assert major_minor("one") is None
    assert major_minor("1") is None
    assert major_minor("x.y") is None


def test_installed_module_version_missing_module() -> None:
    assert installed_module_version("definitely_not_a_module_xyz") is None


# ─────────────────── static deserialization guard ─────────────────── #

_ALLOWED_DESERIALIZATION_MODULE = (
    Path("configurable_automl_engine") / "common" / "artifact_container.py"
)
_FORBIDDEN_CALLS = {
    "pickle": {"load", "loads", "dump", "dumps"},
    "joblib": {"load", "dump"},
}


def _find_forbidden_deserialization_calls(
    source: str, filename: str
) -> list[str]:
    """Return the forbidden ``pickle``/``joblib`` calls in ``source``.

    Only the container module may serialize or deserialize artifacts, so any
    ``pickle.load/loads/dump/dumps`` or ``joblib.load/dump`` call outside it
    is a violation. The result is a list of ``"<file>:<line>:<call>"``.
    """
    tree = ast.parse(source, filename=filename)
    violations: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        value = node.func.value
        if not isinstance(value, ast.Name):
            continue
        if node.func.attr in _FORBIDDEN_CALLS.get(value.id, set()):
            violations.append(f"{filename}:{node.lineno}:{value.id}.{node.func.attr}")
    return violations


def test_deserialization_is_confined_to_the_container_module() -> None:
    """Every pickle/joblib call in ``src`` lives in the container module."""
    src_root = Path(__file__).resolve().parents[1] / "src"
    violations: list[str] = []
    container_violations: list[str] = []
    for module in sorted(src_root.rglob("*.py")):
        relative = module.relative_to(src_root)
        found = _find_forbidden_deserialization_calls(
            module.read_text(encoding="utf-8"), str(relative)
        )
        if relative == _ALLOWED_DESERIALIZATION_MODULE:
            container_violations.extend(found)
        else:
            violations.extend(found)
    assert violations == [], violations
    # Sanity: the container module really does contain the calls.
    assert container_violations, "the container module has no serialization calls"


def test_guard_flags_a_synthetic_violation() -> None:
    """Negative control: an artificial ``joblib.load`` breaks the rule."""
    source = "import joblib\n\ndef f(path):\n    return joblib.load(path)\n"
    violations = _find_forbidden_deserialization_calls(source, "fake.py")
    assert violations == ["fake.py:4:joblib.load"]


def test_guard_allows_plain_import_and_pickle_error() -> None:
    """A plain ``import pickle`` and ``pickle.PickleError`` are not calls."""
    source = "import pickle\n\ndef f(exc):\n    return isinstance(exc, pickle.PickleError)\n"
    assert _find_forbidden_deserialization_calls(source, "fake.py") == []


def test_container_header_is_frozen(tmp_path: Path) -> None:
    """The parsed header is an immutable value object."""
    path = tmp_path / "artifact.pkl"
    _write(path, {"a": 1})
    header = read_container_header(path)
    assert isinstance(header, ContainerHeader)
    with pytest.raises(Exception):
        header.kind = "other"  # type: ignore[misc]


# ─────────────────── header validation branches ─────────────────── #


def _raw_header(path: Path, header: dict[str, Any], payload: bytes) -> None:
    _rebuild(path, header, payload)


def _valid_header() -> dict[str, Any]:
    return {
        "kind": KIND_TRAINER,
        "serialization": "pickle",
        "payload_size": 1,
        "payload_sha256": "0" * 64,
        "artifact_format_version": 1,
        "engine_version": "0.0.0",
        "sklearn_version": None,
        "created_at": "2026-01-01T00:00:00+00:00",
    }


def test_header_not_a_json_object_rejected(tmp_path: Path) -> None:
    path = tmp_path / "artifact.pkl"
    payload = b"[1, 2]"
    path.write_bytes(SIGNATURE + len(payload).to_bytes(4, "big") + payload)
    with pytest.raises(ArtifactContainerError, match="not a JSON object"):
        read_container_header(path)


def test_header_invalid_utf8_rejected(tmp_path: Path) -> None:
    path = tmp_path / "artifact.pkl"
    bad = b"\xff\xfe\x00"
    path.write_bytes(SIGNATURE + len(bad).to_bytes(4, "big") + bad)
    with pytest.raises(ArtifactContainerError, match="not valid UTF-8 JSON"):
        read_container_header(path)


@pytest.mark.parametrize(
    ("field", "value", "match"),
    [
        ("kind", 5, "kind"),
        ("serialization", "magic", "unknown serialization"),
        ("payload_size", -1, "negative payload size"),
        ("payload_sha256", "short", "payload_sha256"),
        ("artifact_format_version", "x", "artifact_format_version"),
        ("sklearn_version", 5, "sklearn_version"),
    ],
)
def test_header_field_validation_rejected(
    tmp_path: Path, field: str, value: object, match: str
) -> None:
    path = tmp_path / "artifact.pkl"
    header = _valid_header()
    header[field] = value
    _raw_header(path, header, b"\x00")
    with pytest.raises(ArtifactContainerError, match=match):
        read_container_header(path)


def test_oversized_header_rejected_on_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A header over the limit is rejected and leaves the previous artifact."""
    path = tmp_path / "model.pkl"
    _write(path, {"version": 1})
    before = path.read_bytes()

    monkeypatch.setattr(
        artifact_container, "_encode_header", lambda **kwargs: b"x" * (MAX_HEADER_SIZE + 1)
    )
    with pytest.raises(ArtifactContainerError, match="exceeds"):
        _write(path, {"version": 2})
    assert path.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["model.pkl"]


def test_installed_module_version_sys_is_python_version() -> None:
    version = installed_module_version("sys")
    assert version is not None
    assert version.count(".") >= 1


def test_major_minor_returns_pair() -> None:
    assert major_minor("1.9.1") == (1, 9)
