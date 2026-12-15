"""Failure-injection suite: data corruption, external failures, mid-pipeline failures.

The engine touches user data, the file system, shared memory, processes and
optional dependencies, so it has a wide failure perimeter. This suite
formalises the exception contracts of that perimeter in one place:

* a single contract table (``_CONTRACTS``) pairs every failure surface with
  the expected exception type and a message fragment; a parametrised test
  injects each failure and asserts the contract, so an unexpected exception
  type or a message-less error fails the suite;
* corrupted-data injection covers the artifact container, the trainer
  artifact and the trainer itself (truncated files, broken headers, wrong
  kinds/versions, empty frames, length mismatches, non-finite targets);
* external-failure injection covers an absent optional dependency, an
  unwritable log path and the process-pool fallback to threads;
* mid-pipeline failures cover a worker that raises while its siblings
  succeed and a circuit-breaker disqualification that must not abort the run;
* resource-leak checks assert that a failed run leaves no temporary files,
  no shared-memory segments and no zombie child processes behind;
* recovery checks assert that a failed run is repeatable: the trainer is
  reusable after a failed fit, a failed artifact write keeps the previous
  artifact and a retry succeeds, and the tuner/thread pool recover after an
  injected error.

The suite is test-only: it exercises the documented public surface and never
mutates the engine's private state.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from pydantic import ValidationError as PydanticValidationError

from configurable_automl_engine import tuner as hpo
from configurable_automl_engine.common import artifact_container
from configurable_automl_engine.common.artifact_container import (
    HEADER_OFFSET,
    KIND_ENSEMBLE,
    KIND_TRAINER,
    SIGNATURE,
    ArtifactContainerError,
    load_container,
    write_container,
)
from configurable_automl_engine.common.definitions import SerializationFormat
from configurable_automl_engine.common.dependency_utils import is_installed
from configurable_automl_engine.common.errors import TrainingError
from configurable_automl_engine.hpo.types import (
    HyperoptError,
    InvalidAlgorithmError,
    InvalidDataError as HpoInvalidDataError,
)
from configurable_automl_engine.trainer import ModelTrainer
from configurable_automl_engine.trainer_artifact import check_artifact_format
from configurable_automl_engine.trainer_state import ARTIFACT_FORMAT_VERSION
from configurable_automl_engine.training_engine.config_parser import read_config
from configurable_automl_engine.training_engine.thread_pool import (
    ParallelTask,
    run_parallel,
    run_parallel_outcomes,
)
from configurable_automl_engine.validation import (
    InvalidDataError as ValidationInvalidDataError,
    iter_splits,
)
from tests.hpo_spec_factory import make_hpo_request
from tests.parallel_tasks import (
    add,
    frame_then,
    raise_keyboard_interrupt,
    raise_value_error,
)
from tests.trainer_factory import make_trainer

pytestmark = pytest.mark.platform_sensitive

# The SHM transport relies on the Linux /dev/shm tmpfs; the checks degrade to
# a skip where it is absent.
requires_dev_shm = pytest.mark.skipif(
    not Path("/dev/shm").is_dir(),
    reason="requires the Linux /dev/shm tmpfs",
)

#: The HPO entry point that the mid-pipeline tests patch to inject a failure.
_HPO_PHASES = "configurable_automl_engine.training_engine.hpo_phases"


# ───────────────────────────────── helpers ───────────────────────────────── #


def _trained_trainer() -> ModelTrainer:
    """A cheap, fitted ``ModelTrainer`` (elasticnet, tiny synthetic data)."""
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


def _write_container(
    path: Path,
    payload: object,
    *,
    fmt: SerializationFormat = SerializationFormat.pickle,
    kind: str = KIND_TRAINER,
    version: int = ARTIFACT_FORMAT_VERSION,
) -> None:
    """Write a container with the given payload and header overrides."""
    write_container(
        payload,
        path,
        fmt=fmt,
        kind=kind,
        artifact_format_version=version,
    )


def _header_bytes(path: Path) -> bytes:
    """Return the raw header bytes of a container file."""
    raw = path.read_bytes()
    length = int.from_bytes(raw[8:12], "big")
    return raw[12 : 12 + length]


def _payload_offset(path: Path) -> int:
    """Return the byte offset of the payload in a container file."""
    return HEADER_OFFSET + len(_header_bytes(path))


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


def _rewrite_header(path: Path, **changes: object) -> None:
    """Rebuild a container with a modified header and the same payload."""
    header = _parsed_header(path)
    header.update(changes)
    _rebuild(path, header, path.read_bytes()[_payload_offset(path) :])


def _shm_entries() -> set[str]:
    """Return the names of the entries in ``/dev/shm`` (empty off Linux)."""
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return set()
    return {entry.name for entry in shm.iterdir()}


def _zombie_children() -> list[int]:
    """Return the PIDs of zombie children of the current process."""
    zombies: list[int] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text(encoding="utf-8").split()
        except OSError:
            continue
        # ``fields[1]`` is the (comm) in parentheses; the tail realigns so that
        # index 0 is the state and index 1 the parent pid.
        tail = fields[2:]
        if len(tail) < 2:
            continue
        if tail[0] == "Z" and int(tail[1]) == os.getpid():
            zombies.append(int(entry.name))
    return zombies


# ─────────────────────────── exception contract table ─────────────────────── #


@dataclass(frozen=True)
class Contract:
    """One documented failure surface and its exception contract.

    Attributes:
        surface: A stable identifier used as the parametrised test id.
        exception: The exception type the surface must raise.
        match: A fragment of the error message that must be present.
        inject: A callable that triggers the failure; it receives the test
            ``tmp_path`` and the ``monkeypatch`` fixture.
    """

    surface: str
    exception: type[BaseException]
    match: str
    inject: Callable[[Path, pytest.MonkeyPatch], None]


def _inject_artifact_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    load_container(
        tmp_path / "missing.pkl",
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_missing_signature(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "raw.pkl"
    with path.open("wb") as f:
        pickle.dump({"not": "a container"}, f)
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_missing_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    path.write_bytes(SIGNATURE + b"\x00")
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_bad_header_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    path.write_bytes(SIGNATURE + (0).to_bytes(4, "big"))
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_truncated_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    path.write_bytes(SIGNATURE + (100).to_bytes(4, "big") + b"{")
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_bad_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "artifact.pkl"
    bad = b"{not json"
    path.write_bytes(SIGNATURE + len(bad).to_bytes(4, "big") + bad)
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_header_not_object(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    bad = b"[1, 2, 3]"
    path.write_bytes(SIGNATURE + len(bad).to_bytes(4, "big") + bad)
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_missing_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"a": 1})
    header = _parsed_header(path)
    del header["payload_sha256"]
    _rebuild(path, header, path.read_bytes()[_payload_offset(path) :])
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_unknown_serialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"a": 1})
    _rewrite_header(path, serialization="csv")
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_negative_size(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"a": 1})
    _rewrite_header(path, payload_size=-1)
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_bad_digest_length(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"a": 1})
    _rewrite_header(path, payload_sha256="deadbeef")
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_digest_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"a": 1})
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_size_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"a": 1})
    path.write_bytes(path.read_bytes()[:-3])
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_wrong_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"a": 1}, kind=KIND_ENSEMBLE)
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_wrong_format_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"a": 1}, version=ARTIFACT_FORMAT_VERSION - 1)
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_artifact_undeserializable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    )


def _inject_trainer_not_a_trainer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"not": "a trainer"})
    ModelTrainer.load(path)


def _inject_trainer_load_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ModelTrainer.load(tmp_path / "missing.pkl")


def _inject_check_artifact_format_bad_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    check_artifact_format(
        {
            "artifact_format_version": ARTIFACT_FORMAT_VERSION + 1,
            "engine_version": "9.9.9",
        }
    )


def _inject_trainer_save_untrained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = ModelTrainer(make_trainer(algorithm="elasticnet"))
    trainer.save(tmp_path / "model.pkl")


def _inject_trainer_predict_untrained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = ModelTrainer(make_trainer(algorithm="elasticnet"))
    trainer.predict(pd.DataFrame({"a": [1.0]}))


def _inject_trainer_fit_empty(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = ModelTrainer(make_trainer(algorithm="elasticnet"))
    trainer.fit(
        pd.DataFrame({"a": pd.Series([], dtype=float)}),
        pd.Series([], dtype=float),
    )


def _inject_trainer_fit_length_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = ModelTrainer(make_trainer(algorithm="elasticnet"))
    trainer.fit(
        pd.DataFrame({"a": [1.0, 2.0, 3.0]}),
        pd.Series([1.0, 2.0]),
    )


def _inject_trainer_fit_nan_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = ModelTrainer(make_trainer(algorithm="elasticnet"))
    trainer.fit(
        pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}),
        pd.Series([1.0, float("nan"), 3.0, 4.0]),
    )


def _inject_tuner_unknown_algorithm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    X = pd.DataFrame(np.random.default_rng(0).random((20, 3)))
    y = pd.Series(np.random.default_rng(1).random(20))
    hpo.optimize(
        algo_name="does_not_exist",
        X=X,
        y=y,
        request=make_hpo_request(algo_name="does_not_exist", n_trials=2),
    )


def _inject_tuner_invalid_data(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hpo.optimize(
        algo_name="ridge",
        X="not-an-array",  # type: ignore[arg-type]
        y=[1, 2, 3],
        request=make_hpo_request(algo_name="ridge", n_trials=2),
    )


def _inject_tuner_name_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    X = pd.DataFrame(np.random.default_rng(0).random((20, 3)))
    y = pd.Series(np.random.default_rng(1).random(20))
    hpo.optimize(
        algo_name="ridge",
        X=X,
        y=y,
        request=make_hpo_request(algo_name="lasso", n_trials=2),
    )


def _inject_validation_empty_X(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    list(iter_splits(np.empty((0, 2)), np.empty(0)))


def _inject_validation_length_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    list(iter_splits(np.zeros((5, 2)), np.zeros(3)))


def _inject_config_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    read_config(tmp_path / "missing.yaml")


def _inject_config_malformed_yaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("a: [1, 2\n b: :", encoding="utf-8")
    read_config(path)


def _inject_config_empty_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "empty.yaml"
    path.write_text("", encoding="utf-8")
    read_config(path)


def _inject_thread_pool_unknown_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_parallel(ParallelTask(raise_value_error, args_seq=[()]), mode="green")


def _inject_thread_pool_args_kwargs_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_parallel(
        ParallelTask(raise_value_error, args_seq=[(), ()], kwargs_seq=[{}]),
        mode="threads",
    )


_CONTRACTS: tuple[Contract, ...] = (
    Contract(
        "artifact:missing-file",
        FileNotFoundError,
        "Artifact not found",
        _inject_artifact_missing_file,
    ),
    Contract(
        "artifact:missing-signature",
        ArtifactContainerError,
        "save the model again",
        _inject_artifact_missing_signature,
    ),
    Contract(
        "artifact:missing-length-field",
        ArtifactContainerError,
        "header length is missing",
        _inject_artifact_missing_length,
    ),
    Contract(
        "artifact:bad-header-length",
        ArtifactContainerError,
        "invalid header length",
        _inject_artifact_bad_header_length,
    ),
    Contract(
        "artifact:truncated-header",
        ArtifactContainerError,
        "truncated",
        _inject_artifact_truncated_header,
    ),
    Contract(
        "artifact:bad-json",
        ArtifactContainerError,
        "not valid UTF-8 JSON",
        _inject_artifact_bad_json,
    ),
    Contract(
        "artifact:header-not-object",
        ArtifactContainerError,
        "not a JSON object",
        _inject_artifact_header_not_object,
    ),
    Contract(
        "artifact:missing-field",
        ArtifactContainerError,
        "payload_sha256",
        _inject_artifact_missing_field,
    ),
    Contract(
        "artifact:unknown-serialization",
        ArtifactContainerError,
        "unknown serialization format",
        _inject_artifact_unknown_serialization,
    ),
    Contract(
        "artifact:negative-payload-size",
        ArtifactContainerError,
        "negative payload size",
        _inject_artifact_negative_size,
    ),
    Contract(
        "artifact:bad-digest-length",
        ArtifactContainerError,
        "not a SHA-256 digest",
        _inject_artifact_bad_digest_length,
    ),
    Contract(
        "artifact:digest-mismatch",
        ArtifactContainerError,
        "integrity check failed",
        _inject_artifact_digest_mismatch,
    ),
    Contract(
        "artifact:size-mismatch",
        ArtifactContainerError,
        "size mismatch",
        _inject_artifact_size_mismatch,
    ),
    Contract(
        "artifact:wrong-kind",
        ArtifactContainerError,
        "not the expected",
        _inject_artifact_wrong_kind,
    ),
    Contract(
        "artifact:wrong-format-version",
        ArtifactContainerError,
        "format version",
        _inject_artifact_wrong_format_version,
    ),
    Contract(
        "artifact:undeserializable-payload",
        ArtifactContainerError,
        "could not be deserialized",
        _inject_artifact_undeserializable,
    ),
    Contract(
        "trainer-artifact:not-a-trainer",
        TrainingError,
        "not a ModelTrainer",
        _inject_trainer_not_a_trainer,
    ),
    Contract(
        "trainer-artifact:file-not-found",
        TrainingError,
        "File not found",
        _inject_trainer_load_missing,
    ),
    Contract(
        "trainer-artifact:bad-format-version",
        TrainingError,
        "cannot load",
        _inject_check_artifact_format_bad_version,
    ),
    Contract(
        "trainer:save-untrained",
        TrainingError,
        "Nothing to save",
        _inject_trainer_save_untrained,
    ),
    Contract(
        "trainer:predict-untrained",
        TrainingError,
        "untrained",
        _inject_trainer_predict_untrained,
    ),
    Contract(
        "trainer:fit-empty-data",
        TrainingError,
        "Data is empty",
        _inject_trainer_fit_empty,
    ),
    Contract(
        "trainer:fit-length-mismatch",
        TrainingError,
        "Mismatched samples",
        _inject_trainer_fit_length_mismatch,
    ),
    Contract(
        "trainer:fit-non-finite-target",
        TrainingError,
        "NaN or infinite",
        _inject_trainer_fit_nan_target,
    ),
    Contract(
        "tuner:unknown-algorithm",
        InvalidAlgorithmError,
        "not supported",
        _inject_tuner_unknown_algorithm,
    ),
    Contract(
        "tuner:invalid-data",
        HpoInvalidDataError,
        "must be a numpy.ndarray",
        _inject_tuner_invalid_data,
    ),
    Contract(
        "tuner:name-mismatch",
        ValueError,
        "does not match",
        _inject_tuner_name_mismatch,
    ),
    Contract(
        "validation:empty-X",
        ValidationInvalidDataError,
        "Input array X is empty",
        _inject_validation_empty_X,
    ),
    Contract(
        "validation:length-mismatch",
        ValidationInvalidDataError,
        "length mismatch",
        _inject_validation_length_mismatch,
    ),
    Contract(
        "config:missing-file",
        FileNotFoundError,
        "No such file",
        _inject_config_missing_file,
    ),
    Contract(
        "config:malformed-yaml",
        yaml.YAMLError,
        "while parsing",
        _inject_config_malformed_yaml,
    ),
    Contract(
        "config:empty-document",
        PydanticValidationError,
        "algorithms",
        _inject_config_empty_document,
    ),
    Contract(
        "thread-pool:unknown-mode",
        ValueError,
        "mode must be",
        _inject_thread_pool_unknown_mode,
    ),
    Contract(
        "thread-pool:args-kwargs-mismatch",
        ValueError,
        "equal length",
        _inject_thread_pool_args_kwargs_mismatch,
    ),
)


@pytest.mark.parametrize("contract", _CONTRACTS, ids=lambda c: c.surface)
def test_exception_contract(
    contract: Contract, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every failure surface raises the documented type with a clear message."""
    with pytest.raises(contract.exception, match=contract.match):
        contract.inject(tmp_path, monkeypatch)


def test_contract_table_uses_public_exception_types() -> None:
    """The table only names documented public exception types."""
    documented = {
        ArtifactContainerError,
        TrainingError,
        HyperoptError,
        InvalidAlgorithmError,
        HpoInvalidDataError,
        ValidationInvalidDataError,
        FileNotFoundError,
        ValueError,
        yaml.YAMLError,
        PydanticValidationError,
    }
    used = {contract.exception for contract in _CONTRACTS}
    assert used <= documented


def test_contract_surfaces_are_unique() -> None:
    """Every contract row has a unique surface identifier."""
    surfaces = [contract.surface for contract in _CONTRACTS]
    assert len(surfaces) == len(set(surfaces))


def test_unexpected_data_error_is_not_swallowed() -> None:
    """A genuine data error propagates instead of being silently ignored."""
    y = pd.Series(np.random.default_rng(1).random(20))
    with pytest.raises(HyperoptError):
        hpo.optimize(
            algo_name="ridge",
            X="bad",  # type: ignore[arg-type]
            y=y,
            request=make_hpo_request(algo_name="ridge", n_trials=2),
        )


# ─────────────────────────── resource-leak checks ─────────────────────────── #


def _raise_oserror(*args: object, **kwargs: object) -> None:
    """Serialization stand-in that fails like a full or broken disk."""
    raise OSError("disk full")


def test_failed_container_write_leaves_no_temporary_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A serialization failure removes every temporary file it created."""
    monkeypatch.setattr(artifact_container, "_dump_payload", _raise_oserror)
    with pytest.raises(OSError, match="disk full"):
        _write_container(tmp_path / "artifact.pkl", {"a": 1})
    assert list(tmp_path.iterdir()) == []


def test_failed_container_write_preserves_previous_artifact_and_retry_succeeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed write keeps the previous artifact; a retry then succeeds."""
    path = tmp_path / "artifact.pkl"
    _write_container(path, {"version": 1})

    monkeypatch.setattr(artifact_container, "_dump_payload", _raise_oserror)
    with pytest.raises(OSError, match="disk full"):
        _write_container(path, {"version": 2})
    # The previous artifact is intact and the temporary files are gone.
    assert list(tmp_path.iterdir()) == [path]
    assert load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    ) == {"version": 1}

    monkeypatch.undo()
    _write_container(path, {"version": 2})
    assert load_container(
        path,
        expected_kind=KIND_TRAINER,
        expected_format_version=ARTIFACT_FORMAT_VERSION,
    ) == {"version": 2}


def test_failed_trainer_save_leaves_no_partial_artifact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed ``ModelTrainer.save`` leaves no artifact and no temp files."""
    trainer = _trained_trainer()
    monkeypatch.setattr(artifact_container, "_dump_payload", _raise_oserror)
    with pytest.raises(OSError, match="disk full"):
        trainer.save(tmp_path / "model.pkl")
    assert list(tmp_path.iterdir()) == []


def test_disk_persistence_cleanup_tolerates_missing_file() -> None:
    """Cleanup of an already-removed temp file does not raise."""
    from configurable_automl_engine.training_engine.parallel_transport import (
        DiskPersistenceManager,
    )

    manager = DiskPersistenceManager(use_shm=False)
    saved = manager.save_df(pd.DataFrame({"a": [1.0, 2.0]}))
    Path(saved).unlink()
    manager.cleanup()  # must not raise and must not mask an original error
    assert manager.created_files == [saved]


@requires_dev_shm
def test_processes_run_leaves_no_shm_or_temp_files() -> None:
    """A completed processes run frees its shared-memory segments and files."""
    before = _shm_entries()
    df = pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0)})
    outcomes = run_parallel_outcomes(
        ParallelTask(frame_then, args_seq=[(df, "ok")]),
        mode="processes",
        shared_args_indices=[0],
        max_workers=1,
    )
    assert outcomes[0].status == "ok"
    # A short grace period for the OS to release the segments.
    time.sleep(0.1)
    assert _shm_entries() == before


@requires_dev_shm
def test_failed_processes_run_leaves_no_shm_or_temp_files() -> None:
    """A task that fails after the transport setup frees every resource."""
    before = _shm_entries()
    df = pd.DataFrame({"a": np.arange(50.0), "b": np.arange(50.0)})
    outcomes = run_parallel_outcomes(
        ParallelTask(frame_then, args_seq=[(df, "fail")]),
        mode="processes",
        shared_args_indices=[0],
        max_workers=1,
    )
    assert outcomes[0].status == "failed"
    time.sleep(0.1)
    assert _shm_entries() == before


@requires_dev_shm
def test_processes_run_leaves_no_zombie_children() -> None:
    """A completed processes run reaps every worker process."""
    run_parallel(
        ParallelTask(raise_value_error, args_seq=[("boom",), ("boom",)]),
        mode="processes",
        max_workers=2,
    )
    # Reaping happens on the pool's management thread; give it a moment.
    for _ in range(20):
        if not _zombie_children():
            break
        time.sleep(0.05)
    assert _zombie_children() == []


# ─────────────────────────── external-failure injection ───────────────────── #


def test_absent_optional_dependency_is_reported_not_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An absent optional dependency is reported as ``False``, never raised."""
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None, raising=True)
    assert is_installed("xgboost") is False


def test_enabled_algorithm_with_missing_package_is_a_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An enabled algorithm whose package is absent fails config validation."""
    from configurable_automl_engine.training_engine import config_runtime

    path = tmp_path / "cfg.yaml"
    path.write_text(
        """
general:
  comparison_metric: rmse
  phases:
    - name: "search"
      n_trials: 1
      action: "all_algorithms"
    - name: "final_select"
      n_trials: 1
      action: "select"
      strategy: "cv_best"
      output: "winner"
algorithms:
  xgboosting:
    enable: true
""",
        encoding="utf-8",
    )
    monkeypatch.setattr(config_runtime, "is_installed", lambda name: False)
    with pytest.raises(ValueError, match="is not installed"):
        read_config(path)


def test_unwritable_log_path_raises_oserror(tmp_path: Path) -> None:
    """An unusable log path raises an OSError instead of failing silently."""
    from configurable_automl_engine.common import log_setup

    base = logging.getLogger("configurable_automl_engine")
    original = base.handlers[:]
    base.handlers = []
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    try:
        with pytest.raises(OSError):
            log_setup.setup_logging(blocker / "sub" / "x.log")
    finally:
        for handler in list(base.handlers):
            handler.close()
        base.handlers = original


def test_process_pool_setup_failure_falls_back_to_threads(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A process-pool construction failure degrades to threads with a WARNING."""
    import configurable_automl_engine.training_engine.parallel_transport as transport

    def _boom(*args: object, **kwargs: object) -> object:
        raise OSError("shared memory unavailable")

    monkeypatch.setattr(transport.PayloadTransport, "prepare", _boom)
    with caplog.at_level(logging.WARNING):
        results = run_parallel(
            ParallelTask(raise_value_error, args_seq=[("boom",)]),
            mode="processes",
        )
    assert results == [None]
    assert "falling back to threads" in caplog.text


# ─────────────────────────── mid-pipeline failures ────────────────────────── #


def _maybe_fail(i: int) -> str:
    """Return a marker, or raise for the middle task."""
    if i == 1:
        raise ValueError("middle task failed")
    return f"ok-{i}"


def test_worker_failure_does_not_lose_sibling_results() -> None:
    """One failing task does not corrupt or hide the results of its siblings."""
    outcomes = run_parallel_outcomes(
        ParallelTask(_maybe_fail, args_seq=[(0,), (1,), (2,)]),
        mode="threads",
        max_workers=3,
    )
    assert [o.status for o in outcomes] == ["ok", "failed", "ok"]
    assert outcomes[0].value == "ok-0"
    assert outcomes[2].value == "ok-2"
    assert outcomes[1].error is not None


def test_keyboard_interrupt_propagates_in_threads_mode() -> None:
    """``KeyboardInterrupt`` is re-raised, never converted to a failed outcome."""
    with pytest.raises(KeyboardInterrupt):
        run_parallel(
            ParallelTask(raise_keyboard_interrupt, args_seq=[()]),
            mode="threads",
        )


# ─────────────────────────── recovery checks ──────────────────────────────── #


def test_trainer_is_reusable_after_failed_fit() -> None:
    """A trainer whose fit failed resets its state and can fit again."""
    trainer = ModelTrainer(
        make_trainer(
            algorithm="elasticnet",
            hyperparams={"alpha": 0.1, "l1_ratio": 0.5},
            metric="r2",
            random_state=0,
        )
    )
    with pytest.raises(TrainingError):
        trainer.fit(
            pd.DataFrame({"a": [1.0, 2.0, 3.0]}),
            pd.Series([1.0, float("nan"), 3.0]),
        )
    # The failed fit must not leave a half-built pipeline behind.
    assert trainer.pipeline is None

    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.random(30), "b": rng.random(30)})
    y = pd.Series(X["a"] - X["b"])
    trainer.fit(X, y)
    assert trainer.pipeline is not None
    assert trainer.predict(X).shape == (30,)


def test_tuner_recovers_after_injected_data_error() -> None:
    """A data error in one call does not poison the next call."""
    X = pd.DataFrame(np.random.default_rng(0).random((30, 4)))
    y = pd.Series(np.random.default_rng(1).random(30))
    with pytest.raises(HyperoptError):
        hpo.optimize(
            algo_name="ridge",
            X="bad",  # type: ignore[arg-type]
            y=y,
            request=make_hpo_request(algo_name="ridge", n_trials=2),
        )
    result = hpo.optimize(
        algo_name="ridge",
        X=X,
        y=y,
        request=make_hpo_request(algo_name="ridge", n_trials=2, random_state=0),
    )
    assert result is not None
    assert result.model is not None


def test_thread_pool_recovers_after_worker_failure() -> None:
    """A failed run does not stop a subsequent run from succeeding."""
    assert run_parallel(
        ParallelTask(raise_value_error, args_seq=[("boom",)]),
        mode="threads",
    ) == [None]
    assert run_parallel(
        ParallelTask(add, args_seq=[(1, 2), (3, 4)]),
        mode="threads",
    ) == [3, 7]


_CIRCUIT_BREAKER_CFG = """
general:
  comparison_metric: rmse
  path_to_model: '{model_path}'
  phases:
    - name: "Coarse Search"
      n_trials: 2
      action: "all_algorithms"
    - name: "Final Select"
      n_trials: 1
      action: "select"
      strategy: "cv_best"
      output: "winner"
algorithms:
  ridge:
    enable: true
    hyperparameters:
      alpha: [0.1, 1.0]
  random_forest:
    enable: true
    hyperparameters:
      n_estimators: [10, 20]
"""


def test_circuit_breaker_run_is_repeatable(tmp_path: Path) -> None:
    """A disqualified algorithm does not stop a later run from succeeding."""
    from unittest.mock import MagicMock, patch

    from configurable_automl_engine import train_best_model
    from configurable_automl_engine.tuner import OptimizeResult

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        _CIRCUIT_BREAKER_CFG.format(model_path=tmp_path / "model.pkl"),
        encoding="utf-8",
    )
    dataset = pd.DataFrame(
        {
            "feature_0": np.random.default_rng(0).random(12),
            "feature_1": np.random.default_rng(1).random(12),
            "target": np.random.default_rng(2).random(12),
        }
    )

    def _result(params: dict[str, object], score: float) -> OptimizeResult:
        return OptimizeResult(model=None, params=params, score=score, trials=[])

    broken = MagicMock(side_effect=InvalidAlgorithmError("disqualified"))
    good = MagicMock(return_value=_result({"n_estimators": 20}, 0.9))

    def _fake_run(X: object, y: object, request: object) -> object:
        runner = broken if request.algo_name == "ridge" else good  # type: ignore[attr-defined]
        return runner(X, y, request)

    path = f"{_HPO_PHASES}.run_optimization"
    with patch(path, side_effect=_fake_run):
        first = train_best_model(cfg, dataset, model_path_override=tmp_path / "m.pkl")
    assert first["algorithm"] == "random_forest"
    assert "ridge" in first["disqualified_algorithms"]
    assert Path(first["model_path"]).exists()

    # A second, independent run (all algorithms healthy) still succeeds.
    healthy = MagicMock(return_value=_result({"n_estimators": 15}, 0.8))
    with patch(path, side_effect=lambda X, y, request: healthy(X, y, request)):
        second = train_best_model(cfg, dataset, model_path_override=tmp_path / "m2.pkl")
    assert second["algorithm"] in {"ridge", "random_forest"}
    assert Path(second["model_path"]).exists()
