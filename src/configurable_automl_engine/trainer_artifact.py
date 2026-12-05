"""Artifact metadata of a saved ``ModelTrainer``.

Collects the environment and configuration metadata recorded in a saved
artifact (``ModelTrainer.artifact_metadata_``: the artifact format version,
the engine and dependency versions, the creation timestamp, the algorithm,
the hyperparameters and a configuration hash). Loading goes through the
self-contained artifact container (``common.artifact_container``): the
container header carries the kind and the artifact format version, so an
incompatible artifact is rejected before the payload is deserialized, and
the engine / scikit-learn ``major.minor`` mismatch is warned about before
any deserialization. It must not import ``configurable_automl_engine.trainer``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from configurable_automl_engine.common.artifact_container import (
    ENGINE_VERSION,
    KIND_TRAINER,
    ArtifactContainerError,
    installed_module_version,
    load_container,
)
from configurable_automl_engine.common.definitions import TargetTransform
from configurable_automl_engine.common.errors import TrainingError
from configurable_automl_engine.trainer_state import ARTIFACT_FORMAT_VERSION

if TYPE_CHECKING:
    from configurable_automl_engine.trainer_state import TrainerSettings

_T = TypeVar("_T")

#: Artifact dependency versions that are recorded in ``artifact_metadata_``
#: and checked at load time against the current environment. Each value is a
#: (package name, importable module name) pair.
_ARTIFACT_VERSION_PACKAGES: tuple[tuple[str, str], ...] = (
    ("python", "sys"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("optuna", "optuna"),
    ("imbalanced-learn", "imblearn"),
    ("xgboost", "xgboost"),
)


def _collect_artifact_metadata(settings: TrainerSettings) -> dict[str, object]:
    """Collect the artifact metadata dict for :meth:`ModelTrainer.save`.

    The metadata captures the artifact format version, the environment
    (engine version, Python, and the versions of the ML stack), the creation
    timestamp in UTC, and the algorithm configuration (algorithm,
    hyperparameters, and a content hash of the configuration)."""
    deps: dict[str, str | None] = {}
    for package_name, module_name in _ARTIFACT_VERSION_PACKAGES:
        deps[package_name] = installed_module_version(module_name)
    # The engine itself is part of the recorded environment; the top-level
    # ``engine_version`` key is kept for convenient access.
    deps["configurable_automl_engine"] = ENGINE_VERSION

    custom_metrics = {
        name: spec.model_dump(mode="json")
        for name, spec in (getattr(settings, "custom_metrics", None) or {}).items()
    }
    config_fields: dict[str, object] = {}
    if custom_metrics:
        # Added only when present, so the hash of a config without custom
        # metrics does not depend on this key.
        config_fields["custom_metrics"] = custom_metrics
    config_blob = json.dumps(
        {
            **config_fields,
            "algorithm": settings.algorithm,
            "hyperparams": settings.hyperparams,
            "metric": settings.metric,
            "random_state": settings.random_state,
            "serialization_format": settings.serialization_format.value,
            "target_transform": (
                getattr(settings, "target_transform", TargetTransform.none).value
            ),
            "validation_strategy": settings.validation_strategy,
            "n_folds": settings.n_folds,
            "test_size": settings.test_size,
            "n_repeats": getattr(settings, "n_repeats", 1),
            "split_aggregation": getattr(settings, "split_aggregation", "median"),
            "encoding_strategy": settings.encoding.encoding,
        },
        default=str,
        sort_keys=True,
    )
    config_hash = hashlib.sha256(config_blob.encode("utf-8")).hexdigest()

    return {
        "artifact_format_version": ARTIFACT_FORMAT_VERSION,
        "engine_version": ENGINE_VERSION,
        "python_version": deps["python"],
        "versions": deps,
        "created_at_utc": dt.datetime.now(dt.UTC).isoformat(),
        "algorithm": settings.algorithm,
        "params": dict(settings.hyperparams),
        "custom_metrics": custom_metrics,
        "target_transform": (
            getattr(settings, "target_transform", TargetTransform.none).value
        ),
        "config_hash": config_hash,
    }


def check_artifact_format(metadata: object) -> None:
    """Refuse an artifact whose format version is not the current one.

    The container header already carries the artifact format version and is
    checked before the payload is deserialized; this function re-checks the
    version recorded in the payload metadata as a defense in depth.

    Args:
        metadata: The ``artifact_metadata_`` of the loaded object (``None``
            for an artifact saved without metadata).

    Raises:
        TrainingError: If the artifact format version is not
            ``ARTIFACT_FORMAT_VERSION``; the message names both engine
            versions and says to retrain the model.
    """
    meta = metadata if isinstance(metadata, dict) else {}
    version = meta.get("artifact_format_version", 1)
    if version == ARTIFACT_FORMAT_VERSION:
        return
    saved_by = meta.get("engine_version") or "<= 0.4.x"
    raise TrainingError(
        f"The artifact was saved by engine {saved_by} (artifact format "
        f"{version}), which engine {ENGINE_VERSION} (artifact format "
        f"{ARTIFACT_FORMAT_VERSION}) cannot load; retrain the model with "
        f"engine {ENGINE_VERSION}."
    )


def load_trainer_artifact(
    path: str | Path,
    trainer_cls: type[_T],
    *,
    hmac_key: bytes | None = None,
) -> _T:
    """Load a saved trainer from its container (``ModelTrainer.load``).

    The container header is read first: the payload kind and artifact format
    version are checked, a WARNING is logged on an engine / scikit-learn
    ``major.minor`` mismatch, and the payload digest is verified before the
    payload is deserialized. A signing key (``hmac_key`` or
    ``AUTOML_ARTIFACT_HMAC_KEY``) requires a signed artifact and verifies its
    HMAC tag; a signed artifact loaded without a key is refused.

    Args:
        path: Path to the saved artifact.
        trainer_cls: The expected class of the loaded object
            (``ModelTrainer``).
        hmac_key: The HMAC-SHA256 signing key, or ``None`` to use
            ``AUTOML_ARTIFACT_HMAC_KEY``.

    Returns:
        _T: The loaded ``trainer_cls`` instance.

    Raises:
        TrainingError: If the file does not exist, is not a valid artifact
            container, does not contain a ``trainer_cls`` instance, or fails
            the container integrity check.
    """
    try:
        loaded = load_container(
            path,
            expected_kind=KIND_TRAINER,
            expected_format_version=ARTIFACT_FORMAT_VERSION,
            hmac_key=hmac_key,
        )
    except FileNotFoundError as err:
        raise TrainingError(f"File not found: {path}") from err
    except ArtifactContainerError as err:
        raise TrainingError(f"Error loading artifact: {err}") from err

    if not isinstance(loaded, trainer_cls):
        raise TrainingError(f"Loaded object is not a ModelTrainer: {path}")

    # The container header already checked the format version; re-check the
    # metadata recorded inside the payload as a defense in depth.
    check_artifact_format(loaded.__dict__.get("artifact_metadata_"))
    return loaded
