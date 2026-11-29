"""Read and write serialized artifacts, with an integrity check.

Artifacts are written with pickle or joblib and are trusted input: loading
one deserializes arbitrary Python objects. :func:`save_artifact` writes the
file and stores its SHA-256 digest in a ``<name>.sha256`` sidecar, and
:func:`load_artifact` verifies the sidecar before deserialization so that a
truncated or modified file is reported instead of being unpickled.
"""

import hashlib
import logging

# Pickle is the documented artifact format; artifacts are trusted input.
# Every artifact written by save_artifact carries a <name>.sha256 sidecar,
# which load_artifact verifies before deserialization.
import pickle  # nosec B403
from pathlib import Path
from typing import cast

import joblib

from configurable_automl_engine.common.definitions import SerializationFormat
from configurable_automl_engine.common.errors import TrainingError

logger = logging.getLogger(__name__)

#: Expected file extensions for each serialization format.
#: When a new value is added to SerializationFormat, this reference
#: must be extended with the corresponding extensions.
_FORMAT_EXTENSIONS: dict[SerializationFormat, tuple[str, ...]] = {
    SerializationFormat.pickle: (".pkl", ".pickle"),
    SerializationFormat.joblib: (".joblib",),
}

#: Suffix of the sidecar file that stores an artifact's SHA-256 digest.
_CHECKSUM_SUFFIX = ".sha256"

#: Read size used when hashing an artifact, in bytes.
_HASH_CHUNK_SIZE = 1 << 20


def resolve_load_formats(
    path: str | Path, fmt: SerializationFormat | None
) -> list[SerializationFormat]:
    """Resolve the candidate serialization formats for loading an artifact.

    When ``fmt`` is given, it is the single candidate. Otherwise the format
    is auto-detected from the file extension (``.joblib`` → joblib,
    ``.pkl``/``.pickle`` → pickle), and the other format is kept as a fallback
    for the case when the primary detection fails (e.g. a wrongly named file).
    For an unknown extension the candidates are joblib first, then pickle —
    both are tried in order until one succeeds.

    Args:
        path: Path to the artifact.
        fmt: Explicit serialization format, or ``None`` for auto-detection.

    Returns:
        The ordered list of formats to try.
    """
    if fmt is not None:
        return [fmt]

    suffix = Path(path).suffix.lower()
    for primary in (SerializationFormat.pickle, SerializationFormat.joblib):
        if suffix in _FORMAT_EXTENSIONS[primary]:
            fallback = (
                SerializationFormat.joblib
                if primary is SerializationFormat.pickle
                else SerializationFormat.pickle
            )
            return [primary, fallback]
    # Unknown extension: try joblib first, then pickle.
    return [SerializationFormat.joblib, SerializationFormat.pickle]


def _warn_on_extension_mismatch(path: Path, fmt: SerializationFormat) -> None:
    """Log a warning if the file extension does not match the format.

    The file extension is merely a convention and does not affect the actual
    serialization method: for example, the artifact ``model.joblib`` with
    ``fmt=pickle`` will be written via ``pickle.dump``. This is misleading
    and may cause the user to fail when loading, so a warning is emitted
    when the extension does not match the format. If the format is missing
    from the extension reference, no warning is emitted — format correctness
    is validated in ``save_artifact`` and ``load_artifact``."""
    expected_extensions = _FORMAT_EXTENSIONS.get(fmt)
    if expected_extensions and path.suffix.lower() not in expected_extensions:
        logger.warning(
            "File extension %r does not match serialization format %r; "
            "expected one of %s. The extension may mislead tools or users "
            "trying to load this artifact.",
            path.suffix,
            fmt.value,
            ", ".join(expected_extensions),
        )


def save_artifact(obj: object, path: str | Path, fmt: SerializationFormat) -> None:
    """Save an object and its SHA-256 digest to disk in the chosen format.

    The digest is written to a ``<name>.sha256`` sidecar after the artifact,
    so :func:`load_artifact` can detect a corrupted or modified file.

    Args:
        obj: The object to serialize.
        path: Destination path of the artifact.
        fmt: The serialization format.
    """
    path = Path(path)
    _warn_on_extension_mismatch(path, fmt)

    if fmt == SerializationFormat.joblib:
        joblib.dump(obj, path)
    else:
        with open(path, "wb") as f:
            pickle.dump(obj, f)
    write_artifact_checksum(path)


def load_artifact(path: str | Path, fmt: SerializationFormat) -> object:
    """Load an object from disk after verifying its SHA-256 digest.

    A ``<name>.sha256`` sidecar is verified before deserialization when
    present, so a corrupted or modified artifact is never unpickled.

    Args:
        path: Path to the artifact.
        fmt: The serialization format.

    Returns:
        The deserialized object.

    Raises:
        FileNotFoundError: The artifact file does not exist.
        TrainingError: The sidecar exists but cannot be parsed, or the
            artifact digest differs from the recorded one.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Artifact not found at {path}")
    verify_artifact_checksum(path)
    _warn_on_extension_mismatch(path, fmt)

    if fmt == SerializationFormat.joblib:
        return cast(object, joblib.load(path))
    else:
        with open(path, "rb") as f:
            # Artifacts are trusted input; load_artifact verified the sidecar
            # digest above.
            return cast(object, pickle.load(f))  # nosec B301


def artifact_checksum_path(path: str | Path) -> Path:
    """Return the sidecar path that holds an artifact's SHA-256 digest.

    Args:
        path: Path to the artifact.

    Returns:
        The artifact path with ``.sha256`` appended to the file name.
    """
    path_obj = Path(path)
    return path_obj.with_name(path_obj.name + _CHECKSUM_SUFFIX)


def compute_sha256(path: str | Path) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of a file.

    Args:
        path: Path to the file to hash.

    Returns:
        The SHA-256 digest as a 64-character hexadecimal string.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_artifact_checksum(path: str | Path) -> str:
    """Write an artifact's SHA-256 digest to a ``<name>.sha256`` sidecar.

    The digest is stored outside the artifact because it has to be read
    before the artifact is deserialized: a value inside the pickle cannot be
    trusted before unpickling succeeds.

    Args:
        path: Path to an existing artifact.

    Returns:
        The written SHA-256 digest as a 64-character hexadecimal string.
    """
    path_obj = Path(path)
    digest = compute_sha256(path_obj)
    artifact_checksum_path(path_obj).write_text(
        f"{digest}  {path_obj.name}\n", encoding="utf-8"
    )
    return digest


def verify_artifact_checksum(path: str | Path) -> None:
    """Check an artifact against its ``<name>.sha256`` sidecar, if present.

    A missing sidecar is not an error: an artifact copied without the sidecar
    stays loadable. An unreadable or malformed sidecar, and a digest
    mismatch, are reported as :class:`TrainingError` so a damaged file is
    never deserialized.

    Args:
        path: Path to the artifact about to be loaded.

    Raises:
        TrainingError: If the sidecar exists but cannot be parsed, or if the
            artifact's digest differs from the recorded one.
    """
    path_obj = Path(path)
    if not path_obj.exists():
        # The loader reports a missing artifact with its own message.
        return
    checksum_path = artifact_checksum_path(path_obj)
    if not checksum_path.exists():
        return

    try:
        recorded = checksum_path.read_text(encoding="utf-8").split()[0].lower()
    except (OSError, ValueError, IndexError) as err:
        raise TrainingError(
            f"Cannot read the artifact checksum sidecar {checksum_path}: {err}"
        ) from err

    actual = compute_sha256(path_obj)
    if actual != recorded:
        raise TrainingError(
            f"Artifact integrity check failed for {path_obj}: the recorded "
            f"SHA-256 is {recorded}, but the file has {actual}. The file was "
            f"corrupted or modified after saving; restore a trusted artifact "
            f"or retrain the model."
        )
