"""Shared type aliases and structural protocols.

The aliases name the data shapes and callables that cross module boundaries:
``Frame`` and ``Target`` for the normalized feature matrix and target vector,
``FrameInput``/``TargetInput`` for the looser shapes accepted at the public
entry points, ``NamesArray`` for the object arrays of feature names,
``Scorer``/``MetricFn`` for the two callable shapes of the metric layer, and
the ``Params*``/``JSON*`` families for parameter mappings and serialized
payloads. The protocols ``Estimator`` and ``Predictor`` describe the minimal
fitted-model interface the trainer, the tuner and the ensemble rely on.

Keeping the aliases in the shared layer lets the higher-level modules stay
free of explicit ``Any`` annotations without repeating the same unions.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import (
    TYPE_CHECKING,
    Any,
    NotRequired,
    Protocol,
    Self,
    TypeAlias,
    TypedDict,
    runtime_checkable,
)

import numpy as np
import pandas as pd
from automl_contracts.protocols import ScorerCallable
from scipy import sparse as sp

from configurable_automl_engine.common.shared_frame import SharedDataFrame

__all__ = [
    "Array",
    "BoolArray",
    "DataFrame",
    "Estimator",
    "EstimatorFactory",
    "FloatArray",
    "Frame",
    "FrameInput",
    "IntArray",
    "JSONDict",
    "MetricFn",
    "NamesArray",
    "Params",
    "ParamsInput",
    "Predictor",
    "Scorer",
    "Series",
    "SparseMatrix",
    "Target",
    "TargetInput",
    "TrainResult",
]

#: A NumPy array with any element type.
Array: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.number]]

#: A NumPy array of float64 values (predictions, metrics, targets).
FloatArray: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.float64]]

#: A NumPy array of integer values (bins, codes, indices).
IntArray: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.intp]]

#: A boolean NumPy array (row masks and support masks).
BoolArray: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.bool_]]

#: A NumPy array of feature names (object dtype, not numeric).
NamesArray: TypeAlias = np.ndarray[tuple[int, ...], np.dtype[np.object_]]

if TYPE_CHECKING:
    #: A scipy sparse matrix of float values. The preprocessing pipeline emits
    #: ``float64`` sparse matrices, so that element type is the supported one.
    #: The subscript is resolved by the type checker only: older supported
    #: scipy releases do not implement runtime generic subscription.
    SparseMatrix: TypeAlias = sp.spmatrix[np.float64]
else:
    SparseMatrix = sp.spmatrix

#: A pandas frame (the aliases module is the single place that names the
#: library's default generic arguments).
DataFrame: TypeAlias = pd.DataFrame

if TYPE_CHECKING:
    #: A pandas series with any element type, as returned by ``DataFrame``
    #: columns. The element type is open, so the annotation spells ``Any``;
    #: like the open argument list of ``MetricFn`` it is confined to this
    #: module (see the mypy override in ``pyproject.toml``).
    Series: TypeAlias = pd.Series[Any]
else:
    # pandas 3 removed runtime generic subscripting of Series.
    Series = pd.Series

#: A feature matrix in its normalized in-memory form.
Frame: TypeAlias = pd.DataFrame | Array

#: A target vector in its normalized in-memory form.
Target: TypeAlias = Series | Array

#: A feature matrix as accepted at the public entry points: a frame, a
#: shared-memory frame wrapped for multiprocessing, a NumPy array or a
#: nested sequence of numbers.
FrameInput: TypeAlias = Frame | SharedDataFrame | Sequence[Sequence[float]]

#: A target as accepted at the public entry points: a vector, a single-column
#: frame, a shared-memory frame or a sequence of numbers.
TargetInput: TypeAlias = Target | DataFrame | SharedDataFrame | Sequence[float]

#: A raw metric function: ``fn(y_true, y_pred, ...) -> float``. Individual
#: metrics may require extra keyword or positional arguments (e.g. the global
#: range of ``global_nrmse``), so the exact signature is metric-specific.
MetricFn: TypeAlias = Callable[..., float]

#: An sklearn-style scorer object called as ``scorer(estimator, X, y)``.
Scorer: TypeAlias = ScorerCallable

#: A JSON-serializable payload built inside the engine and handed to a
#: serializer. It is an output-only shape, never a public input contract, so
#: the heterogeneous value type is intentional.
JSONDict: TypeAlias = dict[str, object]

#: A mutable mapping of model or pipeline parameters assembled and updated
#: inside the engine.
Params: TypeAlias = dict[str, object]

#: A parameter mapping accepted at the public entry points. A ``Mapping`` is
#: covariant in the value type, so ``dict[str, int]`` and ``dict[str, float]``
#: are accepted; the engine copies it into a mutable :data:`Params`.
ParamsInput: TypeAlias = Mapping[str, object]


class TrainResult(TypedDict):
    """The return value of ``train_best_model``.

    At run time this is still a plain ``dict`` (JSON-serializable without a
    custom encoder); the ``TypedDict`` only adds static typing to the keys and
    their values. The always-present keys are required; the keys reported only
    for some runs are marked :data:`~typing.NotRequired`.

    Attributes:
        algorithm: The winning algorithm name.
        score: The winner's validation score in the metric's natural form.
        metric: The user-facing comparison metric name.
        params: The winner's best hyperparameters.
        model_path: The path the trained model was saved to.
        random_state: The engine seed of the run; ``None`` when the run is
            not reproducible.
        oof_score: The comparison metric on the final pipeline's pooled
            out-of-fold predictions (a diagnostic, optimistic estimate).
        n_repeats: The effective number of repeated validation splits.
        score_std: The spread of the winner's per-repeat scores.
        oof_score_std: The spread of the per-repeat ``oof_score`` values.
        n_trials_evaluated: The number of trials evaluated for the winner.
        additional_metrics: Informational metrics of the final model.
        holdout_score: The honest estimate on the reserved hold-out rows.
        bbc_score: The honest BBC-CV estimate when no hold-out is reserved.
        sanity_gate: Report sections of the Sanity Gate select steps by name.
        disqualified_algorithms: Disqualified algorithms mapped to reasons.
        complexity_guard: Report section of the adaptive complexity guard.
        ensemble: Report section of the experimental top-K ensemble.
    """

    algorithm: str
    score: float
    metric: str
    params: Params
    model_path: str
    random_state: int | None
    oof_score: NotRequired[float]
    n_repeats: NotRequired[int]
    score_std: NotRequired[float]
    oof_score_std: NotRequired[float]
    n_trials_evaluated: NotRequired[int]
    additional_metrics: NotRequired[dict[str, float]]
    holdout_score: NotRequired[float]
    bbc_score: NotRequired[float]
    sanity_gate: NotRequired[dict[str, JSONDict]]
    disqualified_algorithms: NotRequired[dict[str, str]]
    complexity_guard: NotRequired[JSONDict]
    ensemble: NotRequired[JSONDict]


@runtime_checkable
class Predictor(Protocol):
    """A fitted model that produces predictions for a feature matrix."""

    def predict(self, X: Frame) -> np.ndarray:
        """Return the prediction vector for ``X``."""
        ...  # pragma: no cover - protocol definition


class Estimator(Predictor, Protocol):
    """A model that can be fitted and then used for predictions."""

    def fit(self, X: Frame, y: Target, **kwargs: object) -> Self:
        """Fit the model on ``X`` and ``y`` and return the fitted model."""
        ...  # pragma: no cover - protocol definition


#: A callable that builds an unfitted estimator from parameters.
EstimatorFactory: TypeAlias = Callable[..., Estimator]
