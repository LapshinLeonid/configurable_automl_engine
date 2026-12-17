"""Feature selector for reducing the feature space.

Implements :class:`FeatureSelector` — a standalone sklearn transformer with
four selection algorithms. The configuration models live in
:mod:`automl_contracts.feature_selection`; this module re-exports them and
keeps the sklearn transformer implementation.
"""

from __future__ import annotations

from functools import partial
from typing import Protocol, cast

import numpy as np
from automl_contracts.feature_selection import (
    FeatureSelectionCfg,
    FeatureSelectionMethod,
    FeatureSelectionMode,
)
from scipy import sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.feature_selection import (
    SelectFromModel,
    SelectPercentile,
    VarianceThreshold,
    f_regression,
    mutual_info_regression,
)
from sklearn.utils.sparsefuncs import mean_variance_axis
from sklearn.utils.validation import check_array, check_is_fitted, check_X_y

from configurable_automl_engine.common.types import (
    Array,
    BoolArray,
    DataFrame,
    Frame,
    IntArray,
    NamesArray,
    SparseMatrix,
    Target,
)

__all__ = [
    "FeatureSelectionCfg",
    "FeatureSelectionMethod",
    "FeatureSelectionMode",
    "FeatureSelector",
]

_VALID_METHODS: tuple[str, ...] = (
    "importance",
    "percentile",
    "mutual_info",
    "variance",
)

# Methods that require the target y during fit().
_TARGET_METHODS: tuple[str, ...] = ("importance", "percentile", "mutual_info")


def _as_fittable_selector(value: object) -> _FittableSelector:
    """Narrow an untyped value to the minimal selector interface."""
    return cast(_FittableSelector, value)


def _as_csr_float64(value: object) -> sp.csr_matrix[np.float64]:
    """Narrow a sparse value to the CSR float64 view required for indexing."""
    return cast("sp.csr_matrix[np.float64]", value)


def _as_sparse_matrix(value: object) -> SparseMatrix:
    """Narrow an untyped value to the supported sparse matrix type."""
    return cast(SparseMatrix, value)


class _FittableSelector(Protocol):
    """Minimal interface of the sklearn base selectors used here."""

    def fit(self, X: object, y: object = None) -> object:
        """Fit the selector on ``X`` and ``y``."""
        ...  # pragma: no cover - protocol definition

    def get_support(self) -> BoolArray:
        """Return the boolean mask of the selected features."""
        ...  # pragma: no cover - protocol definition


class _ImportanceSelector(Protocol):
    """A fitted selector exposing the wrapped estimator."""

    estimator_: object


class _ScoresSelector(Protocol):
    """A fitted selector exposing per-feature scores."""

    scores_: Array


class _VariancesSelector(Protocol):
    """A fitted selector exposing per-feature variances."""

    variances_: Array


class _ImportanceEstimator(Protocol):
    """A fitted estimator exposing feature importances."""

    feature_importances_: Array


def _importance_scores(selector: object) -> Array:
    """Return the tree feature importances of a fitted selector."""
    estimator = cast(_ImportanceSelector, selector).estimator_
    return np.asarray(
        cast(_ImportanceEstimator, estimator).feature_importances_, dtype=float
    )


def _selector_scores(selector: object) -> Array:
    """Return the per-feature scores of a fitted selector."""
    return np.asarray(cast(_ScoresSelector, selector).scores_, dtype=float)


def _selector_variances(selector: object) -> Array:
    """Return the per-feature variances of a fitted selector."""
    return np.asarray(cast(_VariancesSelector, selector).variances_, dtype=float)


class FeatureSelector(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Reduce the feature space with one of several backends.

    Selects features according to the chosen algorithm (``method``),
    preserves the matrix type on transform (dense / sparse / DataFrame) and
    protects the pipeline from an empty feature space:

    * if the number of input features ``P <= min_features``, the transformer
      works in passthrough mode (no selection is performed);
    * if the base selector picks ``K < min_features`` features (including
      ``K = 0``), the ``support_`` mask forcibly activates the
      ``top-min(min_features, P)`` features with the highest scores
      (importances / scores / variances).

    Args:
        method: Selection algorithm: ``'importance'`` (tree importances),
            ``'percentile'`` (regression f-statistics), ``'mutual_info'``
            (mutual information, non-linear dependencies) or ``'variance'``
            (variance threshold).
        percentile: Percentage of features kept by the ``'percentile'`` and
            ``'mutual_info'`` methods (``0 < percentile <= 100``).
        min_features: Absolute lower bound on the number of kept features
            (``>= 1``). When ``P <= min_features`` no selection is performed.
        variance_threshold: Variance threshold for the ``'variance'``
            method: columns with variance ``<= threshold`` are dropped.
        n_estimators: Number of trees in ``ExtraTreesRegressor`` for the
            ``'importance'`` method.
        random_state: Random seed for reproducibility (``'importance'`` and
            ``'mutual_info'``).

    Attributes:
        support_: Boolean mask of selected features of length
            ``n_features`` (available after ``fit``).
        n_selected_: Number of selected features.
        base_selector_: Fitted sklearn base selector or ``None`` in
            passthrough mode.
        n_features_in_: Number of input features.
        feature_names_in_: Column names (for ``pd.DataFrame`` input).
    """

    support_: BoolArray

    def __init__(
        self,
        method: str = "importance",
        percentile: float = 50.0,
        min_features: int = 2,
        variance_threshold: float = 0.0,
        n_estimators: int = 50,
        random_state: int | None = 42,
    ) -> None:
        self.method = method
        self.percentile = percentile
        self.min_features = min_features
        self.variance_threshold = variance_threshold
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.base_selector_: _FittableSelector | None = None

    def fit(self, X: Frame | SparseMatrix, y: Target | None = None) -> FeatureSelector:
        """Fit the selector on the training data.

        Args:
            X: Feature matrix ``(n_samples, n_features)``. Supports
                ``np.ndarray``, ``pd.DataFrame`` and sparse
                ``scipy.sparse`` matrices (``csr_matrix`` and others).
            y: Target variable. Required for the ``'importance'``,
                ``'percentile'`` and ``'mutual_info'`` methods; ignored for
                ``'variance'``.

        Returns:
            The fitted transformer (``self``). Selected features are
            available through :meth:`get_support` / the ``support_``
            attribute.

        Raises:
            ValueError: If the ``method`` is unknown, ``y`` is missing for
                methods that require the target, or
                ``percentile``/``min_features``/``variance_threshold``/
                ``n_estimators`` are invalid.
        """
        self._validate_params(y)

        if y is None:
            X_arr = check_array(X, accept_sparse=True, dtype="numeric")
            y_arr = None
        else:
            X_arr, y_arr = check_X_y(X, y, accept_sparse=True, dtype="numeric")

        self.n_features_in_ = X_arr.shape[1]
        self._record_feature_names(X)

        n_features = X_arr.shape[1]

        # Edge case: P <= min_features -> passthrough without selection.
        if n_features <= self.min_features:
            self.support_ = np.ones(n_features, dtype=bool)
            self.n_selected_ = n_features
            self.base_selector_ = None
            return self

        # sklearn treats the features of sparse matrices as discrete, and
        # mutual_info_regression fails with a cryptic error on continuous
        # values — raise a clear message beforehand.
        if self.method == "mutual_info" and sp.issparse(X_arr):
            _validate_sparse_mutual_info(_as_sparse_matrix(X_arr))

        if self.method == "variance":
            support, k_selected = self._fit_variance(X_arr, n_features)
        else:
            if y_arr is None:
                raise ValueError(
                    "Target-based feature selection requires a target vector."
                )
            support, k_selected = self._fit_target_based(X_arr, y_arr, n_features)

        self.support_ = support
        self.n_selected_ = k_selected
        return self

    def _validate_params(self, y: Target | None) -> None:
        """Validate the constructor parameters and the target requirement.

        Raises:
            ValueError: If a parameter is out of bounds or ``y`` is missing
                for a target-based method.
        """
        if self.method not in _VALID_METHODS:
            raise ValueError(
                f"Unknown method: {self.method!r}. Expected one of {_VALID_METHODS}."
            )
        if self.method in _TARGET_METHODS and y is None:
            raise ValueError(f"Method {self.method!r} requires y during fit().")
        if self.min_features < 1:
            raise ValueError(f"min_features must be >= 1, got {self.min_features}.")
        if not 0.0 < self.percentile <= 100.0:
            raise ValueError(f"percentile must be in (0, 100], got {self.percentile}.")
        if self.variance_threshold < 0.0:
            raise ValueError(
                f"variance_threshold must be >= 0.0, got {self.variance_threshold}."
            )
        if self.n_estimators < 1:
            raise ValueError(f"n_estimators must be >= 1, got {self.n_estimators}.")

    def _record_feature_names(self, X: Frame | SparseMatrix) -> None:
        """Record the input column names, dropping stale ones on refit."""
        columns = getattr(X, "columns", None)
        if columns is not None:
            self.feature_names_in_ = np.asarray(list(columns), dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_

    def _fit_variance(
        self, X_arr: Array | SparseMatrix, n_features: int
    ) -> tuple[BoolArray, int]:
        """Fit the ``'variance'`` branch, handling the ``K = 0`` edge case.

        ``VarianceThreshold.fit`` raises ``ValueError`` when no feature
        exceeds the threshold (all columns are dropped). Such a situation is
        handled routinely by ``min_features_guard``: variances are computed
        beforehand **with the same algorithm sklearn uses** (see
        :func:`_compute_variances`), so the decision about calling
        ``VarianceThreshold`` always matches its own, and the crash is
        impossible. On an empty selection the guard immediately activates
        the ``top-min(min_features, P)`` features with the largest variance.
        """
        variances = _compute_variances(X_arr)
        if np.any(variances > self.variance_threshold):
            selector = self._build_selector()
            selector.fit(X_arr)
            self.base_selector_ = selector
            support = np.asarray(selector.get_support(), dtype=bool)
            k_selected = int(np.count_nonzero(support))
            if k_selected < self.min_features:
                support, k_selected = self._apply_guard(
                    self._extract_scores(selector), n_features
                )
        else:
            self.base_selector_ = None
            support, k_selected = self._apply_guard(variances, n_features)
        return support, k_selected

    def _fit_target_based(
        self,
        X_arr: Array | SparseMatrix,
        y_arr: Array,
        n_features: int,
    ) -> tuple[BoolArray, int]:
        """Fit the target-based branches (importance/percentile/mutual_info)."""
        selector = self._build_selector()
        selector.fit(X_arr, y_arr)
        self.base_selector_ = selector
        support = np.asarray(selector.get_support(), dtype=bool)
        k_selected = int(np.count_nonzero(support))
        if k_selected < self.min_features:
            scores = self._extract_scores(selector)
            support, k_selected = self._apply_guard(scores, n_features)
        return support, k_selected

    def _build_selector(self) -> _FittableSelector:
        """Create the sklearn base selector for the chosen method.

        The method is already validated in :meth:`fit`, so this branch is
        unreachable for invalid values.
        """
        if self.method == "importance":
            return _as_fittable_selector(
                SelectFromModel(
                    ExtraTreesRegressor(
                        n_estimators=self.n_estimators,
                        random_state=self.random_state,
                    ),
                    threshold="mean",
                )
            )
        if self.method == "percentile":
            return _as_fittable_selector(
                SelectPercentile(score_func=f_regression, percentile=self.percentile),
            )
        if self.method == "mutual_info":
            # The seed fixes the stochasticity of the kNN mutual-information
            # estimate.
            score_func = partial(mutual_info_regression, random_state=self.random_state)
            return _as_fittable_selector(
                SelectPercentile(score_func=score_func, percentile=self.percentile),
            )
        if self.method == "variance":
            return _as_fittable_selector(
                VarianceThreshold(threshold=self.variance_threshold),
            )
        raise AssertionError(
            f"Unreachable: method {self.method!r} must be validated in fit()."
        )

    def _extract_scores(self, selector: object) -> Array:
        """Extract feature scores from the fitted sklearn base selector."""
        if self.method == "importance":
            return _importance_scores(selector)
        if self.method in ("percentile", "mutual_info"):
            return _selector_scores(selector)
        if self.method == "variance":
            return _selector_variances(selector)
        raise AssertionError(
            f"Unreachable: method {self.method!r} must be validated in fit()."
        )

    def _apply_guard(self, scores: Array, n_features: int) -> tuple[BoolArray, int]:
        """Forcibly activate the ``top-min(min_features, P)`` features.

        Returns:
            Tuple ``(support_, n_selected)``: a boolean mask with exactly
            ``min(min_features, P)`` active positions.
        """
        top_k = min(self.min_features, n_features)
        top_indices = _top_indices(scores, top_k)
        support = np.zeros(n_features, dtype=bool)
        support[top_indices] = True
        return support, int(np.count_nonzero(support))

    def transform(self, X: Frame | SparseMatrix) -> Array | SparseMatrix | DataFrame:
        """Reduce the feature space according to the fitted ``support_`` mask.

        The matrix type is preserved: ``np.ndarray`` -> ``np.ndarray``,
        ``scipy.sparse`` -> ``scipy.sparse`` (slice ``X[:, support_]``
        without ``.toarray()``), ``pd.DataFrame`` -> ``pd.DataFrame``.

        Args:
            X: Feature matrix ``(n_samples, n_features)`` of the same type
                as used during ``fit``.

        Returns:
            A matrix of the same type with the columns selected in
            :meth:`fit`.

        Raises:
            sklearn.exceptions.NotFittedError: If the transformer is not
                fitted.
            ValueError: If the number of columns of ``X`` does not match the
                training one, or the column names of a ``pd.DataFrame`` do
                not match ``feature_names_in_``.
        """
        check_is_fitted(self, attributes=["support_"])
        n_input = X.shape[1]
        if n_input != len(self.support_):
            raise ValueError(
                f"X has {n_input} features, but FeatureSelector was fitted "
                f"with {len(self.support_)} features."
            )
        if isinstance(X, DataFrame):
            # Name verification, like in sklearn: with the same number of
            # columns but a different order, a positional slice would
            # silently take the wrong features.
            if hasattr(self, "feature_names_in_") and list(X.columns) != list(
                self.feature_names_in_
            ):
                raise ValueError(
                    "The feature names of the input DataFrame do not match "
                    "those seen during fit. Expected "
                    f"{list(self.feature_names_in_)}, got {list(X.columns)}."
                )
            return X.iloc[:, self.support_]
        if sp.issparse(X):
            # Slicing is done in CSR (COO does not support indexing), then
            # the result is converted back to the original format:
            # CSR -> CSR, CSC -> CSC, COO -> COO etc. Without .toarray():
            # no dense copy is created (prevents OOM). scipy-stubs do not
            # type indexing and dynamic to<format> for SparseABC — Any.
            sparse_X = _as_csr_float64(X)
            sliced = sparse_X.tocsr()[:, self.support_]
            return _as_sparse_matrix(getattr(sliced, "to" + sparse_X.format)())
        return np.asarray(X)[:, self.support_]

    def get_support(self, indices: bool = False) -> BoolArray | Array:
        """Return the mask (or the indices) of the selected features.

        Args:
            indices: If ``True``, return the indices of the selected
                features instead of the boolean mask.

        Returns:
            A boolean array of length ``n_features`` or an integer array of
            indices of the selected features.
        """
        check_is_fitted(self, attributes=["support_"])
        if indices:
            return np.flatnonzero(self.support_)
        return self.support_.copy()

    def get_feature_names_out(self, input_features: object = None) -> NamesArray:
        """Return the names of the output (selected) features.

        Args:
            input_features: Names of the input features. When ``None``, the
                names saved in :meth:`fit` for ``pd.DataFrame``
                (``feature_names_in_``) are used, or positional names
                ``x0...xN`` otherwise.

        Returns:
            An array of names of the selected features only.

        Raises:
            ValueError: If the length of ``input_features`` does not match
                the number of input features.
        """
        check_is_fitted(self, attributes=["support_"])
        n_features = len(self.support_)
        if input_features is None and hasattr(self, "feature_names_in_"):
            input_features = self.feature_names_in_
        if input_features is None:
            names: NamesArray = np.asarray(
                [f"x{i}" for i in range(n_features)], dtype=object
            )
        else:
            features: NamesArray = np.asarray(input_features, dtype=object)
            if len(features) != n_features:
                raise ValueError(
                    f"input_features has {len(features)} elements, "
                    f"expected {n_features}."
                )
            names = features
        return names[self.support_]


def _compute_variances(X_arr: Frame | SparseMatrix) -> Array:
    """Compute the variance of each column the same way ``VarianceThreshold`` does.

    For sparse matrices, ``sklearn.utils.sparsefuncs.mean_variance_axis``
    is used after converting to ``csc float64`` — exactly what
    ``VarianceThreshold.fit`` does internally
    (``accept_sparse='csc', dtype=np.float64``). For dense input, ``np.var``
    on a ``float64`` copy.

    Why the ``E[x^2] - E[x]^2`` formula cannot be used: on sparse input it
    produces noisy non-zero "variances" of the order ``1e-14`` for constant
    columns (precision loss when summing squares in ``scipy.sparse.mean``),
    so the precomputation diverges from sklearn's own computation:
    ``VarianceThreshold.fit`` raises ``ValueError`` ("No feature in X meets
    the variance threshold") instead of triggering the
    ``min_features_guard``.
    """
    if sp.issparse(X_arr):
        # First tocsc(), then float64 — as in _validate_data of
        # VarianceThreshold. scipy-stubs do not type tocsc for SparseABC —
        # cast to Any.
        X_csc = _as_csr_float64(X_arr).tocsc().astype(np.float64)
        _, variances = mean_variance_axis(X_csc, axis=0)
        return np.asarray(variances, dtype=float).ravel()
    X_dense: Array = np.asarray(X_arr, dtype=np.float64)
    return np.asarray(np.var(X_dense, axis=0), dtype=float)


def _top_indices(scores: Array, k: int) -> IntArray:
    """Return the indices of the ``k`` features with the highest scores.

    Non-numeric scores (NaN) are treated as ``-inf`` (they cannot enter the
    top). Ties are resolved stably by index (``argsort(kind='stable')`` in
    descending order): with equal scores the lowest indices survive, so the
    result is deterministic even for fully equal scores (for example, zero
    variances of all-constant columns).
    """
    safe = np.where(np.isfinite(scores), scores, -np.inf)
    if k >= safe.shape[0]:
        return np.arange(safe.shape[0], dtype=int)
    # Descending argsort with stable sorting: on equal scores the lowest
    # indices come first (deterministic tie-break).
    return np.argsort(-safe, kind="stable")[:k]


def _validate_sparse_mutual_info(X_arr: SparseMatrix) -> None:
    """Check that the sparse input for ``mutual_info`` is discrete.

    sklearn treats all features of sparse matrices as discrete
    (``discrete_features='auto'`` -> ``True`` for sparse), and
    ``mutual_info_regression`` fails on continuous values with a cryptic
    error (an empty sample in the kNN estimate). Instead, a clear
    ``ValueError`` is raised demanding integer-valued features."""
    csr = _as_csr_float64(X_arr)
    data = csr.data
    if np.issubdtype(csr.dtype, np.integer):
        return
    if np.all(np.isfinite(data)) and np.all(data == np.trunc(data)):
        return
    raise ValueError(
        "Method 'mutual_info' requires discrete (integer-valued) features "
        "for sparse input: sklearn treats all features of sparse matrices "
        "as discrete, and continuous values break the kNN-based mutual "
        "information estimation."
    )
