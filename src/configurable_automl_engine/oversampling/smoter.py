"""SMOTER-style synthetic generation for a regression target.

Holds ``_SMOTERGenerator``: interpolation between a row and one of its
nearest neighbors, the target interpolated with the same weight, optionally
density-weighted. The module must not import the other oversampling modules.
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors

from configurable_automl_engine.common.types import Array, IntArray


class _SMOTERGenerator:
    """SMOTER-style synthetic sample generator for regression targets.

    imbalanced-learn does not expose the (row, neighbor, gap) triplets it
    uses internally, so the engine implements its own generator following the
    SMOTER scheme (Torgo et al.): for a synthetic sample between row ``i``
    and its neighbor ``n`` (from the same bin) with a random gap ``u`` in
    ``(0, 1)``, both the features and the target are interpolated:

    ``x = x_i + u * (x_n - x_i)`` and ``y = y_i + u * (y_n - y_i)``.

    Neighbors are found with ``NearestNeighbors`` within each bin, which
    keeps the synthetic targets honest: the interpolated ``y`` always lies
    strictly between the two parents' values instead of collapsing every
    synthetic row onto a bin midpoint.

    Categorical columns follow the SMOTENC rules: a category that differs
    between the two parents keeps the first parent's (row ``i``) value;
    a shared category is kept as is. The same rule is applied to the
    binary indicator columns (one-hot / hashing output, missing-value
    indicators, raw 0/1 flags): interpolating them would produce fractional
    levels (e.g. ``0.5``) that are not a valid category and may yield
    combinations of mutually exclusive categories, so an indicator column
    always keeps the first parent's value — the synthetic row carries a
    real category of one of its parents instead of an artificial blend.

    ``density_weighted=True`` switches the parent selection to the ADASYN
    scheme: the per-parent number of generated rows is proportional to its
    "density" — the share of k-NN neighbors (over the whole dataset) that
    belong to OTHER bins. Rows in sparse regions of the feature space are
    therefore copied more often than rows in dense regions, which visibly
    differs from the uniform random parent selection of SMOTE.
    """

    def __init__(
        self,
        *,
        random_state: int | None = None,
        categorical_features: list[int] | None = None,
        binary_indicator_features: list[int] | None = None,
        density_weighted: bool = False,
    ):
        """Initialize the generator.

        Args:
            random_state: Random seed for reproducibility.
            categorical_features: Indices of categorical
                columns; they are never interpolated (SMOTENC
                copy-from-first-parent rules apply instead).
            binary_indicator_features: Indices of binary indicator columns
                (one-hot / hashing output, missing-value indicators, raw
                0/1 flags); they are never interpolated either — the copy-
                from-first-parent rule of SMOTENC applies, so the synthetic
                rows keep valid indicator levels instead of fractional
                blends of mutually exclusive categories.
            density_weighted: Use ADASYN-style density weighting of
                the parent selection instead of uniform random choice.
        """
        self.random_state = random_state
        self.categorical_features = set(categorical_features or [])
        self.binary_indicator_features = set(binary_indicator_features or [])
        self.density_weighted = density_weighted

    def fit_resample(
        self,
        X: Array,
        y: Array,
        y_binned: Array,
        n_to_generate: dict[int, int],
    ) -> tuple[Array, Array]:
        """Generate ``n_to_generate[bin]`` synthetic rows per quantile bin.

        Args:
            X: Numeric (already encoded) feature matrix. Binary indicator
                columns (one-hot / hashing output, missing-value indicators,
                raw 0/1 flags) must be passed via
                ``binary_indicator_features`` so they are copied from the
                first parent instead of being interpolated.
            y: The real regression target values per row.
            y_binned: Quantile-bin code per row (``-1`` —
                missing target, never used as a synthetic parent).
            n_to_generate: Number of synthetic rows to
                create per bin code.

        Returns:
            tuple[Array, Array]: A pair of the stacked synthetic
                feature rows and the interpolated synthetic target values.
        """
        rng = np.random.RandomState(self.random_state)
        X_synth: list[Array] = []
        y_synth: list[Array] = []

        density = self._compute_density(X, y_binned)

        for _bin, n in n_to_generate.items():
            if n <= 0:
                continue
            mask = y_binned == _bin
            if mask.sum() < 2:
                continue
            bin_X = X[mask]
            bin_y = y[mask]
            n_bin = len(bin_X)
            k = min(5, n_bin - 1)
            nn = NearestNeighbors(n_neighbors=k + 1).fit(bin_X)
            neigh = nn.kneighbors(bin_X, return_distance=False)[:, 1:]
            # Rows with a k-NN query that returns no neighbor cannot be
            # synthesized (SMOTE contract: n_samples >= k_neighbors + 1).
            queryable = neigh.sum(axis=1) >= 1
            if not queryable.any():
                continue
            pool_idx = np.flatnonzero(queryable)
            density_in_bin = None if density is None else density[mask]
            rows = self._select_parents(rng, pool_idx, int(n), density_in_bin)
            new_X, new_y = self._generate_batch(rng, bin_X, bin_y, neigh, rows)
            X_synth.append(new_X)
            y_synth.append(new_y)
        if not X_synth:
            return np.empty((0, X.shape[1])), np.empty(0)
        return np.vstack(X_synth), np.concatenate(y_synth)

    def _compute_density(self, X: Array, y_binned: Array) -> Array | None:
        """Per-row share of cross-bin k-NN neighbors (ADASYN density).

        Rows whose neighborhood (over the whole dataset) is dominated by
        other bins are "harder" and receive proportionally more synthetic
        clones. Returns ``None`` when density weighting is disabled or the
        dataset is too small to form a neighborhood.
        """
        if not (self.density_weighted and len(X) >= 2):
            return None
        k_global = min(5, len(X) - 1)
        nn_global = NearestNeighbors(n_neighbors=k_global + 1).fit(X)
        neigh_global = nn_global.kneighbors(X, return_distance=False)[:, 1:]
        # Neighbor "belongs to another bin" when its bin differs from the
        # row's; missing-target rows (code -1) count as different.
        other = y_binned[neigh_global] != y_binned[:, None]
        return np.asarray(other.sum(axis=1) / k_global, dtype=float)

    def _select_parents(
        self,
        rng: np.random.RandomState,
        pool_idx: IntArray,
        n_gen: int,
        density_in_bin: Array | None,
    ) -> IntArray:
        """Choose the ``n_gen`` parent rows to interpolate from.

        Uniform random choice by default. With density weighting the bin's
        budget is distributed proportionally to each queryable parent's
        cross-bin density; when no queryable parent has a cross-bin neighbor
        (constant or well-separated features) it falls back to the uniform
        choice of SMOTE.
        """
        if self.density_weighted and density_in_bin is not None:
            parents_mask = np.zeros(len(density_in_bin), dtype=bool)
            parents_mask[pool_idx] = True
            w = density_in_bin[parents_mask]
            w_sum = w.sum()
            if w_sum > 0:
                counts = rng.multinomial(n_gen, np.asarray(w / w_sum, dtype=np.float64))
                return np.repeat(pool_idx, counts)
        chosen = rng.randint(0, len(pool_idx), size=n_gen)
        return pool_idx[chosen]

    def _generate_batch(
        self,
        rng: np.random.RandomState,
        bin_X: Array,
        bin_y: Array,
        neigh: IntArray,
        rows: IntArray,
    ) -> tuple[Array, Array]:
        """Interpolate ``rows`` with their nearest bin neighbor.

        The features and the target are interpolated with the same gap; the
        categorical and binary indicator columns keep the first parent's
        value (the SMOTENC rule) instead of a fractional blend.
        """
        neigh_chosen = neigh[rows, 0]
        gaps = rng.uniform(0.0, 1.0, size=len(rows)).reshape(-1, 1)
        feat_diff = bin_X[neigh_chosen] - bin_X[rows]
        new_X = bin_X[rows] + gaps * feat_diff
        # Categorical and binary indicator columns (one-hot / hashing
        # output, missing-value indicators, raw 0/1 flags): the SMOTENC
        # rule — a column differing between the parents keeps the first
        # parent's value. Interpolating an indicator would create
        # fractional levels ("0.5 red + 0.5 blue") that are not a valid
        # category and may combine mutually exclusive categories.
        copy_cols = self.categorical_features | self.binary_indicator_features
        if copy_cols:
            new_X = new_X.copy()
            for col in copy_cols:
                new_X[:, col] = bin_X[rows, col]
        new_y = bin_y[rows] + gaps.ravel() * (bin_y[neigh_chosen] - bin_y[rows])
        return new_X, new_y
