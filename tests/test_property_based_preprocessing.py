"""Property-based tests for the categorical encoders.

The encoders are fit on a training part and applied to unseen data, so the
invariants that must hold for any category distribution are:

1. ``FrequencyEncodingTransformer`` frequencies over the training categories
   sum to 1, known categories map to their frequency and unknown categories
   map to ``0.0``;
2. ``TargetEncodingTransformer`` maps known categories to their fitted
   statistics and unknown categories to the fallback value, never leaking a
   ``NaN``;
3. ``HashingEncodingTransformer`` is deterministic, produces a sparse matrix
   with one binary feature per input column and row, and hashes unknown
   categories without failing;
4. ``SplitCategoricalEncoder`` preserves the number of rows for every
   encoding strategy.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from configurable_automl_engine.preprocessing.encoders import (
    FrequencyEncodingTransformer,
    HashingEncodingTransformer,
    SplitCategoricalEncoder,
    TargetEncodingTransformer,
)

_ALPHABET = ["a", "b", "c", "d"]
_UNKNOWN = "zzz_unknown"


@st.composite
def _categorical_case(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Draw a training matrix and a disjoint evaluation matrix of categories."""
    n_cols = draw(st.integers(min_value=1, max_value=3))
    n_train = draw(st.integers(min_value=1, max_value=20))
    n_eval = draw(st.integers(min_value=1, max_value=20))
    train = np.asarray(
        [
            [draw(st.sampled_from(_ALPHABET)) for _ in range(n_cols)]
            for _ in range(n_train)
        ],
        dtype=object,
    )
    eval_categories = draw(st.sampled_from(_ALPHABET + [_UNKNOWN]))
    eval_matrix = np.full((n_eval, n_cols), eval_categories, dtype=object)
    return train, eval_matrix


# ──────────────────────────────────────────────────────────────────────────────
#  FrequencyEncodingTransformer
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(case=_categorical_case())
def test_frequency_encoding_sums_to_one(case: tuple[np.ndarray, np.ndarray]) -> None:
    """Training-category frequencies sum to 1 for every column."""
    train, _eval = case
    transformer = FrequencyEncodingTransformer().fit(train)

    assert len(transformer.frequencies_) == train.shape[1]
    for frequencies in transformer.frequencies_:
        assert sum(frequencies.values()) == pytest.approx(1.0, rel=1e-9, abs=1e-12)


@settings(max_examples=100)
@given(case=_categorical_case())
def test_frequency_encoding_known_categories(case: tuple[np.ndarray, np.ndarray]) -> None:
    """A known category maps to exactly its fitted frequency."""
    train, _eval = case
    transformer = FrequencyEncodingTransformer().fit(train)

    out = transformer.transform(train)

    assert out.shape == train.shape
    for col, frequencies in enumerate(transformer.frequencies_):
        for row in range(train.shape[0]):
            assert out[row, col] == frequencies[train[row, col]]


@settings(max_examples=100)
@given(case=_categorical_case())
def test_frequency_encoding_unknown_is_zero(case: tuple[np.ndarray, np.ndarray]) -> None:
    """Unknown categories are mapped to ``0.0`` (documented fallback)."""
    train, eval_matrix = case
    transformer = FrequencyEncodingTransformer().fit(train)
    eval_matrix[:] = _UNKNOWN

    out = transformer.transform(eval_matrix)

    assert out.shape == eval_matrix.shape
    assert np.all(out == 0.0)


# ──────────────────────────────────────────────────────────────────────────────
#  TargetEncodingTransformer
# ──────────────────────────────────────────────────────────────────────────────


@st.composite
def _target_case(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray]:
    """Draw a training matrix and a target vector with non-constant values."""
    n_cols = draw(st.integers(min_value=1, max_value=2))
    n_rows = draw(st.integers(min_value=2, max_value=20))
    train = np.asarray(
        [
            [draw(st.sampled_from(_ALPHABET)) for _ in range(n_cols)]
            for _ in range(n_rows)
        ],
        dtype=object,
    )
    y = np.asarray(
        draw(
            st.lists(
                st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
                min_size=n_rows,
                max_size=n_rows,
            )
        ),
        dtype=float,
    )
    return train, y


@settings(max_examples=100)
@given(case=_target_case())
def test_target_encoding_known_and_unknown(
    case: tuple[np.ndarray, np.ndarray],
) -> None:
    """Known categories map to their statistics; unknowns to the fallback."""
    train, y = case
    transformer = TargetEncodingTransformer().fit(train, y)

    known = transformer.transform(train)
    assert known.shape == train.shape
    assert np.all(np.isfinite(known))
    for col, stats in enumerate(transformer.statistics_):
        for row in range(train.shape[0]):
            assert known[row, col] == pytest.approx(stats[train[row, col]])

    unknown_matrix = np.full_like(train, _UNKNOWN)
    unknown = transformer.transform(unknown_matrix)
    assert np.allclose(unknown, transformer.fallback_)


@settings(max_examples=50)
@given(case=_target_case())
def test_target_encoding_requires_target(case: tuple[np.ndarray, np.ndarray]) -> None:
    """Fitting without a target is rejected with ``ValueError``."""
    train, _y = case
    with pytest.raises(ValueError):
        TargetEncodingTransformer().fit(train, None)


# ──────────────────────────────────────────────────────────────────────────────
#  HashingEncodingTransformer
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=100)
@given(
    case=_categorical_case(),
    n_components=st.integers(min_value=1, max_value=8),
    random_state=st.integers(min_value=0, max_value=10_000),
)
def test_hashing_encoding_shape_and_binarity(
    case: tuple[np.ndarray, np.ndarray],
    n_components: int,
    random_state: int,
) -> None:
    """The output is sparse, has the right shape, and one set bit per column."""
    train, _eval = case
    transformer = HashingEncodingTransformer(
        n_components=n_components, random_state=random_state
    ).fit(train)

    out = transformer.transform(train)

    assert out.shape == (train.shape[0], train.shape[1] * n_components)
    # Each input column sets exactly one binary feature per row.
    row_sums = np.asarray(out.sum(axis=1)).reshape(-1)
    assert np.allclose(row_sums, train.shape[1])
    assert set(np.unique(out.toarray()).tolist()) <= {0.0, 1.0}


@settings(max_examples=100)
@given(
    case=_categorical_case(),
    n_components=st.integers(min_value=1, max_value=8),
    random_state=st.integers(min_value=0, max_value=10_000),
)
def test_hashing_encoding_is_deterministic(
    case: tuple[np.ndarray, np.ndarray],
    n_components: int,
    random_state: int,
) -> None:
    """Two transforms of the same data with the same seed are identical."""
    train, _eval = case
    transformer = HashingEncodingTransformer(
        n_components=n_components, random_state=random_state
    ).fit(train)

    first = transformer.transform(train).toarray()
    second = transformer.transform(train).toarray()

    np.testing.assert_array_equal(first, second)


@settings(max_examples=50)
@given(n_components=st.integers(min_value=1, max_value=8))
def test_hashing_encoding_unknown_categories_do_not_fail(n_components: int) -> None:
    """Unseen categories hash deterministically instead of raising."""
    train = np.asarray([["a"], ["b"], ["c"]], dtype=object)
    transformer = HashingEncodingTransformer(n_components=n_components).fit(train)
    unknown = np.asarray([[f"u{index}"] for index in range(5)], dtype=object)

    out = transformer.transform(unknown)

    assert out.shape == (5, n_components)
    assert np.asarray(out.sum(axis=1)).reshape(-1).tolist() == [1.0] * 5


# ──────────────────────────────────────────────────────────────────────────────
#  SplitCategoricalEncoder
# ──────────────────────────────────────────────────────────────────────────────


@settings(max_examples=50)
@given(case=_categorical_case(), strategy=st.sampled_from(["frequency", "ordinal"]))
def test_split_encoder_preserves_rows(
    case: tuple[np.ndarray, np.ndarray], strategy: str
) -> None:
    """Encoding never changes the number of rows of the input matrix."""
    train, _eval = case
    encoder = SplitCategoricalEncoder(encoding=strategy)  # type: ignore[arg-type]

    encoded = encoder.fit_transform(train)
    transformed = encoder.transform(train)

    assert encoded.shape[0] == train.shape[0]
    assert transformed.shape[0] == train.shape[0]
