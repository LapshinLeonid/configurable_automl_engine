"""Unit tests for the standalone Winsorizer transformer (preprocessing.outliers)."""

from __future__ import annotations

import logging
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import NotFittedError
from sklearn.utils.estimator_checks import check_estimator
from sklearn.utils.validation import check_is_fitted

from configurable_automl_engine.preprocessing import Winsorizer
from configurable_automl_engine.preprocessing.outliers import (
    reset_small_sample_warnings,
)


@pytest.fixture(autouse=True)
def _reset_small_sample_warnings() -> None:
    """Reset the warn-once state of the small-sample WARNING around each test."""
    reset_small_sample_warnings()

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _quantile_reference(
    column: np.ndarray, q_lo: float, q_hi: float
) -> tuple[float, float]:
    """NumPy reference bounds for the 'quantile' method."""
    return (
        float(np.nanquantile(column, q_lo)),
        float(np.nanquantile(column, q_hi)),
    )


def _iqr_reference(column: np.ndarray, multiplier: float) -> tuple[float, float]:
    """NumPy reference bounds for the 'iqr' method."""
    q1 = np.nanquantile(column, 0.25)
    q3 = np.nanquantile(column, 0.75)
    iqr = q3 - q1
    return float(q1 - multiplier * iqr), float(q3 + multiplier * iqr)


# ---------------------------------------------------------------------------
# Bounds match a NumPy reference
# ---------------------------------------------------------------------------


@pytest.mark.mutation
def test_bounds_match_numpy_reference_quantile():
    """The 'quantile' bounds equal a direct np.nanquantile computation."""
    rng = np.random.RandomState(42)
    X = rng.normal(size=(200, 3))
    X[5, 1] = np.nan
    X[10, 2] = np.nan
    X[11, 2] = np.nan

    wins = Winsorizer(method="quantile", lower_quantile=0.05, upper_quantile=0.95)
    wins.fit(X)

    for col in range(3):
        ref_lo, ref_hi = _quantile_reference(X[:, col], 0.05, 0.95)
        assert wins.lower_bounds_[col] == pytest.approx(ref_lo)
        assert wins.upper_bounds_[col] == pytest.approx(ref_hi)


@pytest.mark.mutation
def test_bounds_match_numpy_reference_iqr():
    """The 'iqr' bounds equal the Q1 - k*IQR / Q3 + k*IQR reference."""
    rng = np.random.RandomState(0)
    X = rng.normal(size=(150, 2)) * [1.0, 100.0]

    wins = Winsorizer(method="iqr", iqr_multiplier=1.5)
    wins.fit(X)

    for col in range(2):
        ref_lo, ref_hi = _iqr_reference(X[:, col], 1.5)
        assert wins.lower_bounds_[col] == pytest.approx(ref_lo)
        assert wins.upper_bounds_[col] == pytest.approx(ref_hi)


# ---------------------------------------------------------------------------
# NaN handling
# ---------------------------------------------------------------------------


def test_transform_preserves_nan():
    """NaN values pass through transform unchanged."""
    X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0], [5.0, 50.0]])
    wins = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)
    wins.fit(X)

    X_nan = np.array([[np.nan, 1.0], [2.0, np.nan], [np.nan, np.nan]])
    out = wins.transform(X_nan)

    assert np.isnan(out).sum() == 4
    np.testing.assert_array_equal(np.isnan(out), np.isnan(X_nan))


def test_all_nan_column_passes_through_unchanged():
    """An all-NaN column gets (-inf, +inf) bounds and its NaN survives."""
    X = np.array(
        [[1.0, np.nan], [2.0, np.nan], [3.0, np.nan], [4.0, np.nan], [5.0, np.nan]]
    )
    wins = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)
    wins.fit(X)

    assert wins.lower_bounds_[1] == -np.inf
    assert wins.upper_bounds_[1] == np.inf

    out = wins.transform(X)
    assert np.isnan(out[:, 1]).all()


# ---------------------------------------------------------------------------
# Collapsed columns
# ---------------------------------------------------------------------------


def test_collapsed_column_not_clipped_and_warning(caplog):
    """A constant column is widened to (-inf, +inf) and produces one WARNING."""
    X = np.array([[1.0, 7.0], [2.0, 7.0], [3.0, 7.0], [4.0, 7.0], [100.0, 7.0]])
    wins = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)

    with caplog.at_level(
        logging.WARNING, logger="configurable_automl_engine.preprocessing.outliers"
    ):
        wins.fit(X)

    assert wins.lower_bounds_[1] == -np.inf
    assert wins.upper_bounds_[1] == np.inf

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "column_1" in warnings[0].getMessage()


def test_collapsed_named_column_warning_uses_name(caplog):
    """With DataFrame input the WARNING names the collapsed column by name."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "flat": [5.0, 5.0, 5.0, 5.0]})
    wins = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)

    with caplog.at_level(
        logging.WARNING, logger="configurable_automl_engine.preprocessing.outliers"
    ):
        wins.fit(df)

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "flat" in warnings[0].getMessage()

    # The constant column is not clipped even for out-of-range values.
    out = wins.transform(pd.DataFrame({"a": [0.0, 9.0], "flat": [1e9, -1e9]}))
    assert np.allclose(out[:, 1], [1e9, -1e9])


# ---------------------------------------------------------------------------
# Clipping behaviour
# ---------------------------------------------------------------------------


def test_values_beyond_fitted_range_are_clipped():
    """transform clips values outside the interval learned in fit."""
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    wins = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)
    wins.fit(X)
    lo, hi = wins.lower_bounds_[0], wins.upper_bounds_[0]

    out = wins.transform(np.array([[-10.0], [2.0], [100.0]]))
    assert out[0, 0] == lo
    assert out[1, 0] == 2.0
    assert out[2, 0] == hi


def test_transform_returns_float_ndarray_and_counts(caplog):
    """transform returns a float ndarray and logs a DEBUG summary."""
    X = np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    wins = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)
    wins.fit(X)

    with caplog.at_level(
        logging.DEBUG, logger="configurable_automl_engine.preprocessing.outliers"
    ):
        out = wins.transform(np.array([[1.0], [2.0], [3.0]]))

    assert isinstance(out, np.ndarray)
    assert out.dtype == np.float64
    assert out.shape == (3, 1)

    debug = [r for r in caplog.records if r.levelno == logging.DEBUG]
    assert debug, "expected a DEBUG log record from transform"


@pytest.mark.mutation
def test_get_last_clip_counts():
    """Per-column clip counts are reported for a DataFrame and an ndarray."""
    df = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [10.0, 20.0, 30.0, 40.0, 50.0]}
    )
    wins = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)
    wins.fit(df)

    counts = wins.get_last_clip_counts(
        pd.DataFrame({"a": [0.0, 2.0], "b": [1e9, 20.0]})
    )
    assert counts == {"a": 1, "b": 1}

    X = np.arange(10, dtype=float).reshape(5, 2)
    wins2 = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)
    wins2.fit(X)
    counts2 = wins2.get_last_clip_counts(np.array([[100.0, 100.0], [-100.0, 4.5]]))
    assert counts2 == {"column_0": 2, "column_1": 1}


# ---------------------------------------------------------------------------
# Input formats
# ---------------------------------------------------------------------------


def test_dataframe_and_ndarray_same_output():
    """DataFrame and ndarray inputs produce the same clipped output."""
    rng = np.random.RandomState(7)
    X = rng.normal(size=(100, 3))
    df = pd.DataFrame(X, columns=["x1", "x2", "x3"])

    wins_arr = Winsorizer().fit(X)
    wins_df = Winsorizer().fit(df)

    out_arr = wins_arr.transform(X)
    out_df = wins_df.transform(df)
    np.testing.assert_allclose(out_arr, out_df)


@pytest.mark.mutation
def test_feature_names_in_and_get_feature_names_out():
    """A DataFrame fit records feature_names_in_; one input maps to one output."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0], "b": [4.0, 3.0, 2.0, 1.0]})
    wins = Winsorizer().fit(df)

    assert list(wins.feature_names_in_) == ["a", "b"]
    assert wins.n_features_in_ == 2
    from_fit = wins.get_feature_names_out()
    from_input = wins.get_feature_names_out(["a", "b"])
    np.testing.assert_array_equal(from_fit, ["a", "b"])
    np.testing.assert_array_equal(from_input, ["a", "b"])
    # The output names are always an object-dtype array, whether they come
    # from ``feature_names_in_`` or from an explicit ``input_features``.
    assert from_fit.dtype == object
    assert from_input.dtype == object


@pytest.mark.mutation
def test_get_feature_names_out_ndarray_positional():
    """Without names, get_feature_names_out returns positional x<i> names."""
    X = np.arange(6, dtype=float).reshape(3, 2)
    wins = Winsorizer().fit(X)
    names = wins.get_feature_names_out()
    np.testing.assert_array_equal(names, ["x0", "x1"])
    assert names.dtype == object


@pytest.mark.mutation
def test_get_feature_names_out_length_mismatch():
    """A wrong-length input_features raises ValueError."""
    X = np.arange(6, dtype=float).reshape(3, 2)
    wins = Winsorizer().fit(X)
    with pytest.raises(ValueError, match="input_features"):
        wins.get_feature_names_out(["only_one"])


@pytest.mark.mutation
def test_transform_not_fitted_raises():
    """transform before fit raises NotFittedError."""
    wins = Winsorizer()
    with pytest.raises(NotFittedError):
        wins.transform(np.array([[1.0]]))


@pytest.mark.mutation
def test_transform_column_mismatch_raises():
    """transform rejects a column count different from fit."""
    X = np.arange(10, dtype=float).reshape(5, 2)
    wins = Winsorizer().fit(X)
    with pytest.raises(ValueError, match="but Winsorizer is expecting"):
        wins.transform(np.arange(5, dtype=float).reshape(5, 1))


# ---------------------------------------------------------------------------
# Pickle round-trip
# ---------------------------------------------------------------------------


def test_pickle_round_trip():
    """A fitted Winsorizer survives pickle round-trip with identical output."""
    df = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 100.0],
            "b": [10.0, 20.0, 30.0, 40.0, np.nan],
        }
    )
    wins = Winsorizer(method="quantile", lower_quantile=0.1, upper_quantile=0.9)
    wins.fit(df)

    restored = pickle.loads(pickle.dumps(wins))
    np.testing.assert_allclose(restored.lower_bounds_, wins.lower_bounds_)
    np.testing.assert_allclose(restored.upper_bounds_, wins.upper_bounds_)
    np.testing.assert_array_equal(restored.feature_names_in_, wins.feature_names_in_)

    X_test = pd.DataFrame({"a": [0.0, 2.0], "b": [100.0, np.nan]})
    np.testing.assert_allclose(
        restored.transform(X_test), wins.transform(X_test), equal_nan=True
    )


# ---------------------------------------------------------------------------
# Parameter validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "median"},  # unknown method
        {"lower_quantile": 0.5, "upper_quantile": 0.5},  # lower >= upper
        {"lower_quantile": 0.9, "upper_quantile": 0.1},  # lower > upper
        {"lower_quantile": -0.1},  # out-of-range lower quantile
        {"upper_quantile": 1.5},  # out-of-range upper quantile
        {"iqr_multiplier": 0.0},  # non-positive multiplier
        {"iqr_multiplier": -1.0},  # negative multiplier
    ],
)
def test_invalid_parameters_raise_in_fit(kwargs):
    """Invalid parameters raise ValueError in fit (the constructor stays silent)."""
    wins = Winsorizer(**kwargs)
    # No error at construction time (sklearn convention).
    with pytest.raises(ValueError):
        wins.fit(np.arange(10, dtype=float).reshape(5, 2))


def test_validation_happens_in_fit_not_init():
    """The constructor performs no validation, following sklearn convention."""
    Winsorizer(method="nonsense", lower_quantile=5.0, iqr_multiplier=-1.0)


# ---------------------------------------------------------------------------
# sklearn compatibility
# ---------------------------------------------------------------------------


def test_check_estimator_passes():
    """The full sklearn estimator_checks suite passes with no exclusions.

    Note: when ``SCIPY_ARRAY_API`` is set in the environment, sklearn may
    skip the ``check_array_api_input`` family of checks (sklearn emits a
    ``SkipTestWarning`` for them). The outcome of this test therefore depends
    on the environment: it asserts that every check that actually runs passes,
    not that every known check was executed.
    """
    check_estimator(Winsorizer())


def test_exported_from_preprocessing_package():
    """Winsorizer is importable from the preprocessing package façade."""
    from configurable_automl_engine import preprocessing

    assert preprocessing.Winsorizer is Winsorizer
    assert Winsorizer.__module__ == (
        "configurable_automl_engine.preprocessing.outliers"
    )
    assert "Winsorizer" in preprocessing.__all__


def test_fit_returns_self():
    """fit returns self for chaining."""
    X = np.arange(10, dtype=float).reshape(5, 2)
    wins = Winsorizer()
    assert wins.fit(X) is wins
    check_is_fitted(wins)


def test_3d_input_raises():
    """An input with more than two dimensions raises ValueError."""
    X = np.zeros((2, 2, 2))
    with pytest.raises(ValueError, match="2D input"):
        Winsorizer().fit(X)
    wins = Winsorizer().fit(np.arange(4, dtype=float).reshape(2, 2))
    with pytest.raises(ValueError, match="2D input"):
        wins.transform(X)


@pytest.mark.mutation
def test_get_feature_names_out_mismatch_raises():
    """Names that disagree with the DataFrame fit raise ValueError."""
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [2.0, 1.0]})
    wins = Winsorizer().fit(df)
    with pytest.raises(
        ValueError,
        match=r"^Winsorizer: input_features do not match the feature names seen in fit\.$",
    ):
        wins.get_feature_names_out(["a", "c"])


def test_get_last_clip_counts_column_mismatch_raises():
    """get_last_clip_counts rejects a column count different from fit."""
    X = np.arange(10, dtype=float).reshape(5, 2)
    wins = Winsorizer().fit(X)
    with pytest.raises(ValueError, match="features"):
        wins.get_last_clip_counts(np.arange(5, dtype=float).reshape(5, 1))


# ---------------------------------------------------------------------------
# Non-numeric / degenerate inputs
# ---------------------------------------------------------------------------


def test_string_dataframe_fit_raises_with_context():
    """String DataFrame input raises a contextual TypeError, not a raw astype error."""
    df = pd.DataFrame({"a": ["x", "y", "z"], "b": ["1", "2", "3"]})
    wins = Winsorizer()
    with pytest.raises(TypeError, match="Winsorizer expects numeric data"):
        wins.fit(df)
    # The same check applies to a fitted transformer's transform.
    fitted = Winsorizer().fit(np.arange(6, dtype=float).reshape(3, 2))
    with pytest.raises(TypeError, match="Winsorizer expects numeric data"):
        fitted.transform(df)


def test_object_ndarray_fit_raises():
    """A non-convertible object ndarray is rejected with a contextual TypeError."""
    X = np.array([["a", 1], ["b", 2]], dtype=object)
    with pytest.raises(TypeError, match="could not convert string to float"):
        Winsorizer().fit(X)


def test_complex_input_raises():
    """Complex input raises ValueError in both fit and transform."""
    X = np.array([[1 + 2j, 3.0], [4 + 5j, 6.0]])
    wins = Winsorizer()
    with pytest.raises(ValueError, match="Complex data not supported"):
        wins.fit(X)
    fitted = Winsorizer().fit(np.arange(4, dtype=float).reshape(2, 2))
    with pytest.raises(ValueError, match="Complex data not supported"):
        fitted.transform(X)


def test_empty_input_raises():
    """Empty 2D inputs (zero samples or zero features) raise ValueError."""
    wins = Winsorizer().fit(np.arange(4, dtype=float).reshape(2, 2))
    with pytest.raises(ValueError, match="0 sample"):
        wins.transform(np.empty((0, 2)))
    with pytest.raises(ValueError, match="0 feature"):
        wins.transform(np.empty((3, 0)))
    with pytest.raises(ValueError, match="0 sample"):
        Winsorizer().fit(np.empty((0, 0)))


def test_bool_input_is_accepted():
    """A boolean ndarray is a valid numeric input and is cast to float."""
    X = np.array([[True, False], [False, True], [True, True], [False, False]])
    wins = Winsorizer(method="quantile", lower_quantile=0.25, upper_quantile=0.75)
    wins.fit(X)
    out = wins.transform(X)
    assert out.dtype == np.float64


def test_sparse_input_raises():
    """Sparse matrices are rejected with a dedicated TypeError."""
    sp_matrix = csr_matrix(np.arange(6, dtype=float).reshape(3, 2))
    wins = Winsorizer()
    with pytest.raises(TypeError, match="sparse"):
        wins.fit(sp_matrix)


# ---------------------------------------------------------------------------
# Non-numeric / NaN parameters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lower_quantile": "0.05"},
        {"upper_quantile": None},
        {"iqr_multiplier": "1.5"},
        {"lower_quantile": True},  # bool is not a valid real parameter
    ],
)
def test_non_numeric_parameters_raise_value_error(kwargs):
    """Non-numeric parameters raise ValueError (not TypeError) in fit."""
    X = np.arange(10, dtype=float).reshape(5, 2)
    wins = Winsorizer(**kwargs)
    with pytest.raises(ValueError, match="must be a real number"):
        wins.fit(X)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lower_quantile": float("nan")},
        {"upper_quantile": float("nan")},
        {"iqr_multiplier": float("nan")},
    ],
)
def test_nan_parameters_raise_value_error(kwargs):
    """NaN parameters raise ValueError instead of silently producing NaN bounds."""
    X = np.arange(10, dtype=float).reshape(5, 2)
    wins = Winsorizer(**kwargs)
    with pytest.raises(ValueError, match="must not be NaN"):
        wins.fit(X)


def test_winsorizer_fit_characterization_bounds():
    """Golden per-column bounds for both methods (refactor guard).

    The fitted bounds for a fixed input with a collapsed column, an all-NaN
    column and an excluded column are pinned so that extracting the bound
    computation cannot silently change the result.
    """
    X = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 100.0],
            "b": [5.0] * 10,
            "c": [np.nan] * 10,
            "d": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
        }
    )

    quantile = Winsorizer(
        method="quantile",
        lower_quantile=0.1,
        upper_quantile=0.9,
        exclude=["b"],
    ).fit(X)
    np.testing.assert_allclose(
        quantile.lower_bounds_, [1.9, -np.inf, -np.inf, 0.9], atol=1e-9
    )
    np.testing.assert_allclose(
        quantile.upper_bounds_, [18.099999999999966, np.inf, np.inf, 8.1], atol=1e-9
    )

    iqr = Winsorizer(method="iqr", iqr_multiplier=1.5, exclude=["b"]).fit(X)
    np.testing.assert_allclose(
        iqr.lower_bounds_, [-3.5, -np.inf, -np.inf, -4.5], atol=1e-9
    )
    np.testing.assert_allclose(
        iqr.upper_bounds_, [14.5, np.inf, np.inf, 13.5], atol=1e-9
    )

# ---------------------------------------------------------------------------
# Behaviour tests used as the mutation-testing kill set
# ---------------------------------------------------------------------------

@pytest.mark.mutation
@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "median"}, "unknown method"),
        ({"lower_quantile": -0.1}, "lower_quantile must be in"),
        ({"lower_quantile": 1.1}, "lower_quantile must be in"),
        ({"upper_quantile": -0.1}, "upper_quantile must be in"),
        ({"upper_quantile": 1.1}, "upper_quantile must be in"),
        ({"lower_quantile": 0.5, "upper_quantile": 0.5}, "strictly less"),
        ({"lower_quantile": 0.8, "upper_quantile": 0.2}, "strictly less"),
        ({"iqr_multiplier": 0.0}, "iqr_multiplier must be positive"),
        ({"iqr_multiplier": -1.0}, "iqr_multiplier must be positive"),
        ({"lower_quantile": True}, "must be a real number"),
        ({"upper_quantile": "0.9"}, "must be a real number"),
        ({"iqr_multiplier": None}, "must be a real number"),
        ({"lower_quantile": float("nan")}, "must not be NaN"),
        ({"upper_quantile": float("nan")}, "must not be NaN"),
        ({"iqr_multiplier": float("nan")}, "must not be NaN"),
    ],
)
def test_invalid_parameters_raise_value_error(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        Winsorizer(**kwargs).fit(np.zeros((4, 1)))  # type: ignore[arg-type]


@pytest.mark.mutation
@pytest.mark.parametrize(
    "kwargs",
    [
        {"lower_quantile": 1.0, "upper_quantile": 1.0},
        {"lower_quantile": 0.0, "upper_quantile": 0.0},
    ],
)
def test_quantile_range_errors_do_not_fire_on_valid_bounds(
    kwargs: dict[str, float],
) -> None:
    with pytest.raises(ValueError, match="strictly less"):
        Winsorizer(**kwargs).fit(np.zeros((4, 1)))  # type: ignore[arg-type]


@pytest.mark.mutation
def test_unit_iqr_multiplier_is_valid() -> None:
    wins = Winsorizer(method="iqr", iqr_multiplier=1.0).fit(
        np.arange(10.0).reshape(10, 1)
    )
    assert wins.iqr_multiplier == 1.0


@pytest.mark.mutation
def test_unknown_method_message_is_exact() -> None:
    with pytest.raises(ValueError) as excinfo:
        Winsorizer(method="median").fit(np.zeros((4, 1)))  # type: ignore[arg-type]
    assert str(excinfo.value) == (
        "Winsorizer: unknown method 'median'; expected 'quantile' or 'iqr'."
    )


@pytest.mark.mutation
@pytest.mark.parametrize(
    ("kwargs", "name", "fragment"),
    [
        ({"lower_quantile": True}, "lower_quantile", "got True of type bool."),
        ({"upper_quantile": "0.9"}, "upper_quantile", "got '0.9' of type str."),
        ({"iqr_multiplier": None}, "iqr_multiplier", "got None of type NoneType."),
    ],
)
def test_invalid_real_parameter_names_the_type(
    kwargs: dict[str, object], name: str, fragment: str
) -> None:
    with pytest.raises(ValueError) as excinfo:
        Winsorizer(**kwargs).fit(np.zeros((4, 1)))  # type: ignore[arg-type]
    assert str(excinfo.value).startswith(f"Winsorizer: {name} must be a real number")
    assert fragment in str(excinfo.value)


@pytest.mark.mutation
def test_sklearn_tags_allow_nan() -> None:
    tags = Winsorizer().__sklearn_tags__()
    assert tags.input_tags.allow_nan is True  # type: ignore[union-attr]


@pytest.mark.mutation
@pytest.mark.parametrize(
    ("X", "exception", "match"),
    [
        (csr_matrix(np.zeros((3, 2))), TypeError, "sparse"),
        (np.array([[1 + 2j, 0.0]]), ValueError, "Complex data not supported"),
        (np.array([["a", "b"]]), TypeError, "numeric data"),
        (np.zeros(3), ValueError, "Expected 2D array"),
        (np.zeros((2, 2, 2)), ValueError, "expected a 2D input"),
        (np.zeros((0, 2)), ValueError, "minimum of 1 is required"),
        (np.zeros((2, 0)), ValueError, "minimum of 1 is required"),
    ],
)
def test_invalid_input_rejected(
    X: object, exception: type[Exception], match: str
) -> None:
    with pytest.raises(exception, match=match):
        Winsorizer().fit(X)


@pytest.mark.mutation
@pytest.mark.parametrize(
    ("X", "message"),
    [
        (
            csr_matrix(np.zeros((3, 2))),
            "A sparse matrix was passed, but dense data is required. "
            "Winsorizer does not support sparse input.",
        ),
        (np.array([[1 + 2j, 0.0]]), "Complex data not supported"),
        (
            np.zeros(3),
            "Expected 2D array, got 1D array instead:\n"
            "array=[0. 0. 0.].\n"
            "Reshape your data either using array.reshape(-1, 1) if your data "
            "has a single feature or array.reshape(1, -1) if it contains a "
            "single sample.",
        ),
        (
            np.zeros((2, 2, 2)),
            "Winsorizer: expected a 2D input, got 3 dimensions.",
        ),
        (
            np.zeros((2, 0)),
            "Found array with 2 sample(s) and 0 feature(s) (shape=(2, 0)) "
            "while a minimum of 1 is required.",
        ),
    ],
)
def test_input_error_messages_are_exact(X: object, message: str) -> None:
    with pytest.raises((TypeError, ValueError)) as excinfo:
        Winsorizer().fit(X)
    assert str(excinfo.value) == message


@pytest.mark.mutation
def test_non_numeric_input_error_message_is_exact() -> None:
    underlying = ""
    try:
        np.array([["a", "b"]]).astype(float)
    except (TypeError, ValueError) as err:
        underlying = str(err)
    with pytest.raises(TypeError) as excinfo:
        Winsorizer().fit(np.array([["a", "b"]]))
    assert str(excinfo.value) == (
        "Winsorizer expects numeric data; every element must be a string or a "
        f"real number. Underlying error: {underlying}. Encode "
        "categorical/string columns before winsorization."
    )


@pytest.mark.mutation
def test_object_array_with_numbers_is_converted() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=object)
    fitted = Winsorizer(method="iqr").fit(X)
    assert fitted.n_features_in_ == 2


@pytest.mark.mutation
def test_default_iqr_multiplier_is_one_and_a_half() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    wins = Winsorizer(method="iqr").fit(X)
    q1 = np.nanquantile(X[:, 0], 0.25)
    q3 = np.nanquantile(X[:, 0], 0.75)
    iqr = q3 - q1
    assert wins.iqr_multiplier == 1.5
    assert wins.lower_bounds_[0] == pytest.approx(q1 - 1.5 * iqr)
    assert wins.upper_bounds_[0] == pytest.approx(q3 + 1.5 * iqr)


@pytest.mark.mutation
def test_all_nan_column_gets_unbounded_interval_and_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.array([[np.nan, 1.0], [np.nan, 2.0], [np.nan, 3.0]])
    with caplog.at_level(logging.WARNING):
        wins = Winsorizer().fit(X)
    assert np.isneginf(wins.lower_bounds_[0])
    assert np.isposinf(wins.upper_bounds_[0])
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "Winsorizer: 1 column(s) are not clipped (constant or all-NaN in the "
        "training data): column_0"
    ) in messages


@pytest.mark.mutation
def test_all_nan_column_suppresses_numpy_slice_warning() -> None:
    X = np.array([[np.nan, 1.0], [np.nan, 2.0], [np.nan, 3.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        Winsorizer().fit(X)


@pytest.mark.mutation
def test_partially_nan_quantile_bounds_still_widen_column(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.array([[1.0], [np.inf], [np.inf]])
    with caplog.at_level(logging.WARNING):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            wins = Winsorizer().fit(X)
    assert np.isneginf(wins.lower_bounds_[0])
    assert np.isposinf(wins.upper_bounds_[0])
    assert any("not clipped" in record.getMessage() for record in caplog.records)


@pytest.mark.mutation
def test_constant_column_gets_unbounded_interval_and_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])
    with caplog.at_level(logging.WARNING):
        wins = Winsorizer().fit(X)
    assert np.isneginf(wins.lower_bounds_[0])
    assert np.isposinf(wins.upper_bounds_[0])
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "Winsorizer: 1 column(s) are not clipped (constant or all-NaN in the "
        "training data): column_0"
    ) in messages


@pytest.mark.mutation
def test_degenerate_warning_names_all_columns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.array([[1.0, 5.0, np.nan], [1.0, 5.0, np.nan], [1.0, 6.0, np.nan]])
    with caplog.at_level(logging.WARNING):
        Winsorizer().fit(X)
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "Winsorizer: 2 column(s) are not clipped (constant or all-NaN in the "
        "training data): column_0, column_2"
    ) in messages


@pytest.mark.mutation
def test_no_warning_without_degenerate_columns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        Winsorizer(lower_quantile=0.0, upper_quantile=1.0).fit(
            np.arange(20.0).reshape(10, 2)
        )
    assert not any("not clipped" in record.getMessage() for record in caplog.records)


@pytest.mark.mutation
def test_exclude_by_name_skips_clipping_and_logs_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = pd.DataFrame({"year": [2000, 2001, 2002], "value": [1.0, 2.0, 100.0]})
    with caplog.at_level(logging.DEBUG):
        wins = Winsorizer(exclude=["year"]).fit(X)
    assert np.isneginf(wins.lower_bounds_[0])
    assert np.isposinf(wins.upper_bounds_[0])
    assert np.isfinite(wins.lower_bounds_[1])
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "Winsorizer: 1 column(s) are excluded from clipping by configuration: year"
    ) in messages
    assert not any("not clipped" in record.getMessage() for record in caplog.records)


@pytest.mark.mutation
def test_exclude_by_position() -> None:
    X = np.arange(12.0).reshape(4, 3)
    wins = Winsorizer(exclude=[1]).fit(X)
    assert np.isneginf(wins.lower_bounds_[1])
    assert np.isposinf(wins.upper_bounds_[1])
    assert np.isfinite(wins.lower_bounds_[0])


@pytest.mark.mutation
def test_excluded_column_names_are_joined_with_commas(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = pd.DataFrame(
        {
            "a": [2000, 2001, 2002, 2003],
            "b": [1, 2, 3, 4],
            "c": [5.0, 6.0, 7.0, 8.0],
        }
    )
    with caplog.at_level(logging.DEBUG):
        Winsorizer(method="iqr", exclude=["a", "b"]).fit(X)
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "Winsorizer: 2 column(s) are excluded from clipping by configuration: a, b"
    ) in messages


@pytest.mark.mutation
def test_exclude_first_position_is_valid() -> None:
    wins = Winsorizer(exclude=[0]).fit(np.arange(8.0).reshape(4, 2))
    assert np.isneginf(wins.lower_bounds_[0])


@pytest.mark.mutation
def test_exclude_position_equal_to_feature_count_is_out_of_range() -> None:
    with pytest.raises(ValueError, match="out of range for 2 column"):
        Winsorizer(exclude=[2]).fit(np.zeros((4, 2)))


@pytest.mark.mutation
@pytest.mark.parametrize(
    ("exclude", "match"),
    [
        ([True], "type bool"),
        ([5], "out of range"),
        (["missing"], "does not match any input column"),
        ([1.5], "column names or positions"),
    ],
)
def test_invalid_exclude_entries(exclude: list[object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Winsorizer(exclude=exclude).fit(np.zeros((4, 2)))  # type: ignore[arg-type]


@pytest.mark.mutation
def test_invalid_exclude_type_names_the_type() -> None:
    with pytest.raises(ValueError) as excinfo:
        Winsorizer(exclude=[1.5]).fit(np.zeros((4, 2)))  # type: ignore[list-item]
    assert "got 1.5 of type float." in str(excinfo.value)


@pytest.mark.mutation
def test_empty_exclude_is_noop() -> None:
    wins = Winsorizer(exclude=[]).fit(np.arange(8.0).reshape(4, 2))
    assert np.isfinite(wins.lower_bounds_).all()


@pytest.mark.mutation
def test_algorithm_name_prefixes_warning(caplog: pytest.LogCaptureFixture) -> None:
    X = np.array([[1.0], [1.0], [1.0]])
    with caplog.at_level(logging.WARNING):
        Winsorizer(method="iqr", algorithm_name="ridge").fit(X)
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "Winsorizer (algorithm 'ridge'): 1 column(s) are not clipped "
        "(constant or all-NaN in the training data): column_0"
    ) in messages


@pytest.mark.mutation
def test_small_sample_warning_is_emitted_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.array([[1.0], [2.0]])
    with caplog.at_level(logging.WARNING):
        Winsorizer().fit(X)
        Winsorizer().fit(X)
    matched = [
        record for record in caplog.records if "quantile bounds" in record.getMessage()
    ]
    assert len(matched) == 1
    assert matched[0].getMessage() == (
        "Winsorizer: quantile bounds [0.01, 0.99] on 2 training rows fall "
        "between the extreme value and its neighbour: the minimum and maximum "
        "of every column are clipped on every fit, whether they are outliers "
        "or not. Consider outliers.method='iqr' for small data. (Logged once "
        "per configuration.)"
    )


@pytest.mark.mutation
@pytest.mark.parametrize(
    "kwargs",
    [
        {"lower_quantile": 0.01, "upper_quantile": 1.0},
        {"lower_quantile": 0.0, "upper_quantile": 0.99},
        {"lower_quantile": 0.0, "upper_quantile": 0.995},
    ],
)
def test_small_sample_warning_each_tail_independently(
    kwargs: dict[str, float], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        Winsorizer(**kwargs).fit(np.array([[1.0], [2.0]]))
    assert any(
        "quantile bounds" in record.getMessage() for record in caplog.records
    )


@pytest.mark.mutation
@pytest.mark.parametrize(
    ("kwargs", "n_rows"),
    [
        ({"lower_quantile": 0.01, "upper_quantile": 1.0}, 100),
        ({"lower_quantile": 0.0, "upper_quantile": 0.99}, 100),
        ({"lower_quantile": 0.25, "upper_quantile": 1.0}, 4),
        ({"lower_quantile": 0.0, "upper_quantile": 0.75}, 4),
    ],
)
def test_no_small_sample_warning_at_tail_boundary(
    kwargs: dict[str, float], n_rows: int, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        Winsorizer(**kwargs).fit(np.arange(float(n_rows))[:, None])
    assert not any(
        "quantile bounds" in record.getMessage() for record in caplog.records
    )


@pytest.mark.mutation
def test_small_sample_deduplication_is_per_algorithm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.array([[1.0], [2.0]])
    with caplog.at_level(logging.WARNING):
        Winsorizer(algorithm_name="a").fit(X)
        Winsorizer(algorithm_name="b").fit(X)
        Winsorizer().fit(X)
        Winsorizer(algorithm_name="XXXX").fit(X)
    matched = [
        record for record in caplog.records if "quantile bounds" in record.getMessage()
    ]
    assert len(matched) == 4


@pytest.mark.mutation
def test_small_sample_warning_prefixes_algorithm_name(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        Winsorizer(algorithm_name="ridge").fit(np.array([[1.0], [2.0]]))
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "Winsorizer (algorithm 'ridge'): quantile bounds [0.01, 0.99] on 2 "
        "training rows fall between the extreme value and its neighbour: the "
        "minimum and maximum of every column are clipped on every fit, "
        "whether they are outliers or not. Consider outliers.method='iqr' for "
        "small data. (Logged once per configuration.)"
    ) in messages


@pytest.mark.mutation
def test_small_sample_warning_resets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.array([[1.0], [2.0]])
    with caplog.at_level(logging.WARNING):
        Winsorizer().fit(X)
    reset_small_sample_warnings()
    with caplog.at_level(logging.WARNING):
        Winsorizer().fit(X)
    matched = [
        record for record in caplog.records if "quantile bounds" in record.getMessage()
    ]
    assert len(matched) == 2


@pytest.mark.mutation
@pytest.mark.parametrize(
    ("kwargs", "X"),
    [
        ({"lower_quantile": 0.0, "upper_quantile": 1.0}, [[1.0], [2.0]]),
        ({"lower_quantile": 0.01, "upper_quantile": 0.99}, np.arange(200.0)[:, None]),
    ],
)
def test_no_small_sample_warning_when_bounds_are_safe(
    kwargs: dict[str, float], X: object, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        Winsorizer(**kwargs).fit(X)  # type: ignore[arg-type]
    assert not any(
        "quantile bounds" in record.getMessage() for record in caplog.records
    )


@pytest.mark.mutation
def test_iqr_does_not_emit_small_sample_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        Winsorizer(method="iqr").fit(np.array([[1.0], [2.0]]))
    assert not any(
        "quantile bounds" in record.getMessage() for record in caplog.records
    )


@pytest.mark.mutation
def test_transform_clips_to_learned_bounds_and_keeps_nan() -> None:
    X = np.arange(10.0).reshape(10, 1)
    wins = Winsorizer(lower_quantile=0.1, upper_quantile=0.9).fit(X)
    Xt = np.array([[np.nan], [-100.0], [4.5], [100.0]])
    out = wins.transform(Xt)
    assert np.isnan(out[0, 0])
    assert out[1, 0] == wins.lower_bounds_[0]
    assert out[2, 0] == 4.5
    assert out[3, 0] == wins.upper_bounds_[0]


@pytest.mark.mutation
def test_transform_debug_log_reports_clipped_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.arange(10.0).reshape(10, 1)
    wins = Winsorizer(lower_quantile=0.1, upper_quantile=0.9).fit(X)
    with caplog.at_level(logging.DEBUG):
        wins.transform(np.array([[-5.0], [5.0], [50.0], [np.nan]]))
    messages = [record.getMessage() for record in caplog.records]
    assert "Winsorizer: clipped 2 value(s) across 1 column(s)" in messages


@pytest.mark.mutation
def test_transform_rejects_sparse_and_complex_input() -> None:
    wins = Winsorizer().fit(np.zeros((4, 2)))
    with pytest.raises(TypeError, match="sparse"):
        wins.transform(csr_matrix(np.zeros((2, 2))))
    with pytest.raises(ValueError, match="Complex data not supported"):
        wins.transform(np.ones((2, 2), dtype=complex))
    with pytest.raises(ValueError, match="Expected 2D array"):
        wins.transform(np.zeros(2))


@pytest.mark.mutation
def test_get_last_clip_counts_requires_fit_and_matching_columns() -> None:
    with pytest.raises(NotFittedError):
        Winsorizer().get_last_clip_counts(np.zeros((2, 1)))
    wins = Winsorizer().fit(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="Winsorizer is expecting 2 features"):
        wins.get_last_clip_counts(np.zeros((2, 1)))
    with pytest.raises(TypeError, match="sparse"):
        wins.get_last_clip_counts(csr_matrix(np.zeros((2, 2))))


@pytest.mark.mutation
def test_get_feature_names_out_requires_fit() -> None:
    with pytest.raises(NotFittedError):
        Winsorizer().get_feature_names_out()


@pytest.mark.mutation
def test_transform_after_failed_fit_is_not_fitted() -> None:
    """A ``fit`` that raises must leave the transformer unfitted.

    ``fit`` records ``n_features_in_`` before it can reject an invalid
    ``exclude`` entry, so a partially initialised estimator must still be
    reported as unfitted (``NotFittedError``) rather than failing later with
    an ``AttributeError`` from a missing bound.
    """
    wins = Winsorizer(exclude=[5])
    with pytest.raises(ValueError, match="out of range"):
        wins.fit(np.zeros((3, 2)))
    with pytest.raises(NotFittedError):
        wins.transform(np.zeros((3, 2)))
