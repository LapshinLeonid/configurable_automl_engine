"""Fast, behaviour-oriented tests for the mutation suite of ``preprocessing.outliers``."""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix
from sklearn.exceptions import NotFittedError

from configurable_automl_engine.preprocessing.outliers import (
    Winsorizer,
    reset_small_sample_warnings,
)

# The mutation selection follows the ``mutation`` marker (see ``[tool.mutmut]``
# in ``pyproject.toml``), so every behaviour-oriented test that drives the
# mutation suite carries it.
pytestmark = pytest.mark.mutation


@pytest.fixture(autouse=True)
def _reset_warnings() -> None:
    reset_small_sample_warnings()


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


def test_unit_iqr_multiplier_is_valid() -> None:
    wins = Winsorizer(method="iqr", iqr_multiplier=1.0).fit(
        np.arange(10.0).reshape(10, 1)
    )
    assert wins.iqr_multiplier == 1.0


def test_unknown_method_message_is_exact() -> None:
    with pytest.raises(ValueError) as excinfo:
        Winsorizer(method="median").fit(np.zeros((4, 1)))  # type: ignore[arg-type]
    assert str(excinfo.value) == (
        "Winsorizer: unknown method 'median'; expected 'quantile' or 'iqr'."
    )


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


def test_sklearn_tags_allow_nan() -> None:
    tags = Winsorizer().__sklearn_tags__()
    assert tags.input_tags.allow_nan is True  # type: ignore[union-attr]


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


def test_object_array_with_numbers_is_converted() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=object)
    fitted = Winsorizer(method="iqr").fit(X)
    assert fitted.n_features_in_ == 2


def test_quantile_bounds_match_numpy_reference() -> None:
    X = np.array(
        [
            [0.0, 10.0],
            [1.0, np.nan],
            [2.0, 12.0],
            [3.0, 13.0],
            [4.0, 14.0],
        ]
    )
    wins = Winsorizer(lower_quantile=0.2, upper_quantile=0.8).fit(X)
    for col in range(2):
        assert wins.lower_bounds_[col] == pytest.approx(
            np.nanquantile(X[:, col], 0.2)
        )
        assert wins.upper_bounds_[col] == pytest.approx(
            np.nanquantile(X[:, col], 0.8)
        )


def test_iqr_bounds_match_numpy_reference() -> None:
    X = np.array(
        [
            [0.0, 100.0],
            [1.0, 110.0],
            [2.0, 120.0],
            [3.0, 130.0],
            [4.0, 140.0],
        ]
    )
    wins = Winsorizer(method="iqr", iqr_multiplier=2.0).fit(X)
    for col in range(2):
        q1 = np.nanquantile(X[:, col], 0.25)
        q3 = np.nanquantile(X[:, col], 0.75)
        iqr = q3 - q1
        assert wins.lower_bounds_[col] == pytest.approx(q1 - 2.0 * iqr)
        assert wins.upper_bounds_[col] == pytest.approx(q3 + 2.0 * iqr)


def test_default_iqr_multiplier_is_one_and_a_half() -> None:
    X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    wins = Winsorizer(method="iqr").fit(X)
    q1 = np.nanquantile(X[:, 0], 0.25)
    q3 = np.nanquantile(X[:, 0], 0.75)
    iqr = q3 - q1
    assert wins.iqr_multiplier == 1.5
    assert wins.lower_bounds_[0] == pytest.approx(q1 - 1.5 * iqr)
    assert wins.upper_bounds_[0] == pytest.approx(q3 + 1.5 * iqr)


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


def test_all_nan_column_suppresses_numpy_slice_warning() -> None:
    X = np.array([[np.nan, 1.0], [np.nan, 2.0], [np.nan, 3.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        Winsorizer().fit(X)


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


def test_no_warning_without_degenerate_columns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        Winsorizer(lower_quantile=0.0, upper_quantile=1.0).fit(
            np.arange(20.0).reshape(10, 2)
        )
    assert not any("not clipped" in record.getMessage() for record in caplog.records)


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


def test_exclude_by_position() -> None:
    X = np.arange(12.0).reshape(4, 3)
    wins = Winsorizer(exclude=[1]).fit(X)
    assert np.isneginf(wins.lower_bounds_[1])
    assert np.isposinf(wins.upper_bounds_[1])
    assert np.isfinite(wins.lower_bounds_[0])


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


def test_exclude_first_position_is_valid() -> None:
    wins = Winsorizer(exclude=[0]).fit(np.arange(8.0).reshape(4, 2))
    assert np.isneginf(wins.lower_bounds_[0])


def test_exclude_position_equal_to_feature_count_is_out_of_range() -> None:
    with pytest.raises(ValueError, match="out of range for 2 column"):
        Winsorizer(exclude=[2]).fit(np.zeros((4, 2)))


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


def test_invalid_exclude_type_names_the_type() -> None:
    with pytest.raises(ValueError) as excinfo:
        Winsorizer(exclude=[1.5]).fit(np.zeros((4, 2)))  # type: ignore[list-item]
    assert "got 1.5 of type float." in str(excinfo.value)


def test_empty_exclude_is_noop() -> None:
    wins = Winsorizer(exclude=[]).fit(np.arange(8.0).reshape(4, 2))
    assert np.isfinite(wins.lower_bounds_).all()


def test_algorithm_name_prefixes_warning(caplog: pytest.LogCaptureFixture) -> None:
    X = np.array([[1.0], [1.0], [1.0]])
    with caplog.at_level(logging.WARNING):
        Winsorizer(method="iqr", algorithm_name="ridge").fit(X)
    messages = [record.getMessage() for record in caplog.records]
    assert (
        "Winsorizer (algorithm 'ridge'): 1 column(s) are not clipped "
        "(constant or all-NaN in the training data): column_0"
    ) in messages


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


def test_iqr_does_not_emit_small_sample_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        Winsorizer(method="iqr").fit(np.array([[1.0], [2.0]]))
    assert not any(
        "quantile bounds" in record.getMessage() for record in caplog.records
    )


def test_transform_requires_fit() -> None:
    with pytest.raises(NotFittedError):
        Winsorizer().transform(np.zeros((3, 2)))


def test_transform_rejects_wrong_feature_count() -> None:
    wins = Winsorizer().fit(np.zeros((6, 2)))
    with pytest.raises(ValueError) as excinfo:
        wins.transform(np.zeros((4, 3)))
    assert str(excinfo.value) == (
        "X has 3 features, but Winsorizer is expecting 2 features as input."
    )


def test_transform_clips_to_learned_bounds_and_keeps_nan() -> None:
    X = np.arange(10.0).reshape(10, 1)
    wins = Winsorizer(lower_quantile=0.1, upper_quantile=0.9).fit(X)
    Xt = np.array([[np.nan], [-100.0], [4.5], [100.0]])
    out = wins.transform(Xt)
    assert np.isnan(out[0, 0])
    assert out[1, 0] == wins.lower_bounds_[0]
    assert out[2, 0] == 4.5
    assert out[3, 0] == wins.upper_bounds_[0]


def test_transform_debug_log_reports_clipped_counts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    X = np.arange(10.0).reshape(10, 1)
    wins = Winsorizer(lower_quantile=0.1, upper_quantile=0.9).fit(X)
    with caplog.at_level(logging.DEBUG):
        wins.transform(np.array([[-5.0], [5.0], [50.0], [np.nan]]))
    messages = [record.getMessage() for record in caplog.records]
    assert "Winsorizer: clipped 2 value(s) across 1 column(s)" in messages


def test_transform_rejects_sparse_and_complex_input() -> None:
    wins = Winsorizer().fit(np.zeros((4, 2)))
    with pytest.raises(TypeError, match="sparse"):
        wins.transform(csr_matrix(np.zeros((2, 2))))
    with pytest.raises(ValueError, match="Complex data not supported"):
        wins.transform(np.ones((2, 2), dtype=complex))
    with pytest.raises(ValueError, match="Expected 2D array"):
        wins.transform(np.zeros(2))


def test_get_last_clip_counts_by_position() -> None:
    X = np.arange(10.0).reshape(10, 1)
    wins = Winsorizer(lower_quantile=0.1, upper_quantile=0.9).fit(X)
    counts = wins.get_last_clip_counts(
        np.array([[-1.0], [100.0], [5.0], [np.nan]])
    )
    assert counts == {"column_0": 2}


def test_get_last_clip_counts_by_name() -> None:
    X = pd.DataFrame({"a": np.arange(10.0), "b": np.arange(10.0)})
    wins = Winsorizer(lower_quantile=0.1, upper_quantile=0.9).fit(X)
    counts = wins.get_last_clip_counts(
        pd.DataFrame({"a": [-1.0, 5.0], "b": [5.0, 100.0]})
    )
    assert counts == {"a": 1, "b": 1}


def test_get_last_clip_counts_requires_fit_and_matching_columns() -> None:
    with pytest.raises(NotFittedError):
        Winsorizer().get_last_clip_counts(np.zeros((2, 1)))
    wins = Winsorizer().fit(np.zeros((4, 2)))
    with pytest.raises(ValueError, match="expecting 2 features"):
        wins.get_last_clip_counts(np.zeros((2, 1)))
    with pytest.raises(TypeError, match="sparse"):
        wins.get_last_clip_counts(csr_matrix(np.zeros((2, 2))))


def test_get_feature_names_out_positional() -> None:
    wins = Winsorizer().fit(np.zeros((4, 2)))
    names = wins.get_feature_names_out()
    assert list(names) == ["x0", "x1"]
    assert names.dtype == object


def test_get_feature_names_out_uses_fitted_names() -> None:
    wins = Winsorizer().fit(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
    names = wins.get_feature_names_out()
    assert list(names) == ["a", "b"]
    assert names.dtype == object


def test_get_feature_names_out_accepts_matching_names() -> None:
    wins = Winsorizer().fit(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
    names = wins.get_feature_names_out(["a", "b"])
    assert list(names) == ["a", "b"]
    assert names.dtype == object


def test_get_feature_names_out_rejects_wrong_length_and_names() -> None:
    wins = Winsorizer().fit(pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]}))
    with pytest.raises(ValueError, match="1 name"):
        wins.get_feature_names_out(["a"])
    with pytest.raises(ValueError) as excinfo:
        wins.get_feature_names_out(["a", "c"])
    assert str(excinfo.value) == (
        "Winsorizer: input_features do not match the feature names seen in fit."
    )


def test_get_feature_names_out_requires_fit() -> None:
    with pytest.raises(NotFittedError):
        Winsorizer().get_feature_names_out()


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
