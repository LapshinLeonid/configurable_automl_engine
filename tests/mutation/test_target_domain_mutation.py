"""Fast, behaviour-oriented tests for the mutation suite of ``hpo.target_domain``."""

from __future__ import annotations

import numpy as np
import pytest

from configurable_automl_engine.hpo.default_spaces import (
    CategoricalSpace,
    FloatSpace,
    IntSpace,
    SearchSpaceEntry,
)
from configurable_automl_engine.hpo.target_domain import (
    TargetDomainCheck,
    _clip_numeric,
    _clip_power_entry,
    _describe_entry,
    _target_min,
    _tweedie_valid_upper_bound,
    check_target_domain,
    tweedie_power_is_valid,
)


def _entry(config: object) -> SearchSpaceEntry:
    return SearchSpaceEntry(config=config)  # type: ignore[arg-type]


def _float(low: float, high: float, step: float | None = None) -> FloatSpace:
    return FloatSpace(type="float", low=low, high=high, step=step)


def _int(low: int, high: int, step: int | None = None) -> IntSpace:
    return IntSpace(type="int", low=low, high=high, step=step)


@pytest.mark.parametrize(
    ("power", "y_min", "expected"),
    [
        (0.0, -10.0, True),
        (-0.1, -10.0, True),
        (0.0, 0.0, True),
        (0.1, -0.1, False),
        (1.99, -0.1, False),
        (1.99, 0.0, True),
        (2.0, 0.0, False),
        (2.0, 1e-12, True),
        (5.0, 1e-12, True),
    ],
)
def test_tweedie_power_is_valid(power: float, y_min: float, expected: bool) -> None:
    assert tweedie_power_is_valid(power, y_min) is expected


@pytest.mark.parametrize(
    ("y_min", "expected"),
    [(1.0, None), (0.0, (2.0, False)), (-1.0, (0.0, True))],
)
def test_tweedie_valid_upper_bound(
    y_min: float, expected: tuple[float, bool] | None
) -> None:
    assert _tweedie_valid_upper_bound(y_min) == expected


def test_clip_numeric_float_inclusive_bound() -> None:
    space = _float(0.0, 10.0)
    clipped = _clip_numeric(space, 3.5, True)
    assert isinstance(clipped, FloatSpace)
    assert clipped.high == 3.5


def test_clip_numeric_float_exclusive_bound() -> None:
    space = _float(0.0, 10.0)
    clipped = _clip_numeric(space, 3.5, False)
    assert isinstance(clipped, FloatSpace)
    assert clipped.high < 3.5
    assert clipped.high == pytest.approx(3.5)


@pytest.mark.parametrize(
    ("bound", "inclusive", "expected"),
    [(3.9, True, 3), (3.0, False, 2), (0.0, True, 0)],
)
def test_clip_numeric_int_bound(bound: float, inclusive: bool, expected: int) -> None:
    space = _int(0, 10)
    clipped = _clip_numeric(space, bound, inclusive)
    assert isinstance(clipped, IntSpace)
    assert clipped.high == expected
    assert isinstance(clipped.high, int)


def test_clip_numeric_returns_same_space_when_already_within_bound() -> None:
    space = _float(0.0, 2.0)
    assert _clip_numeric(space, 3.0, True) is space


def test_clip_numeric_returns_none_when_low_is_invalid() -> None:
    assert _clip_numeric(_float(3.0, 10.0), 2.0, True) is None


def test_clip_numeric_respects_float_step_grid() -> None:
    clipped = _clip_numeric(_float(0.0, 10.0, step=3.0), 7.0, True)
    assert isinstance(clipped, FloatSpace)
    assert clipped.high == 6.0


def test_clip_numeric_respects_int_step_grid() -> None:
    clipped = _clip_numeric(_int(0, 10, step=3), 7.0, True)
    assert isinstance(clipped, IntSpace)
    assert clipped.high == 6
    assert isinstance(clipped.high, int)


def test_clip_numeric_step_on_low_bound() -> None:
    clipped = _clip_numeric(_float(5.0, 10.0, step=3.0), 5.0, True)
    assert isinstance(clipped, FloatSpace)
    assert clipped.high == 5.0


def test_clip_power_entry_returns_entry_when_every_power_is_valid() -> None:
    entry = _entry(_float(0.0, 3.0))
    assert _clip_power_entry(entry, 1.0) is entry


@pytest.mark.parametrize(
    ("space", "y_min", "expected_high"),
    [
        (_float(0.0, 3.0), 0.0, None),
        (_float(0.0, 3.0), -1.0, 0.0),
        (_int(0, 3), 0.0, 1),
        (_int(0, 3), -1.0, 0),
    ],
)
def test_clip_power_entry_clips_numeric_range(
    space: FloatSpace | IntSpace, y_min: float, expected_high: float | None
) -> None:
    entry = _entry(space)
    clipped = _clip_power_entry(entry, y_min)
    assert clipped is not None
    assert clipped is not entry
    assert clipped.config is not space
    if expected_high is None:
        assert clipped.config.high < 2.0
        assert clipped.config.high == pytest.approx(2.0)
    else:
        assert clipped.config.high == expected_high


def test_clip_power_entry_numeric_out_of_domain_returns_none() -> None:
    assert _clip_power_entry(_entry(_float(1.0, 3.0)), -1.0) is None


def test_clip_power_entry_numeric_unchanged_returns_same_entry() -> None:
    entry = _entry(_float(0.0, 1.0))
    assert _clip_power_entry(entry, 0.0) is entry


def test_clip_power_entry_categorical_filters_invalid_powers() -> None:
    entry = _entry(CategoricalSpace(type="categorical", options=[0.5, 1.5, 2.5]))
    clipped = _clip_power_entry(entry, 0.0)
    assert clipped is not None
    assert clipped.config.options == [0.5, 1.5]
    assert entry.config.options == [0.5, 1.5, 2.5]


def test_clip_power_entry_categorical_all_valid_returns_same_entry() -> None:
    entry = _entry(CategoricalSpace(type="categorical", options=[0.5, 1.5]))
    assert _clip_power_entry(entry, 0.0) is entry


def test_clip_power_entry_categorical_all_invalid_returns_none() -> None:
    entry = _entry(CategoricalSpace(type="categorical", options=[1.5, 2.5]))
    assert _clip_power_entry(entry, -1.0) is None


def test_clip_power_entry_categorical_keeps_non_numeric_and_bool_options() -> None:
    entry = _entry(
        CategoricalSpace(type="categorical", options=["auto", True, 1.5, 2.5])
    )
    clipped = _clip_power_entry(entry, 0.0)
    assert clipped is not None
    assert clipped.config.options == ["auto", True, 1.5]


def test_describe_entry_numeric_and_categorical() -> None:
    assert _describe_entry(_entry(_float(0.0, 3.0))) == "[0.0, 3.0]"
    assert (
        _describe_entry(_entry(CategoricalSpace(type="categorical", options=[1, 2])))
        == "[1, 2]"
    )


@pytest.mark.parametrize(
    ("y", "expected"),
    [
        ([-np.inf, np.nan, 2.0, -1.0], -1.0),
        ([np.nan, np.inf], None),
        ([], None),
        (["not-a-number"], None),
    ],
)
def test_target_min_ignores_non_finite_values(y: object, expected: float | None) -> None:
    assert _target_min(y) == expected


def test_target_domain_check_defaults() -> None:
    check = TargetDomainCheck()
    assert check.disqualify_reason is None
    assert check.clipped_entries == {}
    assert check.messages == ()


def test_unsupported_algorithm_passes_unchanged() -> None:
    check = check_target_domain("ridge", {}, [-1.0, 0.0, 1.0])
    assert check == TargetDomainCheck()


def test_non_finite_target_passes_fixed_domain_guard() -> None:
    assert check_target_domain("gammaregressor", {}, [np.nan, np.inf]) == (
        TargetDomainCheck()
    )


@pytest.mark.parametrize(
    ("algo", "y", "valid"),
    [
        ("gammaregressor", [0.0, 1.0], False),
        ("gammaregressor", [1e-12, 1.0], True),
        ("poissonregressor", [0.0, 1.0], True),
        ("poissonregressor", [-1e-12, 1.0], False),
    ],
)
def test_fixed_domain_boundaries(algo: str, y: list[float], valid: bool) -> None:
    check = check_target_domain(algo, {}, y)
    assert (check.disqualify_reason is None) is valid


def test_fixed_domain_disqualification_message_names_requirement() -> None:
    check = check_target_domain("gammaregressor", {}, [-2.0, 1.0])
    assert check.disqualify_reason is not None
    assert "gammaregressor requires y > 0" in check.disqualify_reason
    assert "min(y) = -2" in check.disqualify_reason
    assert "excluded before HPO" in check.disqualify_reason


def test_tweedie_without_power_uses_default_power() -> None:
    assert check_target_domain("tweedieregressor", {}, [-1.0, 1.0]) == (
        TargetDomainCheck()
    )
    assert check_target_domain("glm", {}, [-1.0, 1.0]) == TargetDomainCheck()


@pytest.mark.parametrize(
    ("power", "y", "valid"),
    [
        (0.0, [-1.0, 1.0], True),
        (-1.0, [-1.0, 1.0], True),
        (1.0, [-1.0, 1.0], False),
        (1.0, [0.0, 1.0], True),
        (2.0, [0.0, 1.0], False),
        (2.0, [1e-12, 1.0], True),
        ("0.5", [0.0, 1.0], True),
        ("0.5", [-1.0, 1.0], False),
    ],
)
def test_tweedie_fixed_power_validation(
    power: object, y: list[float], valid: bool
) -> None:
    check = check_target_domain("tweedieregressor", {"power": power}, y)
    assert (check.disqualify_reason is None) is valid


def test_tweedie_fixed_power_message() -> None:
    check = check_target_domain("glm", {"power": 1.5}, [-2.0, 1.0])
    assert check.disqualify_reason is not None
    assert "power=1.5" in check.disqualify_reason
    assert "min(y) = -2" in check.disqualify_reason


def test_tweedie_unconvertible_fixed_power_passes() -> None:
    assert check_target_domain("glm", {"power": object()}, [-1.0, 1.0]) == (
        TargetDomainCheck()
    )


def test_tweedie_search_space_fully_valid_passes() -> None:
    space = {"power": _entry(_float(-1.0, 0.0))}
    assert check_target_domain("glm", space, [-1.0, 1.0]) == TargetDomainCheck()


def test_tweedie_search_space_is_clipped_and_described() -> None:
    space = {"power": _entry(_float(0.0, 3.0))}
    check = check_target_domain("glm", space, [0.0, 1.0])
    assert check.disqualify_reason is None
    assert set(check.clipped_entries) == {"power"}
    clipped = check.clipped_entries["power"]
    assert clipped.config.high < 2.0
    assert len(check.messages) == 1
    assert "->" in check.messages[0]
    assert "min(y) = 0" in check.messages[0]


def test_tweedie_search_space_with_no_valid_power_is_disqualified() -> None:
    space = {"power": _entry(_float(1.0, 3.0))}
    check = check_target_domain("glm", space, [-1.0, 1.0])
    assert check.disqualify_reason is not None
    assert "no value of the glm power search range" in check.disqualify_reason
    assert "min(y) = -1" in check.disqualify_reason


def test_tweedie_categorical_search_space_is_clipped() -> None:
    space = {
        "power": _entry(CategoricalSpace(type="categorical", options=[0.5, 2.5]))
    }
    check = check_target_domain("tweedieregressor", space, [0.0, 1.0])
    assert check.disqualify_reason is None
    assert check.clipped_entries["power"].config.options == [0.5]
