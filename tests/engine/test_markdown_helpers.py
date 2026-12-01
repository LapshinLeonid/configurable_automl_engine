"""Focused tests of the shared Markdown rendering helpers and predicates.

The byte-for-byte golden tests exercise the helpers indirectly. These
tests pin the defensive branches that the goldens do not reach: missing
or non-finite values, alternative section keys, and the multi-split
predicates that decide whether a Sanity Gate section is rendered.
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest

from configurable_automl_engine.experiment.reporting.markdown.common import (
    EMPTY_CELL,
    NA,
    aggregation_label,
    escape_cell,
    escape_code_span,
    escape_inline,
    format_count,
    format_gap,
    format_number,
    format_params,
    format_score,
    format_seconds,
    format_spread,
    format_value_with_std,
    pick,
    repeat_count,
    repeat_note,
    text_items,
)
from configurable_automl_engine.experiment.reporting.markdown.sanity_gate import (
    has_aggregated_audit,
    has_repeat_markers,
    has_rmse_spread,
)


def _result(**values: Any) -> Any:
    """Build a minimal result-like object for the helpers under test."""
    return SimpleNamespace(**values)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("plain", "plain"),
        ("a|b", "a\\|b"),
        ("a\\b", "a\\\\b"),
        ("line\nbreak", "line break"),
        (" carriage\rreturn ", "carriage return"),
    ],
)
def test_escape_cell_handles_markdown_table_breakers(
    raw: str, expected: str
) -> None:
    """Pipes, backslashes and newlines are neutralized in table cells."""
    assert escape_cell(raw) == expected


def test_escape_inline_strips_and_flattens_newlines() -> None:
    """An inline value stays on one line and loses surrounding whitespace."""
    assert escape_inline("  heading\nline  ") == "heading line"


def test_escape_code_span_grows_the_fence() -> None:
    """A backtick run inside the value gets a longer fence."""
    assert escape_code_span("a`b") == "``a`b``"
    assert escape_code_span("plain") == "`plain`"


def test_format_score_renders_missing_and_numeric_values() -> None:
    """An absent score uses the empty-cell marker; a score has 3 decimals."""
    assert format_score(None) == EMPTY_CELL
    assert format_score(1.23456) == "1.235"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.23456, "1.235"),
        ("2.5", "2.500"),
        (None, NA),
        (math.nan, NA),
        (math.inf, NA),
        (-math.inf, NA),
        ("not-a-number", NA),
    ],
)
def test_format_number_never_raises_on_missing_or_non_finite(
    value: object, expected: str
) -> None:
    """Missing, malformed and non-finite numbers render as ``n/a``."""
    assert format_number(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (12, "12"),
        (12.0, "12"),
        (12.9, "12"),
        (None, NA),
        ("not-an-int", NA),
        (math.inf, NA),
    ],
)
def test_format_count_never_raises(value: object, expected: str) -> None:
    """Counts are rendered defensively from integer-like values."""
    assert format_count(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.239, "1.24s"),
        (0, "0.00s"),
        (None, EMPTY_CELL),
        (math.nan, NA),
        (math.inf, NA),
        ("not-a-duration", NA),
    ],
)
def test_format_seconds_never_raises(value: object, expected: str) -> None:
    """Durations are rendered defensively from numeric-like values."""
    assert format_seconds(value) == expected


def test_format_gap_honors_the_infinite_flag() -> None:
    """The explicit infinity flag wins over a missing/incorrect value."""
    assert format_gap(None, None, True) == "∞ (infinite)"
    assert format_gap(None, 0.5, True) == "∞ (infinite)"
    assert format_gap(1.5, 0.2, False) == "1.500 ± 0.200"
    assert format_gap(None, None, False) == NA


def test_format_value_with_std_renders_optional_spread() -> None:
    """A missing spread renders a plain value; a spread adds the ± form."""
    assert format_value_with_std(1.0, None) == "1.000"
    assert format_value_with_std(1.0, 0.5) == "1.000 ± 0.500"
    assert format_value_with_std(None, None) == NA


def test_pick_returns_the_first_present_key() -> None:
    """Alternative keys are tried in priority order, including ``None``."""
    assert pick({"b": 2}, "a", "b") == 2
    assert pick({"a": None, "b": 2}, "a", "b") is None
    assert pick({}, "a", "b") is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, []),
        ("", []),
        ("one", ["one"]),
        (["a", "", None, 3], ["a", "3"]),
        (("a", "b"), ["a", "b"]),
        (5, ["5"]),
    ],
)
def test_text_items_normalizes_strings_and_sequences(
    raw: object, expected: list[str]
) -> None:
    """A single string is not split into characters and empty items drop."""
    result = text_items(raw)
    if isinstance(raw, set):
        result = sorted(result)
    assert result == expected


def test_text_items_accepts_sets() -> None:
    """Sets are normalized to a list of strings."""
    assert sorted(text_items({"b", "a"})) == ["a", "b"]


def test_format_params_renders_mapping_or_placeholder() -> None:
    """Parameters become one escaped code span; an empty map is a dash."""
    assert format_params({}) == EMPTY_CELL
    rendered = format_params({"alpha": 0.1})
    assert "alpha=0.1" in rendered
    assert rendered.startswith("`") and rendered.endswith("`")


def test_repeat_count_defaults_to_one() -> None:
    """A missing or non-positive repeat count is treated as one split."""
    assert repeat_count(_result(n_repeats=None)) == 1
    assert repeat_count(_result(n_repeats=0)) == 1
    assert repeat_count(_result(n_repeats=3)) == 3


def test_aggregation_label_reads_the_config_snapshot() -> None:
    """The policy is ``mean``/``median`` with ``median`` as the fallback."""
    assert aggregation_label(_result(config={"general": {}})) == "median"
    assert (
        aggregation_label(
            _result(config={"general": {"split_aggregation": "mean"}})
        )
        == "mean"
    )
    assert (
        aggregation_label(
            _result(config={"general": {"split_aggregation": "unknown"}})
        )
        == "median"
    )
    assert aggregation_label(_result(config=None)) == "median"


def test_repeat_note_is_absent_for_one_split() -> None:
    """Only a repeated run gets an aggregation note."""
    assert repeat_note(_result(n_repeats=1, config={})) is None
    assert (
        repeat_note(
            _result(
                n_repeats=2,
                config={"general": {"split_aggregation": "mean"}},
            )
        )
        == "mean of 2 repeats"
    )


def test_format_spread_uses_scalar_for_one_split() -> None:
    """A single split ignores the (absent) spread."""
    single = _result(n_repeats=1, config={})
    assert format_spread(1.0, 0.5, single) == "1.000"


def test_format_spread_uses_plus_minus_for_repeats() -> None:
    """A repeated run renders the aggregate with its spread."""
    repeated = _result(n_repeats=2, config={})
    assert format_spread(1.0, 0.5, repeated) == "1.000 ± 0.500"
    assert format_spread(None, None, repeated) == "n/a ± n/a"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({}, False),
        ({"n_repeats": 2}, True),
        ({"n_repeats": 1}, False),
        ({"n_repeats": "2"}, True),
        ({"n_repeats": "bad"}, False),
        ({"n_valid_repeats": 3}, True),
        ({"diversity_ratio_std": 0.1}, True),
        ({"diversity_ratio_std": None}, False),
        ({"nested": [{"n_repeats": 2}]}, True),
        ("n_repeats", False),
        (None, False),
    ],
)
def test_has_repeat_markers(value: object, expected: bool) -> None:
    """Repeat markers are found at any nesting depth."""
    assert has_repeat_markers(value) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({}, False),
        ({"audit": {"candidate": {"n_valid_repeats": 2}}}, True),
        ({"audit": {"candidate": {"n_valid_repeats": 1}}}, False),
        ({"audit": {"candidate": {"n_valid_repeats": "x"}}}, False),
        ({"audit": {"candidate": {"unique_ratio_std": 0.1}}}, True),
        ({"audit": "not-a-mapping"}, False),
        ({"audit": {"candidate": "not-a-mapping"}}, False),
        ({"phase": {"audit": {"candidate": {"gap_median": 0.2}}}}, True),
        ([{"audit": {"candidate": {"n_valid_repeats": 2}}}], True),
    ],
)
def test_has_aggregated_audit(value: object, expected: bool) -> None:
    """Aggregation requires an explicit per-candidate aggregate."""
    assert has_aggregated_audit(value) is expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({}, False),
        ({"winner_rmse_oof_std": 0.1}, True),
        ({"winner_rmse_oof_std": None}, False),
        ({"rmse_oof_std": {"candidate": 0.2}}, True),
        ({"rmse_oof_std": {"candidate": None}}, False),
        ({"rmse_oof_std": "not-a-mapping"}, False),
    ],
)
def test_has_rmse_spread(value: dict[str, object], expected: bool) -> None:
    """An RMSE spread is detected on the winner and per candidate."""
    assert has_rmse_spread(value) is expected
