"""Shared rendering helpers of the Markdown report sections.

The helpers are pure functions: they escape untrusted configuration
values for Markdown, format scores, spreads and durations, and read the
optional multi-split metadata of an
:class:`~configurable_automl_engine.experiment.result.ExperimentResult`.
Keeping them in one module lets every section renderer stay small and
free of the repeated narrowing logic.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from configurable_automl_engine.common.casts import as_float, as_int
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = [
    "EMPTY_CELL",
    "EMPTY_LEADERBOARD_ROW",
    "NA",
    "UNTITLED",
    "aggregation_label",
    "escape_cell",
    "escape_code_span",
    "escape_inline",
    "format_count",
    "format_gap",
    "format_number",
    "format_params",
    "format_score",
    "format_seconds",
    "format_spread",
    "format_value_with_std",
    "pick",
    "repeat_count",
    "repeat_note",
    "text_items",
]

#: The placeholder of the run label when the result has none.
UNTITLED = "Untitled run"

#: The Markdown table cell rendering of an absent value.
EMPTY_CELL = "—"

#: The placeholder of a leaderboard with no ranked entries.
EMPTY_LEADERBOARD_ROW = (
    "_No ranked algorithms (no completed records with valid scores)._"
)

#: The placeholder of an absent or non-finite multi-split statistic.
NA = "n/a"


def escape_cell(value: object) -> str:
    """Escape ``value`` for one Markdown table cell.

    Pipes are escaped with a backslash (they would split the table row),
    newlines and carriage returns become spaces (a cell must stay on one
    line), and the surrounding whitespace is stripped. Everything else
    (``*``, ``#``, ``_``, ``<`` …) is safe inside a plain table cell.

    Args:
        value: The raw value to place inside a table cell.

    Returns:
        The escaped single-line cell text.
    """
    text = str(value)
    return (
        text.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\r", " ")
        .replace("\n", " ")
        .strip()
    )


def escape_inline(value: object) -> str:
    """Escape ``value`` for a plain Markdown line (headings, list items).

    Newlines become spaces (a heading or a list item must stay on one
    line); the surrounding whitespace is stripped. ``*``/``_``/``#`` in
    the middle of a text line do not start a new block in Markdown, so
    they are left readable.

    Args:
        value: The raw value to place on a Markdown line.

    Returns:
        The escaped single-line text.
    """
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def escape_code_span(value: object) -> str:
    """Render ``value`` as the content of a ``code span``.

    A backtick run inside the value would close the span early, so the
    value is wrapped with a longer backtick fence when it contains
    backticks (the CommonMark rule: a fence must be longer than any run
    inside).

    Args:
        value: The raw value to wrap in a code span.

    Returns:
        The value wrapped in a safe backtick fence.
    """
    text = str(value)
    fence = "`"
    while fence in text:
        fence += "`"
    return f"{fence}{text}{fence}"


def format_score(score: float | None) -> str:
    """Render one score cell (three decimal places, like the leaderboard).

    Args:
        score: The score in user semantics, or ``None`` when absent.

    Returns:
        The formatted score, or the empty-cell placeholder.
    """
    return EMPTY_CELL if score is None else f"{score:.3f}"


def format_number(value: object) -> str:
    """Render a number, or ``n/a`` for a missing/non-finite value.

    Report sections are JSON-safe mappings assembled by the engine; a
    circuit that could not be computed is serialized as ``None``, and a
    section may carry a raw NaN. Neither may crash the report, so both
    render as the explicit not-available marker.

    Args:
        value: A numeric value, numeric string, or ``None``.

    Returns:
        The value with three decimal places, or ``n/a``.
    """
    if value is None:
        return NA
    try:
        numeric = as_float(value)
    except (TypeError, ValueError):
        return NA
    if not math.isfinite(numeric):
        return NA
    return f"{numeric:.3f}"


def repeat_count(result: ExperimentResult) -> int:
    """Return the effective number of repeats recorded in the result.

    Args:
        result: The experiment result to inspect.

    Returns:
        The recorded repeat count, never smaller than one.
    """
    if result.n_repeats is None:
        return 1
    return max(int(result.n_repeats), 1)


def aggregation_label(result: ExperimentResult) -> str:
    """Return the per-repeat aggregation policy from the config snapshot.

    Args:
        result: The experiment result to inspect.

    Returns:
        ``"median"`` or ``"mean"``; ``"median"`` when the config is absent
        or the policy is unknown.
    """
    config = result.config if isinstance(result.config, dict) else {}
    general = config.get("general")
    if isinstance(general, dict):
        aggregation = general.get("split_aggregation")
        if aggregation in ("median", "mean"):
            return str(aggregation)
    return "median"


def repeat_note(result: ExperimentResult) -> str | None:
    """Render the repeat count/aggregation note.

    Args:
        result: The experiment result to inspect.

    Returns:
        The note for a repeated run, or ``None`` for a single split.
    """
    n_repeats = repeat_count(result)
    if n_repeats <= 1:
        return None
    return f"{aggregation_label(result)} of {n_repeats} repeats"


def format_spread(value: object, std: object, result: ExperimentResult) -> str:
    """Render an aggregate with its spread for a repeated-validation run.

    A single split renders as a plain scalar. For several
    repeats the value is shown as ``aggregate ± std``; an absent/non-finite
    spread renders as ``n/a`` instead of failing the whole report.

    Args:
        value: The aggregate value.
        std: The spread of the aggregate, if recorded.
        result: The experiment result that owns the repeat count.

    Returns:
        The formatted aggregate with an optional spread.
    """
    if repeat_count(result) <= 1:
        return format_score(value if value is None else as_float(value))
    return f"{format_number(value)} ± {format_number(std)}"


def format_value_with_std(value: object, std: object) -> str:
    """Render a section metric with an optional spread.

    Args:
        value: The metric value.
        std: The spread of the metric, if recorded.

    Returns:
        The value alone or in ``value ± std`` form.
    """
    if std is None:
        return format_number(value)
    return f"{format_number(value)} ± {format_number(std)}"


def pick(mapping: Mapping[str, object], *keys: str) -> object:
    """Return the first present value among the alternative section keys.

    Args:
        mapping: The section mapping to read.
        *keys: The alternative keys, in priority order.

    Returns:
        The value of the first present key, or ``None``.
    """
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def format_count(value: object) -> str:
    """Render an integer count, or ``n/a`` for a missing value.

    Args:
        value: An integer-like value, or ``None``.

    Returns:
        The integer rendered as text, or ``n/a``.
    """
    if value is None:
        return NA
    try:
        return str(as_int(value))
    except (TypeError, ValueError, OverflowError):
        return NA


def text_items(value: object) -> list[str]:
    """Normalize a report list-or-string value to a list of plain strings.

    A section may carry ``reasons`` as a single string instead of a list;
    iterating that string would split it into characters. Both shapes are
    rendered correctly.

    Args:
        value: A string, a sequence/set of values, or ``None``.

    Returns:
        The non-empty items converted to strings.
    """
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if item]
    return [str(value)]


def format_gap(value: object, std: object, infinite: object) -> str:
    """Render the generalization gap, honoring the explicit infinity flag.

    The engine serializes a non-finite gap as ``null`` plus
    ``generalization_gap_infinite: true``. The flag is authoritative: the
    report must show an infinite gap instead of the generic ``n/a`` marker.

    Args:
        value: The gap value.
        std: The spread of the gap, if recorded.
        infinite: Whether the gap was recorded as infinite.

    Returns:
        The formatted gap, including the explicit infinity marker.
    """
    if infinite:
        try:
            numeric = as_float(value)
        except (TypeError, ValueError):
            numeric = None
        if numeric is None or not math.isfinite(numeric):
            return "∞ (infinite)"
    return format_value_with_std(value, std)


def format_seconds(seconds: object) -> str:
    """Render one duration cell in seconds (two decimal places).

    Args:
        seconds: A duration in seconds, or ``None``.

    Returns:
        The formatted duration, the empty-cell placeholder, or ``n/a``.
    """
    if seconds is None:
        return EMPTY_CELL
    try:
        numeric = as_float(seconds)
    except (TypeError, ValueError):
        return NA
    if not math.isfinite(numeric):
        return NA
    return f"{numeric:.2f}s"


def format_params(params: Mapping[str, object]) -> str:
    """Render the best-parameters mapping as one inline-code cell.

    Args:
        params: The best-parameters mapping.

    Returns:
        The escaped inline-code cell, or the empty-cell placeholder.
    """
    if not params:
        return EMPTY_CELL
    inner = ", ".join(f"{key}={value!r}" for key, value in params.items())
    return escape_code_span(escape_cell(inner))
