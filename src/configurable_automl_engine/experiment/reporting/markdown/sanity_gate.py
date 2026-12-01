"""Sanity Gate section of the Markdown report.

The section is rendered only when a gate section carries multi-split
markers (see :func:`has_repeat_markers`); its predicates are pure
functions kept next to the renderer because they describe what the
section itself considers a repeated/aggregated report.
"""

from __future__ import annotations

from collections.abc import Mapping

from configurable_automl_engine.common.casts import as_int
from configurable_automl_engine.experiment.reporting.markdown.common import (
    EMPTY_CELL,
    NA,
    escape_cell,
    escape_inline,
    format_count,
    format_gap,
    format_seconds,
    format_value_with_std,
    pick,
    text_items,
)
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = [
    "has_aggregated_audit",
    "has_repeat_markers",
    "has_rmse_spread",
    "render_gate_audit",
    "render_sanity_gate",
]

#: Section keys that record a repeat count.
_REPEAT_COUNT_KEYS = frozenset({"n_repeats", "n_valid_repeats"})

#: Value-key suffixes that mark a recorded per-repeat aggregate.
_AGGREGATE_SUFFIXES = ("_std", "_median", "_mean")

#: The captions of the two possible aggregation states.
_AGGREGATED_CAPTION = (
    "Circuit values are aggregated over the repeated splits: "
    "the diversity/unique ratios and the generalization gap "
    "are medians of the per-repeat values. A spread is shown "
    "when the audit recorded one."
)
_REPRESENTATIVE_CAPTION = (
    "Circuit values are taken from one representative OOF "
    "repeat and are not aggregated over repeats."
)
_RMSE_SPREAD_CAPTION = (
    "The winner's `RMSE_oof` is aggregated over the repeats; "
    "its spread is shown where recorded."
)


def _count_above_one(value: object) -> bool:
    """True when ``value`` is an integer-like count greater than one."""
    try:
        return as_int(value) > 1
    except (TypeError, ValueError, OverflowError):
        return False


def _has_aggregate_key(mapping: Mapping[object, object]) -> bool:
    """True when ``mapping`` carries a non-null spread/median/mean value."""
    return any(
        isinstance(key, str) and key.endswith(_AGGREGATE_SUFFIXES) and item is not None
        for key, item in mapping.items()
    )


def has_repeat_markers(value: object) -> bool:
    """True when a report section carries multi-split aggregate markers.

    A section with a per-repeat spread (``*_std``), an explicit median key or
    a nested repeat count is a multi-split section even when the result-level
    ``n_repeats`` is absent (a deserialized result). Such a section is
    rendered instead of being silently dropped.

    Args:
        value: A report section, mapping, or nested value to inspect.

    Returns:
        ``True`` when the value contains multi-split markers.
    """
    if isinstance(value, dict):
        return any(_item_has_repeat_markers(key, item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(has_repeat_markers(item) for item in value)
    return False


def _item_has_repeat_markers(key: object, item: object) -> bool:
    """True when one mapping item alone marks a repeated section."""
    if isinstance(key, str) and key in _REPEAT_COUNT_KEYS:
        if _count_above_one(item):
            return True
    elif (
        isinstance(key, str) and key.endswith(_AGGREGATE_SUFFIXES) and item is not None
    ):
        return True
    return has_repeat_markers(item)


def has_aggregated_audit(value: object) -> bool:
    """True when a gate section actually records aggregated audit values.

    The section-level ``n_repeats`` alone does not prove aggregation: the
    trainer records it on every section, including the single-split one.
    A candidate is aggregated when its ``n_valid_repeats`` is greater than one
    or it carries an explicit per-repeat spread/median key. ``n_repeats`` is the
    trainer total and may stay above one when only a single valid repeat was
    audited, so it must not be used as the aggregation marker. Only an
    actually aggregated audit lets the report state that the circuits use
    the concatenated OOF / median gap.

    Args:
        value: A gate section, mapping, or nested value to inspect.

    Returns:
        ``True`` when at least one audit entry carries per-repeat aggregates.
    """
    if isinstance(value, dict):
        if _mapping_has_aggregated_audit(value):
            return True
        return any(has_aggregated_audit(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_aggregated_audit(item) for item in value)
    return False


def _mapping_has_aggregated_audit(value: Mapping[object, object]) -> bool:
    """True when the ``audit`` mapping of one section has aggregates."""
    audit = value.get("audit")
    if not isinstance(audit, dict):
        return False
    return any(
        _audit_entry_has_aggregates(item)
        for item in audit.values()
        if isinstance(item, dict)
    )


def _audit_entry_has_aggregates(item: Mapping[object, object]) -> bool:
    """True when one audit entry recorded per-repeat aggregates."""
    if _count_above_one(item.get("n_valid_repeats", 1)):
        return True
    return _has_aggregate_key(item)


def has_rmse_spread(value: Mapping[str, object]) -> bool:
    """True when a gate section records an ``RMSE_oof`` per-repeat spread.

    Args:
        value: The gate section mapping to inspect.

    Returns:
        ``True`` when the winner RMSE or a per-candidate RMSE has a spread.
    """
    if value.get("winner_rmse_oof_std") is not None:
        return True
    rmse_std = value.get("rmse_oof_std")
    return isinstance(rmse_std, dict) and any(
        spread is not None for spread in rmse_std.values()
    )


def render_sanity_gate(lines: list[str], result: ExperimentResult) -> None:
    """Render the Sanity Gate report sections of a repeated run.

    The Sanity Gate section is rendered only when the ``sanity_gate``
    mapping contains multi-split markers in at least one section (a
    candidate ``n_repeats > 1``, an explicit spread or a median/mean key);
    a fully single-split result renders no Sanity Gate section at all.
    Once rendered, every recorded section is printed: a section without
    its own repeat markers shows plain scalar values (its caption names
    one representative OOF repeat), regardless of the result-level repeat
    count. When the audit carries aggregates, the caption says so and uses
    their medians; otherwise the circuits are explicitly labelled as
    values of one representative repeat. A section-level ``RMSE_oof``
    spread is described separately because it does not aggregate the
    circuits. A missing/non-finite circuit statistic (a disabled or
    non-computable circuit) renders as ``n/a`` and never fails the report.

    The renderer is a pure function of the result: it only reads the
    JSON-safe ``sanity_gate`` mapping and never reaches into the engine.

    Args:
        lines: The output buffer to append the Sanity Gate sections to.
        result: The experiment result holding the Sanity Gate mapping.

    Returns:
        None
    """
    sections = result.sanity_gate
    if not sections or not has_repeat_markers(sections):
        return
    lines.append("## Sanity Gate")
    lines.append("")
    for phase_name, raw_section in sections.items():
        if isinstance(raw_section, dict):
            _render_phase(lines, str(phase_name), raw_section)


def _render_phase(
    lines: list[str], phase_name: str, raw_section: Mapping[str, object]
) -> None:
    """Render one phase of the Sanity Gate section."""
    if has_aggregated_audit(raw_section):
        lines.append(_AGGREGATED_CAPTION)
    else:
        lines.append(_REPRESENTATIVE_CAPTION)
    if has_rmse_spread(raw_section):
        lines.append(_RMSE_SPREAD_CAPTION)
    lines.append("")
    lines.append(f"### Phase {escape_inline(phase_name)}")
    lines.append("")
    _render_pool(lines, raw_section)
    _render_winner_rmse(lines, raw_section)
    _render_fallback(lines, raw_section)
    _render_overhead(lines, raw_section)
    _render_aggregates(lines, raw_section)
    audit = raw_section.get("audit")
    if isinstance(audit, dict) and audit:
        render_gate_audit(lines, audit)
    lines.append("")


def _render_pool(lines: list[str], raw_section: Mapping[str, object]) -> None:
    """Append the candidate pool line when the section records one."""
    pool = raw_section.get("pool")
    if isinstance(pool, (list, tuple)):
        rendered_pool = ", ".join(escape_inline(name) for name in pool)
        lines.append(f"- Pool: {rendered_pool}")


def _render_winner_rmse(lines: list[str], raw_section: Mapping[str, object]) -> None:
    """Append the winner's aggregated RMSE line."""
    winner_rmse = raw_section.get("winner_rmse_oof")
    winner_std = raw_section.get("winner_rmse_oof_std")
    if winner_rmse is not None or winner_std is not None:
        lines.append(
            f"- Winner RMSE_oof: **{format_value_with_std(winner_rmse, winner_std)}**"
        )


def _render_fallback(lines: list[str], raw_section: Mapping[str, object]) -> None:
    """Append the fallback-used line when the section records it."""
    if "fallback_used" in raw_section:
        fallback = bool(raw_section.get("fallback_used"))
        lines.append(f"- Fallback used: {'yes' if fallback else 'no'}")


def _render_overhead(lines: list[str], raw_section: Mapping[str, object]) -> None:
    """Append the overhead line when the section records it."""
    overhead = raw_section.get("overhead_seconds")
    if overhead is not None:
        lines.append(f"- Overhead: {format_seconds(overhead)}")


def _section_aggregates(
    raw_section: Mapping[str, object],
) -> list[tuple[str, object, object, bool]]:
    """Collect the three section-level circuit aggregates."""
    return [
        (
            "Diversity ratio",
            pick(
                raw_section,
                "diversity_ratio",
                "diversity_ratio_median",
                "diversity_ratio_mean",
            ),
            pick(raw_section, "diversity_ratio_std", "diversity_std"),
            False,
        ),
        (
            "Unique ratio",
            pick(
                raw_section,
                "unique_ratio",
                "unique_ratio_median",
                "unique_ratio_mean",
            ),
            pick(raw_section, "unique_ratio_std", "unique_std"),
            False,
        ),
        (
            "Generalization gap (median)",
            pick(
                raw_section,
                "generalization_gap",
                "generalization_gap_median",
                "gap_median",
            ),
            pick(raw_section, "generalization_gap_std", "gap_std"),
            True,
        ),
    ]


def _render_aggregates(lines: list[str], raw_section: Mapping[str, object]) -> None:
    """Append the section-level circuit aggregates."""
    for name, value, std, is_gap in _section_aggregates(raw_section):
        if value is None and std is None:
            continue
        rendered = (
            format_gap(value, std, raw_section.get("generalization_gap_infinite"))
            if is_gap
            else format_value_with_std(value, std)
        )
        lines.append(f"- {name}: **{rendered}**")


def render_gate_audit(lines: list[str], audit: Mapping[str, object]) -> None:
    """Render the per-candidate audit table of one gate section.

    Args:
        lines: The output buffer to append the audit table to.
        audit: The per-candidate audit mapping of one gate section.

    Returns:
        None
    """
    lines.append("")
    lines.append(
        "| Candidate | Valid | Diversity ratio | Unique ratio "
        "| Dead features | Generalization gap | Reasons |"
    )
    lines.append(
        "|:----------|:------|----------------:|------------:"
        "|--------------:|-------------------:|:--------|"
    )
    for candidate, raw_audit in audit.items():
        if isinstance(raw_audit, dict):
            _render_audit_row(lines, candidate, raw_audit)


def _render_audit_row(
    lines: list[str], candidate: object, raw_audit: Mapping[str, object]
) -> None:
    """Append one row of the per-candidate audit table."""
    valid = raw_audit.get("is_valid")
    valid_cell = "yes" if valid else "no" if valid is False else NA
    diversity = pick(
        raw_audit,
        "diversity_ratio",
        "diversity_ratio_median",
        "diversity_ratio_mean",
    )
    diversity_std = pick(raw_audit, "diversity_ratio_std", "diversity_std")
    unique = pick(
        raw_audit,
        "unique_ratio",
        "unique_ratio_median",
        "unique_ratio_mean",
    )
    unique_std = pick(raw_audit, "unique_ratio_std", "unique_std")
    gap = pick(
        raw_audit,
        "generalization_gap",
        "generalization_gap_median",
        "gap_median",
    )
    gap_std = pick(raw_audit, "generalization_gap_std", "gap_std")
    gap_cell = format_gap(
        gap,
        gap_std,
        raw_audit.get("generalization_gap_infinite"),
    )
    dead = pick(raw_audit, "dead_features_count", "dead_features")
    reason_text = _reason_text(raw_audit)
    lines.append(
        f"| {escape_cell(candidate)} "
        f"| {valid_cell} "
        f"| {format_value_with_std(diversity, diversity_std)} "
        f"| {format_value_with_std(unique, unique_std)} "
        f"| {format_count(dead)} "
        f"| {gap_cell} "
        f"| {escape_cell(reason_text)} |"
    )


def _reason_text(raw_audit: Mapping[str, object]) -> str:
    """Join the de-duplicated reasons and soft warnings of one candidate."""
    reason_parts = text_items(raw_audit.get("reasons")) + text_items(
        raw_audit.get("soft_warnings")
    )
    return "; ".join(dict.fromkeys(reason_parts)) or EMPTY_CELL
