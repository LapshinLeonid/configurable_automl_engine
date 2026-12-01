"""Experimental ensemble section of the Markdown report."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from configurable_automl_engine.experiment.reporting.markdown.common import (
    escape_cell,
    escape_code_span,
    escape_inline,
    format_score,
)
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["render_ensemble"]


def render_ensemble(lines: list[str], result: ExperimentResult) -> None:
    """Render the experimental ensemble section (when present).

    The section shows the members table (rank, algorithm, validation
    score, weight), the effective ensemble size next to the requested
    one (``min(k, n)`` with a warning note when they differ) and the
    ensemble artifact path; the section is skipped when the result
    carries no ensemble (the feature is off or the step failed).

    Args:
        lines: The output buffer to append the section to.
        result: The experiment result holding the ensemble section.

    Returns:
        None
    """
    section = result.ensemble
    if not section:
        return
    members = section.get("members", [])
    if not members:
        # A section without members (unreachable via the engine: the
        # builder always assembles a non-empty list, and the result
        # validator checks JSON safety) renders nothing — no dangling
        # heading.
        return
    lines.append("## Ensemble (experimental)")
    lines.append("")
    _render_intro(lines, section, members)
    _render_size_note(lines, section)
    lines.append("")
    lines.append("| Rank | Algorithm | Score | Weight |")
    lines.append("|-----:|:----------|------:|-------:|")
    _render_members(lines, members)
    _render_comparison(lines, section.get("comparison"))
    _render_artifact(lines, section.get("artifact_path"))
    lines.append("")


def _render_intro(
    lines: list[str], section: Mapping[str, object], members: object
) -> None:
    """Append the weighted-average description line."""
    weight_method = section.get("weight_method")
    member_count = len(members) if isinstance(members, (list, tuple)) else 0
    lines.append(
        f"Weighted average of the top-{section.get('k_used', member_count)} "
        f"leaderboard models "
        f"(strategy: {escape_inline(str(section.get('strategy', 'weighted_average')))}"
        + (f", weights: {escape_inline(str(weight_method))}" if weight_method else "")
        + ")."
    )


def _render_size_note(lines: list[str], section: Mapping[str, object]) -> None:
    """Append the requested-vs-effective ensemble size note."""
    k_requested = section.get("k_requested")
    k_used = section.get("k_used")
    if (
        isinstance(k_requested, int)
        and isinstance(k_used, int)
        and k_requested != k_used
    ):
        lines.append(
            f"- Requested size k={k_requested} exceeds the available "
            f"candidates: min(k, n) = {k_used} member(s) used."
        )


def _render_members(lines: list[str], members: object) -> None:
    """Append the ensemble member rows."""
    if not isinstance(members, (list, tuple)):
        return
    for member in members:
        if isinstance(member, dict):
            _render_member(lines, member)


def _render_member(lines: list[str], member: Mapping[str, object]) -> None:
    """Append one ensemble member row."""
    rank = member.get("rank")
    lines.append(
        f"| {escape_cell(rank)} "
        f"| {escape_cell(member.get('algorithm'))} "
        f"| {format_score(cast('float | None', member.get('score')))} "
        f"| {format_score(cast('float | None', member.get('weight')))} |"
    )


def _render_comparison(lines: list[str], comparison: object) -> None:
    """Append the winner-vs-ensemble comparison block when recorded."""
    if not isinstance(comparison, dict):
        return
    winner_rmse = comparison.get("winner_rmse")
    ensemble_rmse = comparison.get("ensemble_rmse")
    if not (
        isinstance(winner_rmse, (int, float))
        and isinstance(ensemble_rmse, (int, float))
    ):
        return
    better = comparison.get("better")
    verdict = "tie" if better == "tie" else f"{escape_inline(better)} is better"
    metric = escape_inline(str(comparison.get("metric", "rmse")))
    n_repeats = comparison.get("n_repeats")
    n_repeats_used = comparison.get("n_repeats_used", n_repeats)
    policy = escape_inline(str(comparison.get("split_aggregation", "median")))
    lines.append("")
    lines.append("**Winner vs ensemble (aggregated OOF).**")
    lines.append(
        f"- {metric.upper()}: winner "
        f"{format_score(float(winner_rmse))}, ensemble "
        f"{format_score(float(ensemble_rmse))} — {verdict}."
    )
    lines.append(f"- Repeats: {n_repeats_used}/{n_repeats}; aggregation: {policy}.")


def _render_artifact(lines: list[str], artifact_path: object) -> None:
    """Append the ensemble artifact path when recorded."""
    if artifact_path:
        lines.append("")
        lines.append(
            f"Ensemble artifact: {escape_code_span(escape_cell(artifact_path))}"
        )
