"""Leaderboard section of the Markdown report."""

from __future__ import annotations

from configurable_automl_engine.experiment.leaderboard import build_leaderboard
from configurable_automl_engine.experiment.reporting.markdown.common import (
    EMPTY_LEADERBOARD_ROW,
    escape_cell,
    format_score,
)
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["render_leaderboard"]


def render_leaderboard(lines: list[str], result: ExperimentResult) -> None:
    """Append the ranked-algorithms table.

    Args:
        lines: The output buffer to append the table to.
        result: The experiment result ranked by ``build_leaderboard``.

    Returns:
        None
    """
    lines.append("## Leaderboard")
    lines.append("")
    leaderboard = build_leaderboard(result)
    if not leaderboard:
        lines.append(EMPTY_LEADERBOARD_ROW)
        lines.append("")
        return
    lines.append("| Rank | Algorithm | Score | Trials | Phase |")
    lines.append("|-----:|:----------|------:|-------:|:------|")
    lines.extend(
        (
            f"| {entry.rank} "
            f"| {escape_cell(entry.algorithm)} "
            f"| {format_score(entry.score)} "
            f"| {entry.trials} "
            f"| {escape_cell(entry.phase)} |"
        )
        for entry in leaderboard
    )
    lines.append("")
