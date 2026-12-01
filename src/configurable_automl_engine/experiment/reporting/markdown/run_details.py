"""Per-algorithm run detail section of the Markdown report."""

from __future__ import annotations

from configurable_automl_engine.common.definitions import RunStepStatus
from configurable_automl_engine.experiment.reporting.markdown.common import (
    EMPTY_CELL,
    escape_inline,
    format_params,
    format_score,
    format_seconds,
)
from configurable_automl_engine.experiment.result import AlgorithmRun, ExperimentResult

__all__ = ["render_run_details"]


def render_run_details(lines: list[str], result: ExperimentResult) -> None:
    """Append the per-run detail sections.

    Args:
        lines: The output buffer to append the run details to.
        result: The experiment result holding the algorithm records.

    Returns:
        None
    """
    lines.append("## Run details")
    lines.append("")
    if not result.runs:
        lines.append("_No algorithm records (an empty or failed run)._")
        lines.append("")
        return
    for record in result.runs:
        _render_one_run(lines, record)


def _render_one_run(lines: list[str], record: AlgorithmRun) -> None:
    """Append the detail block of one algorithm record."""
    title = escape_inline(record.algorithm)
    heading = (
        f"### {title} — phase {escape_inline(record.phase_name)} "
        f"({record.phase_action.value})"
    )
    lines.append(heading)
    lines.append("")
    lines.append(f"- Status: **{record.status.value}**")
    if record.status is RunStepStatus.completed:
        _render_completed_fields(lines, record)
    else:
        lines.append(f"- Reason: {escape_inline(record.error or EMPTY_CELL)}")
    if record.duration_seconds is not None:
        lines.append(f"- Duration: {format_seconds(record.duration_seconds)}")
    lines.append("")


def _render_completed_fields(lines: list[str], record: AlgorithmRun) -> None:
    """Append score, parameters and trial counters of a completed record."""
    lines.append(f"- Score (user semantics): {format_score(record.score)}")
    lines.append(f"- Best params: {format_params(record.params)}")
    lines.append(
        f"- Trials: evaluated {record.n_trials_evaluated}"
        f" (completed {record.n_trials_completed},"
        f" pruned {record.n_trials_pruned},"
        f" failed {record.n_trials_failed})"
        + (
            f" of {record.n_trials_requested} requested"
            if record.n_trials_requested is not None
            else ""
        )
    )
