"""Title and run metadata sections of the Markdown report."""

from __future__ import annotations

from configurable_automl_engine.experiment.reporting.markdown.common import (
    UNTITLED,
    escape_code_span,
    escape_inline,
    format_seconds,
)
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["render_header", "render_metadata"]


def render_header(lines: list[str], result: ExperimentResult) -> None:
    """Append the report title.

    Args:
        lines: The output buffer to append the title to.
        result: The experiment result whose label becomes the title.

    Returns:
        None
    """
    title = result.label or UNTITLED
    lines.append(f"# Experiment report: {escape_inline(title)}")
    lines.append("")


def render_metadata(lines: list[str], result: ExperimentResult) -> None:
    """Append the run metadata list.

    Args:
        lines: The output buffer to append the metadata block to.
        result: The experiment result holding the run metadata.

    Returns:
        None
    """
    lines.append("## Run metadata")
    lines.append("")
    lines.append(f"- Run ID: {escape_code_span(str(result.run_id))}")
    if result.engine_version:
        lines.append(f"- Engine version: {escape_inline(result.engine_version)}")
    lines.append(f"- Started: {escape_inline(result.started_at.isoformat())}")
    lines.append(f"- Finished: {escape_inline(result.finished_at.isoformat())}")
    lines.append(f"- Duration: {format_seconds(result.duration_seconds)}")
    lines.append(f"- Status: **{result.status.value}**")
    lines.append(
        f"- Metric: {escape_inline(result.metric_user)} "
        f"({escape_inline(result.metric_direction.value)})"
    )
    lines.append(
        f"- Validation: {escape_inline(result.resolved_validation)}"
        f" (folds: {result.resolved_n_folds})"
    )
    if result.resolved_validation == "train_test_split":
        test_size = result.resolved_test_size
        rendered = (
            f"{test_size} rows"
            if isinstance(test_size, int)
            else f"{test_size:.2f} of the data"
        )
        lines.append(f"- Hold-out size: {rendered}")
    if result.random_state is not None:
        lines.append(f"- Random state: {result.random_state}")
    lines.append("")
