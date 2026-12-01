"""Failure section of the Markdown report."""

from __future__ import annotations

from configurable_automl_engine.experiment.reporting.markdown.common import (
    escape_inline,
)
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["render_failure"]


def render_failure(lines: list[str], result: ExperimentResult) -> None:
    """Append the failure message when the result carries one.

    Args:
        lines: The output buffer to append the failure block to.
        result: The experiment result that may carry a failure message.

    Returns:
        None
    """
    if result.error:
        lines.append("## Failure")
        lines.append("")
        lines.append(escape_inline(result.error))
        lines.append("")
