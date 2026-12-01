"""Feature-importance section of the Markdown report."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

from configurable_automl_engine.common.casts import as_float
from configurable_automl_engine.experiment.reporting.markdown.common import (
    EMPTY_CELL,
    escape_cell,
    escape_inline,
    format_score,
)
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["render_explanations"]

#: Maximum importance rows rendered before the rest is summarized.
_MAX_ROWS = 20


def render_explanations(lines: list[str], result: ExperimentResult) -> None:
    """Render the stored explain() payload section (when present).

    The section renders the JSON-safe payload of the last
    ``explain()`` call (``ExperimentResult.explanations``): the
    method, the baseline (the metric score for the permutation
    importance, the mean prediction for SHAP) and the importance
    table (top rows, the rest summarized). It is skipped when the
    run never invoked explain — no dangling heading.

    Args:
        lines: The output buffer to append the section to.
        result: The experiment result holding the explain payload.

    Returns:
        None
    """
    payload = result.explanations
    if not payload:
        return
    importances = payload.get("importances") or []
    if not importances:
        return
    method = payload.get("method", "unknown")
    lines.append(f"## Feature importance ({escape_inline(str(method))})")
    lines.append("")
    _render_baseline(lines, payload)
    _render_importances(lines, importances)
    lines.append("")


def _render_baseline(lines: list[str], payload: Mapping[str, object]) -> None:
    """Append the baseline line of the explain payload."""
    baseline: str | None = None
    baseline_score = payload.get("baseline_score")
    baseline_prediction = payload.get("baseline_prediction")
    if baseline_score is not None:
        baseline = (
            f"{as_float(baseline_score):.3f} ({payload.get('metric_user', '')} "
            "in user semantics — positive RMSE/MAE, plain R²)"
        )
    elif baseline_prediction is not None:
        baseline = f"{as_float(baseline_prediction):.3f} (mean prediction)"
    if baseline is not None:
        lines.append(f"Baseline: **{escape_inline(baseline)}**.")
        lines.append("")


def _render_importances(lines: list[str], importances: object) -> None:
    """Append the importance table and the truncation note."""
    if not isinstance(importances, (list, tuple)):
        return
    lines.append("| # | Feature | Importance mean | Importance std |")
    lines.append("|--:|:--------|----------------:|---------------:|")
    for position, item in enumerate(importances[:_MAX_ROWS], start=1):
        if isinstance(item, dict):
            _render_importance_row(lines, position, item)
    if len(importances) > _MAX_ROWS:
        lines.append(f"_… and {len(importances) - _MAX_ROWS} more features._")


def _render_importance_row(
    lines: list[str], position: int, item: Mapping[str, object]
) -> None:
    """Append one importance row."""
    std = item.get("importance_std")
    std_cell = EMPTY_CELL if std is None else f"{as_float(std):.6f}"
    lines.append(
        f"| {position} "
        f"| {escape_cell(item.get('feature'))} "
        f"| {format_score(cast('float | None', item.get('importance_mean')))} "
        f"| {std_cell} |"
    )
