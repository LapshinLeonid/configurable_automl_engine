"""Outcome and honest-score sections of the Markdown report."""

from __future__ import annotations

from configurable_automl_engine.common.definitions import RunStatus
from configurable_automl_engine.experiment.reporting.markdown.common import (
    escape_inline,
    format_params,
    format_score,
    format_spread,
    repeat_note,
)
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["render_honest_scores", "render_outcome"]


def render_outcome(lines: list[str], result: ExperimentResult) -> None:
    """Append the outcome block (winner, score and parameters).

    Args:
        lines: The output buffer to append the outcome block to.
        result: The experiment result holding the winner information.

    Returns:
        None
    """
    lines.append("## Outcome")
    lines.append("")
    _render_winner(lines, result)
    if result.winner_score is not None:
        note = repeat_note(result)
        suffix = f"; {note}" if note else ""
        lines.append(
            f"- Winner score: "
            f"{format_spread(result.winner_score, result.score_std, result)} "
            f"({escape_inline(result.metric_user)} in user semantics — "
            f"{escape_inline(result.metric_direction.value)}{suffix})"
        )
    if result.winner_params:
        lines.append(f"- Winner params: {format_params(result.winner_params)}")
    if result.additional_metrics:
        rendered = ", ".join(
            f"{escape_inline(name)}: {format_score(value)}"
            for name, value in result.additional_metrics.items()
        )
        lines.append(f"- Additional metrics: {rendered}")
    lines.append("")


def _render_winner(lines: list[str], result: ExperimentResult) -> None:
    """Append the winner line for the run status."""
    if result.status is RunStatus.completed:
        lines.append(f"Winner: **{escape_inline(result.winner)}**")
    elif result.winner:
        # A run may fail after a winner was already determined; the
        # winner is still reported, together with the failure reason.
        lines.append(
            f"Winner (determined before the failure): "
            f"**{escape_inline(result.winner)}**"
        )
    else:
        lines.append("No winner (the experiment failed).")


def render_honest_scores(lines: list[str], result: ExperimentResult) -> None:
    """Append the honest out-of-sample estimates block.

    Args:
        lines: The output buffer to append the estimates to.
        result: The experiment result holding the honest scores.

    Returns:
        None
    """
    # The last flag tells whether the estimate itself is repeated. The
    # hold-out and BBC estimates stay single-split even in a repeated run,
    # so they render as plain scalars (no "± n/a").
    honest: list[tuple[str, float | None, float | None, str, bool]] = [
        (
            "Hold-out score",
            result.holdout_score,
            None,
            "honest out-of-sample estimate on the reserved outer hold-out",
            False,
        ),
        (
            "BBC score",
            result.bbc_score,
            None,
            "bias-corrected (BBC-CV) estimate of the selection procedure",
            False,
        ),
        (
            "OOF score",
            result.oof_score,
            result.oof_score_std,
            "pooled out-of-fold predictions (optimistic, not independent)",
            True,
        ),
    ]
    if all(score is None for _, score, _, _, _ in honest):
        return
    note = repeat_note(result)
    heading = "### Honest score estimates"
    if note is not None:
        heading += f" ({escape_inline(note)})"
    lines.append(heading)
    lines.append("")
    for name, score, std, semantics, repeated in honest:
        if score is None:
            continue
        rendered = (
            format_spread(score, std, result) if repeated else format_score(score)
        )
        lines.append(f"- {name}: **{rendered}** — {semantics}")
    if result.winner_score is not None:
        lines.append(
            "- Reference — winner (selection) score: "
            f"{format_spread(result.winner_score, result.score_std, result)} "
            "(optimistic)"
        )
    lines.append("")
