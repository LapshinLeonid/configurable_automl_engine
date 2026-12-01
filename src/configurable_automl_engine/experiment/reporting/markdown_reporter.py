"""MarkdownReporter: the human-readable report of an experiment.

The report embeds the leaderboard (``build_leaderboard``) as a Markdown table, adds the run metadata, the winner block
and the per-run detail sections. Every value comes from the
:class:`~configurable_automl_engine.experiment.result.ExperimentResult`
model — the reporter never reaches into the engine and never imports
MLflow.

The section renderers live in the
:mod:`~configurable_automl_engine.experiment.reporting.markdown` package;
this module only assembles them in report order.

Semantics of the reported scores:

* the leaderboard and the winner block show the user-semantic scores
  (positive RMSE/MAE, plain R²) — the raw optimizer values, including
  the neg_-metric inversion, never reach the report;
* the honest out-of-sample estimates (``holdout_score``, ``bbc_score``,
  ``oof_score``) are shown in a dedicated block next to the optimistic
  winner score, each labeled with its semantics, so the reader can tell
  an independent estimate from the selection score.

Markdown safety: names, labels, parameters and error messages come from
arbitrary configuration and may contain table-breaking characters
(``|``, newlines), heading markers (``#``) or emphasis (``*``/``_``).
Every cell is escaped before it enters a table row.
"""

from __future__ import annotations

from configurable_automl_engine.experiment.reporting.base import (
    Reporter,
    ReporterArtifact,
)
from configurable_automl_engine.experiment.reporting.markdown import (
    config_snapshot,
    ensemble,
    explanations,
    failure,
    header,
    leaderboard,
    outcome,
    run_details,
    sanity_gate,
)
from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["MarkdownReporter"]


class MarkdownReporter(Reporter[ReporterArtifact]):
    """Render the experiment report as a Markdown document.

    The report structure (in order): the title (the run label), the run
    metadata block, the outcome (status, winner, honest-score
    semantics), the leaderboard table, the stored explain() payload
    (when the run recorded one), the per-run detail sections and
    the failure message for a failed run.

    Args:
        include_config: Embed the full configuration snapshot as a
            collapsed ``<details>`` JSON block (default ``True``).
    """

    def __init__(self, *, include_config: bool = True) -> None:
        self._include_config = include_config

    def report(self, result: ExperimentResult) -> ReporterArtifact:
        """Render the experiment result as a Markdown document.

        Args:
            result: The finished experiment result to render.

        Returns:
            ReporterArtifact: The rendered Markdown document.
        """
        lines: list[str] = []
        header.render_header(lines, result)
        header.render_metadata(lines, result)
        outcome.render_outcome(lines, result)
        outcome.render_honest_scores(lines, result)
        leaderboard.render_leaderboard(lines, result)
        sanity_gate.render_sanity_gate(lines, result)
        ensemble.render_ensemble(lines, result)
        explanations.render_explanations(lines, result)
        run_details.render_run_details(lines, result)
        failure.render_failure(lines, result)
        if self._include_config:
            config_snapshot.render_config(lines, result)
        return "\n".join(lines).rstrip() + "\n"
