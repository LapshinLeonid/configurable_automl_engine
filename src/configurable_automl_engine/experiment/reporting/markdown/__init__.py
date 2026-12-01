"""Section renderers of the Markdown experiment report.

Each module owns one report section and exposes a ``render_*`` function
that appends its lines to the shared output buffer. ``MarkdownReporter``
only orders those calls; the shared escaping/formatting helpers live in
:mod:`~configurable_automl_engine.experiment.reporting.markdown.common`.
"""

from __future__ import annotations

__all__ = [
    "common",
    "config_snapshot",
    "ensemble",
    "explanations",
    "failure",
    "header",
    "leaderboard",
    "outcome",
    "run_details",
    "sanity_gate",
]
