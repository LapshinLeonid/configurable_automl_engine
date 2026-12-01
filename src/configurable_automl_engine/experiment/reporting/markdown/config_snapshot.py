"""Configuration snapshot section of the Markdown report."""

from __future__ import annotations

import json

from configurable_automl_engine.experiment.result import ExperimentResult

__all__ = ["render_config"]


def render_config(lines: list[str], result: ExperimentResult) -> None:
    """Append the collapsed JSON configuration snapshot.

    Args:
        lines: The output buffer to append the snapshot to.
        result: The experiment result holding the configuration.

    Returns:
        None
    """
    # The config snapshot is validated JSON-safe by the model; no
    # `default=str` fallback — a non-serializable value must surface
    # as an error, not be silently masked as a string.
    lines.append("<details>")
    lines.append("<summary>Configuration snapshot</summary>")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(result.config, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("</details>")
    lines.append("")
