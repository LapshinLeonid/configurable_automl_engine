"""Byte-for-byte golden tests of the Markdown reporter.

The golden documents in ``golden/markdown/`` were produced by the reporter
before the section modules were split out. Every representative result
(a bare run, Sanity Gate, ensemble, explanations, repeated splits and an
aggregated audit) must keep rendering exactly the same bytes, so the
refactor cannot change a single character of the public output.

Set ``UPDATE_MARKDOWN_GOLDEN=1`` to regenerate the files after an
intentional, reviewed output change.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from configurable_automl_engine.experiment.reporting import MarkdownReporter
from tests.engine.golden_markdown_cases import CASES

GOLDEN_DIR = Path(__file__).resolve().parent / "golden" / "markdown"


@pytest.mark.parametrize("case_name", sorted(CASES), ids=sorted(CASES))
def test_markdown_output_matches_the_golden_file(case_name: str) -> None:
    """The rendered Markdown matches the committed reference byte for byte."""
    result = CASES[case_name]()
    rendered = MarkdownReporter().report(result)
    golden_path = GOLDEN_DIR / f"{case_name}.md"

    if os.environ.get("UPDATE_MARKDOWN_GOLDEN") == "1":
        golden_path.write_text(rendered, encoding="utf-8", newline="")

    expected = golden_path.read_text(encoding="utf-8")
    assert rendered == expected, (
        f"{golden_path.name} diverged from the reporter output; "
        "review the diff and regenerate with UPDATE_MARKDOWN_GOLDEN=1"
    )
