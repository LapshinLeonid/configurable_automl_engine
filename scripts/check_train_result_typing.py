#!/usr/bin/env python3
"""Validate the static type contract of ``TrainResult`` with mypy.

The check reveals the concrete key types of the ``TrainResult`` TypedDict and
verifies that an unknown key is rejected by the type checker. It runs mypy
over a small snippet; in CI the package analysis is already cached by the
preceding ``mypy src`` invocation, so the extra check is cheap.

Usage:
    python scripts/check_train_result_typing.py
"""

from __future__ import annotations

import sys
import tempfile
import textwrap
from pathlib import Path

from mypy import api

ROOT = Path(__file__).resolve().parent.parent
SNIPPET = textwrap.dedent(
    """
    import pandas as pd

    from configurable_automl_engine import TrainResult, train_best_model


    def _check(df: pd.DataFrame, result: TrainResult) -> None:
        reveal_type(train_best_model({}, df)["algorithm"])
        reveal_type(result["algorithm"])
        reveal_type(result["holdout_score"])
        reveal_type(result["bbc_score"])
        result["does_not_exist"]
    """
)


def _count_revealed_type(output: str, short: str, qualified: str) -> int:
    """Count both spellings mypy uses for a revealed builtin type."""
    return output.count(f'Revealed type is "{short}"') + output.count(
        f'Revealed type is "{qualified}"'
    )


def main() -> int:
    """Run mypy over the snippet and report contract violations."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        snippet = Path(tmp_dir) / "train_result_snippet.py"
        snippet.write_text(SNIPPET, encoding="utf-8")
        stdout, _stderr, status = api.run(
            [
                "--config-file",
                str(ROOT / "pyproject.toml"),
                "--follow-imports=silent",
                "--no-error-summary",
                str(snippet),
            ]
        )

    failures: list[str] = []
    if status == 0:
        failures.append("mypy accepted an unknown TrainResult key")
    if _count_revealed_type(stdout, "str", "builtins.str") != 2:
        failures.append('expected two revealed "str" keys')
    if _count_revealed_type(stdout, "float", "builtins.float") != 2:
        failures.append('expected two revealed "float" keys')
    if 'TypedDict "TrainResult" has no key "does_not_exist"' not in stdout:
        failures.append("mypy did not reject the unknown TrainResult key")

    if failures:
        print("❌ TrainResult typing check failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        print(stdout, file=sys.stderr)
        return 1

    print("✅ TrainResult typing check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
