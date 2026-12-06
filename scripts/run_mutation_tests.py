#!/usr/bin/env python3
"""Run mutation testing on the small pure modules and enforce the kill rate.

The scope and the pytest selection live in ``[tool.mutmut]`` of
``pyproject.toml``: only ``common/bbc_cv.py``, ``hpo/target_domain.py`` and
``preprocessing/outliers.py`` are mutated, and only the behaviour-oriented
tests marked ``mutation`` are run for every mutant. The default threshold is
the 70% killed-mutant target of the numerical core.

Usage:
    python scripts/run_mutation_tests.py
    python scripts/run_mutation_tests.py --threshold 0.8 --max-children 8
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
STATS_PATH = REPOSITORY_ROOT / "mutants" / "mutmut-cicd-stats.json"
DEFAULT_THRESHOLD = 0.70


def _run(command: list[str]) -> None:
    """Run a command in the repository root and fail on a non-zero exit."""
    subprocess.run(command, cwd=REPOSITORY_ROOT, check=True)


def _parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Minimum killed-mutant fraction (default: %(default)s).",
    )
    parser.add_argument(
        "--max-children",
        type=int,
        default=None,
        help="Number of parallel mutation workers (mutmut default when omitted).",
    )
    return parser.parse_args()


def main() -> int:
    """Run mutmut, read its statistics and check the kill-rate threshold."""
    args = _parse_args()
    mutation_command = [sys.executable, "-m", "mutmut", "run"]
    if args.max_children is not None:
        mutation_command.extend(["--max-children", str(args.max_children)])
    _run(mutation_command)
    _run([sys.executable, "-m", "mutmut", "export-cicd-stats"])

    stats = json.loads(STATS_PATH.read_text(encoding="utf-8"))
    total = int(stats["total"])
    killed = int(stats["killed"])
    if total == 0:
        print("Mutation testing produced no mutants.", file=sys.stderr)
        return 1
    if int(stats["no_tests"]) != 0:
        print(
            f"{stats['no_tests']} mutant(s) have no matching tests; the test "
            "selection in [tool.mutmut] is incomplete.",
            file=sys.stderr,
        )
        return 1

    kill_rate = killed / total
    print(
        "Mutation testing: "
        f"{killed}/{total} killed ({kill_rate:.1%}), "
        f"survived={stats['survived']}, timeout={stats['timeout']}, "
        f"suspicious={stats['suspicious']}, no_tests={stats['no_tests']}."
    )
    if kill_rate < args.threshold:
        print(
            f"Killed-mutant fraction {kill_rate:.1%} is below the required "
            f"{args.threshold:.1%}.",
            file=sys.stderr,
        )
        _run([sys.executable, "-m", "mutmut", "results"])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
