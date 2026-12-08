#!/usr/bin/env python3
"""Run the single event-driven mutation tier and enforce the per-module ratchet.

The mutation scope and the per-module test selection live in
``scripts/mutation_scope.json``. Every module listed there is mutated by the
same event-driven run (``push`` / ``pull_request``); the runner is never
scheduled and has no separate nightly tier. For each module the gate compares
the freshly measured kill rate with the rate recorded in
``scripts/mutation_baseline.json`` and fails when the module drops by more than
``ratchet_pp`` percentage points.

The per-module runs pass a module-qualified mutant-name glob to ``mutmut run``
and export ``MUTATION_MODULE_SCOPE`` to the pytest process, so the
``pytest_collection_modifyitems`` hook in ``tests/conftest.py`` selects only the
tests recorded for that module in the scope map. ``timeout`` and ``suspicious``
mutants are reported separately and counted as *not killed*, conservatively.

Usage:
    python scripts/run_mutation_tests.py
    python scripts/run_mutation_tests.py --module src/configurable_automl_engine/preprocessing/outliers.py
    python scripts/run_mutation_tests.py --module src/pkg/a.py --module src/pkg/b.py
    python scripts/run_mutation_tests.py --update-baseline
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SCOPE_PATH = REPOSITORY_ROOT / "scripts" / "mutation_scope.json"
BASELINE_PATH = REPOSITORY_ROOT / "scripts" / "mutation_baseline.json"
REPORT_PATH = REPOSITORY_ROOT / "mutation-report.json"
MUTANTS_DIR = REPOSITORY_ROOT / "mutants"
STATS_CACHE_PATH = MUTANTS_DIR / "mutmut-stats.json"
DEFAULT_RATCHET_PP = 2.0


@dataclass(frozen=True)
class ModuleStats:
    """Mutation outcome of one module, produced by the per-module run.

    Attributes:
        module: Repository-relative path of the mutated module.
        killed: Number of killed mutants.
        total: Total number of generated mutants (including not-checked ones).
        no_tests: Number of mutants no selected test covered.
        timeout: Number of mutants that exceeded the per-mutant budget.
        suspicious: Number of mutants with an ambiguous outcome.
        survived: Number of surviving mutants.
        not_checked: Number of generated mutants without a recorded outcome.
    """

    module: str
    killed: int
    total: int
    no_tests: int = 0
    timeout: int = 0
    suspicious: int = 0
    survived: int = 0
    not_checked: int = 0

    @property
    def rate(self) -> float:
        """Return the kill rate as a plain float (0.0 for an empty module)."""
        return self.killed / self.total if self.total else 0.0


@dataclass(frozen=True)
class Violation:
    """A single ratchet-gate failure for one module.

    Attributes:
        module: Repository-relative path of the offending module.
        reason: Human-readable explanation of the failure.
    """

    module: str
    reason: str


def load_scope(path: Path = SCOPE_PATH) -> dict[str, Any]:
    """Read and validate the mutation scope map.

    Args:
        path: Path of the scope map JSON file.

    Returns:
        The parsed scope map with a ``modules`` mapping and a ``ratchet_pp``.

    Raises:
        ValueError: If the scope map is malformed or has no modules.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    modules = data.get("modules")
    if not isinstance(modules, dict) or not modules:
        raise ValueError(f"Scope map {path} defines no modules.")
    for module, entry in modules.items():
        tests = entry.get("tests") if isinstance(entry, dict) else None
        if not isinstance(tests, list) or not tests:
            raise ValueError(f"Scope entry for {module!r} defines no tests.")
    return data


def load_baseline(path: Path = BASELINE_PATH) -> dict[str, Any]:
    """Read and validate the recorded mutation baseline.

    Args:
        path: Path of the baseline JSON file.

    Returns:
        The parsed baseline with a ``modules`` mapping and a ``ratchet_pp``.

    Raises:
        ValueError: If the baseline is malformed or records no modules.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    modules = data.get("modules")
    if not isinstance(modules, dict) or not modules:
        raise ValueError(f"Baseline {path} records no modules.")
    for module, recorded in modules.items():
        if (
            not isinstance(recorded, dict)
            or "killed" not in recorded
            or "total" not in recorded
        ):
            raise ValueError(f"Baseline entry for {module!r} is missing killed/total.")
    return data


def evaluate_gate(
    current: Mapping[str, ModuleStats],
    baseline: Mapping[str, Any],
    ratchet_pp: float,
) -> list[Violation]:
    """Compare the measured kill rates with the baseline and the ratchet.

    A module passes when its kill rate is greater than or equal to
    ``baseline_rate - ratchet_pp / 100``. The comparison is exact: both rates
    are represented as :class:`fractions.Fraction`, so the boundary value is
    inclusive without float rounding surprises. ``timeout`` and ``suspicious``
    mutants are already excluded from ``killed`` (counted as not killed).

    Args:
        current: Measured per-module statistics of the current run.
        baseline: Parsed baseline mapping with a ``modules`` sub-mapping.
        ratchet_pp: Allowed drop in percentage points (for example ``2.0``).

    Returns:
        The list of gate violations; empty when every module passes.
    """
    baseline_modules = baseline.get("modules", {})
    ratchet = Fraction(str(ratchet_pp)) / 100
    violations: list[Violation] = []
    for module in sorted(set(current) | set(baseline_modules)):
        stats = current.get(module)
        if stats is None:
            violations.append(
                Violation(module, "module missing from the mutation report")
            )
            continue
        if stats.total == 0:
            violations.append(
                Violation(module, "no mutants were evaluated (total == 0)")
            )
            continue
        if stats.no_tests > 0:
            violations.append(
                Violation(module, f"{stats.no_tests} mutant(s) have no matching tests")
            )
        if stats.not_checked > 0:
            violations.append(
                Violation(
                    module,
                    f"{stats.not_checked} mutant(s) were not evaluated",
                )
            )
        recorded = baseline_modules.get(module)
        if recorded is None:
            violations.append(Violation(module, "module missing from the baseline"))
            continue
        baseline_total = int(recorded["total"])
        if baseline_total == 0:
            violations.append(Violation(module, "baseline total is zero"))
            continue
        allowed = Fraction(int(recorded["killed"]), baseline_total) - ratchet
        if Fraction(stats.killed, stats.total) < allowed:
            violations.append(
                Violation(
                    module,
                    "kill rate "
                    f"{stats.rate:.2%} is below the baseline minus {ratchet_pp} pp "
                    f"(allowed floor {float(allowed):.2%})",
                )
            )
    return violations


def write_report(
    path: Path,
    current: Mapping[str, ModuleStats],
    violations: list[Violation],
    *,
    ratchet_pp: float,
    baseline_path: Path,
) -> None:
    """Write the machine-readable mutation report consumed by CI.

    Args:
        path: Destination of the JSON report.
        current: Measured per-module statistics of the current run.
        violations: Gate violations produced by :func:`evaluate_gate`.
        ratchet_pp: Allowed drop in percentage points recorded in the report.
        baseline_path: Baseline the gate compared against.
    """
    payload = {
        "version": 1,
        "ratchet_pp": ratchet_pp,
        "baseline": str(baseline_path),
        "passed": not violations,
        "modules": {
            module: {
                "killed": stats.killed,
                "total": stats.total,
                "rate": round(stats.rate, 4),
                "survived": stats.survived,
                "timeout": stats.timeout,
                "suspicious": stats.suspicious,
                "no_tests": stats.no_tests,
                "not_checked": stats.not_checked,
            }
            for module, stats in sorted(current.items())
        },
        "violations": [
            {"module": violation.module, "reason": violation.reason}
            for violation in violations
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _mutant_glob(module: str) -> str:
    """Return the module-qualified mutant-name glob passed to ``mutmut run``.

    ``mutmut`` 3.x has no ``--paths-to-mutate`` option; it selects the mutants
    to execute through the positional mutant-name patterns instead. The mutant
    keys are the dotted module path followed by the mangled function name, so a
    ``<module>.*`` pattern restricts the run to a single module.

    Args:
        module: Repository-relative path of the module, for example
            ``src/configurable_automl_engine/common/bbc_cv.py``.

    Returns:
        The glob matching every mutant of ``module``.
    """
    relative = module
    relative = relative.removeprefix("src/")
    relative = relative.removesuffix(".py")
    return relative.replace("/", ".") + ".*"


def _invalidate_stats_cache() -> None:
    """Drop mutmut's test/mutant association cache before a module run.

    The cache is keyed by the static pytest selection, not by the per-module
    ``MUTATION_MODULE_SCOPE`` environment variable. Removing it forces a full
    stats collection for the current module instead of reusing another
    module's association.
    """
    STATS_CACHE_PATH.unlink(missing_ok=True)


def _run_module(module: str, max_children: int | None) -> None:
    """Run ``mutmut`` for a single module with the module-scoped tests.

    Args:
        module: Repository-relative path of the module to mutate.
        max_children: Number of parallel mutmut workers, or ``None`` for the
            mutmut default.

    Raises:
        subprocess.CalledProcessError: If the mutmut run fails.
    """
    _invalidate_stats_cache()
    command = [sys.executable, "-m", "mutmut", "run"]
    if max_children is not None:
        command.extend(["--max-children", str(max_children)])
    command.append(_mutant_glob(module))
    env = os.environ.copy()
    env["MUTATION_MODULE_SCOPE"] = module
    env["MUTATION_SCOPE_PATH"] = str(SCOPE_PATH)
    subprocess.run(command, cwd=REPOSITORY_ROOT, env=env, check=True)


def _collect_module_stats(module: str) -> ModuleStats:
    """Read the per-module mutation outcome from mutmut's meta file.

    Args:
        module: Repository-relative path of the module to read.

    Returns:
        The statistics of the module for the run that just finished.
    """
    from mutmut.mutation.data import SourceFileMutationData
    from mutmut.stats import collect_stat

    data = SourceFileMutationData(path=module)
    data.load()
    stat = collect_stat(data)
    return ModuleStats(
        module=module,
        killed=stat.killed,
        total=stat.total,
        no_tests=stat.no_tests,
        timeout=stat.timeout,
        suspicious=stat.suspicious,
        survived=stat.survived,
        not_checked=stat.not_checked,
    )


def _current_commit() -> str:
    """Return the current ``HEAD`` commit hash, or an empty string."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPOSITORY_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return result.stdout.strip()


def _update_baseline(
    path: Path,
    current: Mapping[str, ModuleStats],
    ratchet_pp: float,
    *,
    merge: bool,
) -> None:
    """Rewrite the baseline from the measured statistics.

    Args:
        path: Destination of the baseline JSON file.
        current: Measured per-module statistics.
        ratchet_pp: Ratchet recorded in the new baseline.
        merge: When ``True``, keep baseline entries of modules that were not
            re-measured (used by ``--module``).
    """
    # The equivalent-mutant justifications are curated audit data; they must be
    # preserved even by a full update. Only the ``modules`` mapping is reset
    # unless the caller asked to merge a single ``--module`` measurement.
    existing: dict[str, Any] = load_baseline(path) if path.exists() else {}
    modules: dict[str, Any] = dict(existing.get("modules", {})) if merge else {}
    for module, stats in current.items():
        modules[module] = {
            "killed": stats.killed,
            "total": stats.total,
            "rate": round(stats.rate, 4),
        }
    payload = {
        "version": 1,
        "ratchet_pp": ratchet_pp,
        "recorded_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _current_commit(),
        "modules": dict(sorted(modules.items())),
        "equivalent_mutants": existing.get("equivalent_mutants", []),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command-line arguments.

    Args:
        argv: Optional argument list (defaults to ``sys.argv``).

    Returns:
        The parsed namespace.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--module",
        action="append",
        default=None,
        help=(
            "Mutate one module from the scope map; repeat the flag to mutate a "
            "group of modules (default: every module in the scope map)."
        ),
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=BASELINE_PATH,
        help="Baseline file to compare against (default: %(default)s).",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Record the measured rates as the new baseline instead of gating.",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=REPORT_PATH,
        help="Where to write the JSON report (default: %(default)s).",
    )
    parser.add_argument(
        "--max-children",
        type=int,
        default=None,
        help="Number of parallel mutation workers (mutmut default when omitted).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the event-driven mutation gate over the scope map.

    Args:
        argv: Optional argument list (defaults to ``sys.argv``).

    Returns:
        ``0`` when every module passes the ratchet (or the baseline was
        updated), ``1`` when the gate fails, and ``2`` when ``--module`` names
        a module that is not in the scope map.
    """
    args = _parse_args(argv)
    scope = load_scope()
    ratchet_pp = float(scope.get("ratchet_pp", DEFAULT_RATCHET_PP))
    modules = list(scope["modules"])
    if args.module:
        unknown = [name for name in args.module if name not in modules]
        if unknown:
            for name in unknown:
                print(
                    f"Unknown module {name!r}; not in the scope map.",
                    file=sys.stderr,
                )
            return 2
        selected = set(args.module)
        modules = [module for module in modules if module in selected]

    current: dict[str, ModuleStats] = {}
    for module in modules:
        print(f"Mutating {module}", flush=True)
        _run_module(module, args.max_children)
        current[module] = _collect_module_stats(module)

    if args.update_baseline:
        _update_baseline(args.baseline, current, ratchet_pp, merge=bool(args.module))
        print(f"Baseline updated: {args.baseline}")
        return 0

    baseline = load_baseline(args.baseline)
    if args.module:
        # A ``--module`` run deliberately covers a subset of the scope map, so
        # the gate must not flag the modules that were not measured.
        baseline = {
            **baseline,
            "modules": {
                module: recorded
                for module, recorded in baseline["modules"].items()
                if module in modules
            },
        }
    violations = evaluate_gate(current, baseline, ratchet_pp)
    write_report(
        args.report,
        current,
        violations,
        ratchet_pp=ratchet_pp,
        baseline_path=args.baseline,
    )
    for module, stats in sorted(current.items()):
        print(
            f"{module}: {stats.killed}/{stats.total} killed ({stats.rate:.1%}), "
            f"timeout={stats.timeout}, suspicious={stats.suspicious}, "
            f"no_tests={stats.no_tests}."
        )
    if violations:
        print("Mutation ratchet gate failed:", file=sys.stderr)
        for violation in violations:
            print(f"  - {violation.module}: {violation.reason}", file=sys.stderr)
        return 1
    print("Mutation ratchet gate passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
