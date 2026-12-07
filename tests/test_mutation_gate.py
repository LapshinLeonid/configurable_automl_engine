"""Tests for the pure ratchet-gate functions of the mutation runner.

These tests exercise the gate on artificially worsened baselines and never run
``mutmut``: the mutation scope and the recorded baseline are read from the
repository, but every statistic is constructed in memory.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "run_mutation_tests.py"
SCOPE_PATH = ROOT / "scripts" / "mutation_scope.json"
BASELINE_PATH = ROOT / "scripts" / "mutation_baseline.json"

MODULE_A = "src/pkg/a.py"
MODULE_B = "src/pkg/b.py"


def _load_script() -> ModuleType:
    """Load ``scripts/run_mutation_tests.py`` as an importable module."""
    spec = importlib.util.spec_from_file_location("run_mutation_tests", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _stats(
    module: str,
    killed: int,
    total: int,
    *,
    no_tests: int = 0,
    timeout: int = 0,
    suspicious: int = 0,
    survived: int | None = None,
    not_checked: int = 0,
) -> Any:
    """Build a :class:`ModuleStats` for the given module."""
    script = _load_script()
    if survived is None:
        survived = max(total - killed - no_tests - timeout - suspicious, 0)
    return script.ModuleStats(
        module=module,
        killed=killed,
        total=total,
        no_tests=no_tests,
        timeout=timeout,
        suspicious=suspicious,
        survived=survived,
        not_checked=not_checked,
    )


def _baseline(modules: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Build a baseline mapping around the given module entries."""
    return {"version": 1, "ratchet_pp": 2.0, "modules": modules}


# ── load_baseline ────────────────────────────────────────────────────────────


def test_load_scope_reads_recorded_modules(tmp_path: Path) -> None:
    """A well-formed scope map is returned with its module tests."""
    script = _load_script()
    path = tmp_path / "scope.json"
    path.write_text(
        json.dumps(
            {
                "modules": {MODULE_A: {"tests": ["tests/test_a.py"]}},
                "ratchet_pp": 2.0,
            }
        ),
        encoding="utf-8",
    )

    scope = script.load_scope(path)

    assert scope["modules"][MODULE_A]["tests"] == ["tests/test_a.py"]


def test_load_scope_rejects_empty_modules(tmp_path: Path) -> None:
    """A scope map without modules is rejected."""
    script = _load_script()
    path = tmp_path / "scope.json"
    path.write_text(json.dumps({"modules": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match="no modules"):
        script.load_scope(path)


def test_load_scope_rejects_entry_without_tests(tmp_path: Path) -> None:
    """A scope entry without tests is rejected."""
    script = _load_script()
    path = tmp_path / "scope.json"
    path.write_text(
        json.dumps({"modules": {MODULE_A: {"tests": []}}}), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="no tests"):
        script.load_scope(path)


def test_load_baseline_reads_recorded_modules(tmp_path: Path) -> None:
    """A well-formed baseline is returned with its module entries."""
    script = _load_script()
    path = tmp_path / "baseline.json"
    path.write_text(
        json.dumps(_baseline({MODULE_A: {"killed": 9, "total": 10, "rate": 0.9}})),
        encoding="utf-8",
    )

    baseline = script.load_baseline(path)

    assert baseline["modules"][MODULE_A]["killed"] == 9


def test_load_baseline_rejects_missing_modules(tmp_path: Path) -> None:
    """A baseline without a ``modules`` mapping is rejected."""
    script = _load_script()
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps({"version": 1}), encoding="utf-8")

    with pytest.raises(ValueError, match="no modules"):
        script.load_baseline(path)


def test_load_baseline_rejects_entry_without_counts(tmp_path: Path) -> None:
    """A module entry missing ``killed``/``total`` is rejected."""
    script = _load_script()
    path = tmp_path / "baseline.json"
    path.write_text(json.dumps(_baseline({MODULE_A: {"rate": 0.9}})), encoding="utf-8")

    with pytest.raises(ValueError, match="killed/total"):
        script.load_baseline(path)


# ── evaluate_gate: positive scenarios ────────────────────────────────────────


def test_gate_passes_when_equal_to_baseline() -> None:
    """Current equal to the baseline passes."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 900, "total": 1000, "rate": 0.9}})

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 900, 1000)}, baseline, 2.0
    )

    assert violations == []


def test_gate_passes_when_improved() -> None:
    """Current above the baseline passes."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 900, "total": 1000, "rate": 0.9}})

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 950, 1000)}, baseline, 2.0
    )

    assert violations == []


def test_gate_passes_when_drop_is_below_ratchet() -> None:
    """A drop smaller than the ratchet (baseline − 1.99 pp) passes."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 9800, "total": 10000, "rate": 0.98}})

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 9601, 10000)}, baseline, 2.0
    )

    assert violations == []


def test_gate_passes_at_exact_ratchet_boundary() -> None:
    """The boundary baseline − 2.0 pp is inclusive and passes."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 9800, "total": 10000, "rate": 0.98}})

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 9600, 10000)}, baseline, 2.0
    )

    assert violations == []


# ── evaluate_gate: negative scenarios ────────────────────────────────────────


def test_gate_fails_just_past_the_ratchet() -> None:
    """A drop of baseline − 2.01 pp fails."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 9800, "total": 10000, "rate": 0.98}})

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 9599, 10000)}, baseline, 2.0
    )

    assert len(violations) == 1
    assert violations[0].module == MODULE_A
    assert "below the baseline" in violations[0].reason


def test_gate_fails_on_three_point_drop() -> None:
    """A drop of baseline − 3 pp fails."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 9800, "total": 10000, "rate": 0.98}})

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 9500, 10000)}, baseline, 2.0
    )

    assert len(violations) == 1


def test_gate_fails_when_module_missing_from_baseline() -> None:
    """A measured module absent from the baseline fails."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 900, "total": 1000, "rate": 0.9}})

    violations = script.evaluate_gate(
        {
            MODULE_A: _stats(MODULE_A, 900, 1000),
            MODULE_B: _stats(MODULE_B, 900, 1000),
        },
        baseline,
        2.0,
    )

    assert [violation.module for violation in violations] == [MODULE_B]
    assert "missing from the baseline" in violations[0].reason


def test_gate_fails_when_module_missing_from_report() -> None:
    """A baselined module absent from the report fails."""
    script = _load_script()
    baseline = _baseline(
        {
            MODULE_A: {"killed": 900, "total": 1000, "rate": 0.9},
            MODULE_B: {"killed": 900, "total": 1000, "rate": 0.9},
        }
    )

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 900, 1000)}, baseline, 2.0
    )

    assert [violation.module for violation in violations] == [MODULE_B]
    assert "missing from the mutation report" in violations[0].reason


def test_gate_fails_when_some_mutants_have_no_tests() -> None:
    """``no_tests > 0`` fails even when the kill rate is high enough."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 900, "total": 1000, "rate": 0.9}})

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 990, 1000, no_tests=10)}, baseline, 2.0
    )

    assert len(violations) == 1
    assert "no matching tests" in violations[0].reason


def test_gate_fails_when_some_mutants_were_not_evaluated() -> None:
    """``not_checked > 0`` fails instead of shrinking the denominator."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 900, "total": 1000, "rate": 0.9}})

    violations = script.evaluate_gate(
        {MODULE_A: _stats(MODULE_A, 950, 1000, not_checked=50)}, baseline, 2.0
    )

    assert len(violations) == 1
    assert "not evaluated" in violations[0].reason


def test_gate_fails_when_total_is_zero() -> None:
    """``total == 0`` is an explicit failure, not a division by zero."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 900, "total": 1000, "rate": 0.9}})

    violations = script.evaluate_gate({MODULE_A: _stats(MODULE_A, 0, 0)}, baseline, 2.0)

    assert len(violations) == 1
    assert "total == 0" in violations[0].reason


# ── evaluate_gate: boundaries and status policy ──────────────────────────────


def test_gate_uses_exact_fraction_boundary() -> None:
    """The 0.965 baseline floor at exactly −2.0 pp passes, −2.1 pp fails."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 965, "total": 1000, "rate": 0.965}})

    assert (
        script.evaluate_gate({MODULE_A: _stats(MODULE_A, 945, 1000)}, baseline, 2.0)
        == []
    )
    assert script.evaluate_gate({MODULE_A: _stats(MODULE_A, 944, 1000)}, baseline, 2.0)


def test_gate_counts_timeout_and_suspicious_as_not_killed() -> None:
    """``timeout`` and ``suspicious`` mutants are not part of ``killed``."""
    script = _load_script()
    baseline = _baseline({MODULE_A: {"killed": 900, "total": 1000, "rate": 0.9}})
    stats = _stats(MODULE_A, 950, 1000, timeout=40, suspicious=10)

    assert stats.rate == pytest.approx(0.95)
    assert script.evaluate_gate({MODULE_A: stats}, baseline, 2.0) == []


def test_module_stats_rate_is_zero_without_mutants() -> None:
    """An empty module has a zero rate instead of a division error."""
    assert _stats(MODULE_A, 0, 0).rate == 0.0


# ── write_report ─────────────────────────────────────────────────────────────


def test_write_report_records_modules_and_violations(tmp_path: Path) -> None:
    """The report carries the module rates, the policy and the violations."""
    script = _load_script()
    path = tmp_path / "mutation-report.json"
    current = {MODULE_A: _stats(MODULE_A, 950, 1000, timeout=5)}
    violations = [script.Violation(MODULE_A, "kill rate dropped below the ratchet")]

    script.write_report(
        path,
        current,
        violations,
        ratchet_pp=2.0,
        baseline_path=Path("scripts/mutation_baseline.json"),
    )

    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["passed"] is False
    assert report["ratchet_pp"] == 2.0
    assert report["modules"][MODULE_A]["rate"] == 0.95
    assert report["modules"][MODULE_A]["timeout"] == 5
    assert report["violations"] == [
        {"module": MODULE_A, "reason": "kill rate dropped below the ratchet"}
    ]


def test_write_report_marks_a_clean_run_as_passed(tmp_path: Path) -> None:
    """A run without violations is marked as passed."""
    script = _load_script()
    path = tmp_path / "mutation-report.json"

    script.write_report(
        path,
        {MODULE_A: _stats(MODULE_A, 950, 1000)},
        [],
        ratchet_pp=2.0,
        baseline_path=Path("scripts/mutation_baseline.json"),
    )

    assert json.loads(path.read_text(encoding="utf-8"))["passed"] is True


# ── runner helpers and repository invariants ─────────────────────────────────


def test_mutant_glob_is_module_qualified() -> None:
    """The mutmut mutant-name glob is derived from the module path."""
    script = _load_script()

    assert (
        script._mutant_glob("src/configurable_automl_engine/common/bbc_cv.py")
        == "configurable_automl_engine.common.bbc_cv.*"
    )


# ── _update_baseline ─────────────────────────────────────────────────────────


def _write_baseline(path: Path, modules: dict[str, dict[str, Any]]) -> None:
    """Write a baseline with curated equivalent-mutant entries."""
    payload = {
        "version": 1,
        "ratchet_pp": 2.0,
        "recorded_at": "2026-01-01T00:00:00Z",
        "commit": "deadbeef",
        "modules": modules,
        "equivalent_mutants": [{"module": "pkg.a", "reason": "curated"}],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_update_baseline_full_preserves_equivalent_mutants(tmp_path: Path) -> None:
    """A full ``--update-baseline`` must not drop the audit data."""
    script = _load_script()
    path = tmp_path / "baseline.json"
    _write_baseline(path, {MODULE_A: {"killed": 9, "total": 10, "rate": 0.9}})

    script._update_baseline(
        path,
        {MODULE_B: _stats(MODULE_B, 8, 10)},
        2.0,
        merge=False,
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["equivalent_mutants"] == [{"module": "pkg.a", "reason": "curated"}]
    assert set(payload["modules"]) == {MODULE_B}
    assert payload["modules"][MODULE_B]["killed"] == 8
    assert payload["commit"] != "deadbeef"


def test_update_baseline_module_merges_other_modules(tmp_path: Path) -> None:
    """A ``--module`` update keeps the other baseline entries intact."""
    script = _load_script()
    path = tmp_path / "baseline.json"
    _write_baseline(
        path,
        {
            MODULE_A: {"killed": 9, "total": 10, "rate": 0.9},
            MODULE_B: {"killed": 5, "total": 10, "rate": 0.5},
        },
    )

    script._update_baseline(
        path,
        {MODULE_B: _stats(MODULE_B, 8, 10)},
        2.0,
        merge=True,
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert set(payload["modules"]) == {MODULE_A, MODULE_B}
    assert payload["modules"][MODULE_A] == {"killed": 9, "total": 10, "rate": 0.9}
    assert payload["modules"][MODULE_B]["killed"] == 8


def test_update_baseline_writes_a_fresh_file(tmp_path: Path) -> None:
    """Updating a missing baseline creates one without audit data."""
    script = _load_script()
    path = tmp_path / "baseline.json"

    script._update_baseline(path, {MODULE_A: _stats(MODULE_A, 9, 10)}, 2.0, merge=False)

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["equivalent_mutants"] == []
    assert payload["modules"][MODULE_A]["rate"] == 0.9


def test_scope_map_has_no_tier_key() -> None:
    """The scope map defines a single tier: no ``tiers``/``tier`` key exists."""
    scope = json.loads(SCOPE_PATH.read_text(encoding="utf-8"))

    assert "tiers" not in scope
    assert scope["ratchet_pp"] == 2.0
    assert scope["modules"]


def test_scope_map_test_paths_exist() -> None:
    """Every test file recorded in the scope map exists in the repository."""
    scope = json.loads(SCOPE_PATH.read_text(encoding="utf-8"))

    for module, entry in scope["modules"].items():
        for test in entry["tests"]:
            assert (ROOT / test).is_file(), (
                f"{module} records the missing test file {test}"
            )


def test_baseline_has_no_tier_key() -> None:
    """Baseline module entries record only killed/total/rate."""
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    assert "tiers" not in baseline
    for entry in baseline["modules"].values():
        assert set(entry) == {"killed", "total", "rate"}


def test_baseline_and_scope_cover_the_same_modules() -> None:
    """Every scope module is baselined and every baseline module is in scope."""
    script = _load_script()
    scope = json.loads(SCOPE_PATH.read_text(encoding="utf-8"))
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))

    assert set(scope["modules"]) == set(baseline["modules"])
    assert scope["ratchet_pp"] == baseline["ratchet_pp"]
    violations = script.evaluate_gate({}, baseline, baseline["ratchet_pp"])
    assert {violation.module for violation in violations} == set(baseline["modules"])
    assert all(
        "missing from the mutation report" in violation.reason
        for violation in violations
    )
