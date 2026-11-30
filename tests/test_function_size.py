"""Tests for the function-size CI gate."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_function_size.py"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_function_size", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_module(path: Path, body_lines: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(f"    value_{index} = {index}\n" for index in range(body_lines))
    path.write_text(f"def long_function():\n{body}", encoding="utf-8")


def test_detects_new_101_line_function(tmp_path: Path) -> None:
    """A new 101-line function outside the baseline is a violation."""
    script = _load_script()
    module = tmp_path / "src" / "pkg" / "mod.py"
    _write_module(module, 101)

    sizes = script.collect_function_sizes(tmp_path / "src", tmp_path)
    key = "src/pkg/mod.py::long_function"
    assert sizes[key] == 101

    violations = script.find_violations(sizes, {})
    assert len(violations) == 1
    assert key in violations[0]


def test_exactly_100_lines_is_allowed(tmp_path: Path) -> None:
    """The boundary value 100 is within the budget."""
    script = _load_script()
    module = tmp_path / "src" / "pkg" / "mod.py"
    _write_module(module, 100)

    sizes = script.collect_function_sizes(tmp_path / "src", tmp_path)
    assert script.find_violations(sizes, {}) == []


def test_baselined_function_must_not_grow() -> None:
    """A baselined function may shrink but not grow."""
    script = _load_script()
    key = "src/pkg/mod.py::long_function"

    assert script.find_violations({key: 101}, {key: 101}) == []
    assert script.find_violations({key: 90}, {key: 101}) == []
    assert len(script.find_violations({key: 110}, {key: 101})) == 1


def test_repository_baseline_is_current_and_small() -> None:
    """The checked-in baseline matches the tree and holds at most 12 entries."""
    script = _load_script()
    current = script.collect_function_sizes(ROOT / "src", ROOT)
    baseline = script.load_baseline(ROOT / "scripts" / "function_size_baseline.json")

    assert script.find_violations(current, baseline) == []
    assert len(baseline) <= 12
    assert all(lines > script.MAX_BODY_LINES for lines in baseline.values())
