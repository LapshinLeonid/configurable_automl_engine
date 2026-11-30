#!/usr/bin/env python3
"""Fail CI when a function body grows beyond the reviewed size budget.

The budget is the physical length of a function body with its docstring
removed. A function longer than ``MAX_BODY_LINES`` is allowed only when it is
recorded in ``scripts/function_size_baseline.json``; a baselined function may
shrink but must not grow. Regenerate the baseline with ``--update`` after an
intentional change.

Usage:
    python scripts/check_function_size.py
    python scripts/check_function_size.py --update
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = ROOT / "src"
BASELINE = ROOT / "scripts" / "function_size_baseline.json"
MAX_BODY_LINES = 100


def _body_lines(node: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    """Return the physical length of a function body without its docstring."""
    body = node.body
    if body and isinstance(body[0], ast.Expr):
        value = body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            body = body[1:]
    if not body:
        return 0
    return int(body[-1].end_lineno or body[-1].lineno) - body[0].lineno + 1


def _iter_functions(
    nodes: list[ast.stmt], prefix: str = ""
) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Collect ``(qualified name, node)`` pairs from a statement list."""
    found: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = f"{prefix}{node.name}"
            found.append((name, node))
            found.extend(_iter_functions(node.body, prefix=f"{name}."))
        elif isinstance(node, ast.ClassDef):
            found.extend(_iter_functions(node.body, prefix=f"{prefix}{node.name}."))
    return found


def collect_function_sizes(
    source_root: Path, repo_root: Path | None = None
) -> dict[str, int]:
    """Return ``"relative/path.py::qualified_name" -> body lines``."""
    base = repo_root if repo_root is not None else source_root.parent
    sizes: dict[str, int] = {}
    for path in sorted(source_root.rglob("*.py")):
        if path.name == "_version.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        relative = path.relative_to(base).as_posix()
        for name, node in _iter_functions(tree.body):
            sizes[f"{relative}::{name}"] = _body_lines(node)
    return sizes


def find_violations(
    current: dict[str, int],
    baseline: dict[str, int],
    *,
    max_lines: int = MAX_BODY_LINES,
) -> list[str]:
    """Return human-readable violations of the function-size budget."""
    violations: list[str] = []
    for key, lines in current.items():
        if lines <= max_lines:
            continue
        if key not in baseline:
            violations.append(
                f"{key} has {lines} lines (> {max_lines}) and is not in the baseline"
            )
        elif lines > baseline[key]:
            violations.append(f"{key} grew from {baseline[key]} to {lines} lines")
    return violations


def load_baseline(path: Path) -> dict[str, int]:
    """Load the baseline mapping from ``path``."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    functions = payload["functions"]
    return {str(key): int(value) for key, value in functions.items()}


def write_baseline(path: Path, current: dict[str, int]) -> None:
    """Write a baseline containing only functions above the budget."""
    payload = {
        "functions": {
            key: value
            for key, value in sorted(current.items())
            if value > MAX_BODY_LINES
        },
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Run the check and return the process exit code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--update",
        action="store_true",
        help="regenerate the baseline from the current source tree",
    )
    args = parser.parse_args(argv)

    current = collect_function_sizes(SOURCE_ROOT, ROOT)
    if args.update:
        write_baseline(BASELINE, current)
        print(f"Wrote {BASELINE}")
        return 0

    baseline = load_baseline(BASELINE)
    violations = find_violations(current, baseline)
    if violations:
        print("Function size budget violated:", file=sys.stderr)
        for violation in violations:
            print(f"  - {violation}", file=sys.stderr)
        return 1
    print(f"Function size budget OK ({len(baseline)} baselined function(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
