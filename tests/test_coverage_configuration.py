"""Guards for coverage collection and the CI reporting pipeline."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_pyproject() -> dict[str, Any]:
    """Return the parsed root ``pyproject.toml``."""
    with (REPO_ROOT / "pyproject.toml").open("rb") as stream:
        return tomllib.load(stream)


def _load_workflow(path: Path) -> dict[str, Any]:
    """Return the parsed workflow YAML at ``path``."""
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _step_runs(steps: list[dict[str, Any]]) -> dict[str, str]:
    """Map every named step to its ``run`` script."""
    return {step["name"]: step.get("run", "") for step in steps}


def test_coverage_run_collects_branches_and_subprocesses() -> None:
    """The run configuration covers branches, threads and process workers."""
    run = _load_pyproject()["tool"]["coverage"]["run"]

    assert run["branch"] is True
    assert run["source"] == ["src"]
    assert run["parallel"] is True
    assert set(run["concurrency"]) == {"multiprocessing", "thread"}
    assert run["patch"] == ["subprocess"]


def test_coverage_threshold_is_ninety_percent() -> None:
    """The report gate fails below 90% coverage."""
    report = _load_pyproject()["tool"]["coverage"]["report"]

    assert report["fail_under"] == 90


def test_github_ci_combines_parallel_data_before_reporting() -> None:
    """GitHub CI merges worker data files and only then writes the report."""
    workflow = _load_workflow(REPO_ROOT / ".github" / "workflows" / "CI.yaml")
    steps = workflow["jobs"]["coverage"]["steps"]
    runs = _step_runs(steps)
    names = [step["name"] for step in steps]

    assert "coverage run --parallel-mode -m pytest" in runs["Run tests"]
    assert "coverage combine" in runs["Combine coverage data"]
    assert "coverage report" in runs["Report coverage"]
    assert "coverage xml" in runs["Write coverage XML"]
    assert names.index("Combine coverage data") < names.index("Report coverage")
    assert names.index("Report coverage") < names.index("Write coverage XML")


def test_sourcecraft_ci_combines_parallel_data_before_reporting() -> None:
    """SourceCraft test cubes defer reporting until the data is merged."""
    workflow = _load_workflow(REPO_ROOT / ".sourcecraft" / "ci.yaml")
    cubes = workflow["workflows"]["release-checks"]["tasks"][0]["cubes"]
    scripts = {cube["name"]: "\n".join(cube["script"]) for cube in cubes}

    engine_test_cubes = {
        name: script
        for name, script in scripts.items()
        if name == "run-tests" or name.startswith("run-tests-")
    }
    assert set(engine_test_cubes) == {
        "run-tests-a",
        "run-tests-b",
        "run-tests-c",
    }
    assert all(
        "coverage run --parallel-mode -m pytest" in script
        for script in engine_test_cubes.values()
    )
    assert "coverage run --parallel-mode -m pytest" in scripts["run-refactor-safety-net"]
    assert (
        "coverage run --parallel-mode -m pytest"
        in scripts["run-statistical-regression"]
    )

    cubes_by_name = {cube["name"]: cube for cube in cubes}
    report_needs = set(cubes_by_name["coverage-report"]["needs"])
    assert report_needs == set(engine_test_cubes) | {
        "run-refactor-safety-net",
        "run-statistical-regression",
    }

    report = scripts["coverage-report"]
    assert report.index("coverage combine") < report.index("coverage report")
    assert report.index("coverage report") < report.index("coverage xml")


def test_engine_contract_integration_runs_in_its_own_task() -> None:
    """The built-wheel smoke check runs in parallel without coverage data."""
    workflow = _load_workflow(REPO_ROOT / ".sourcecraft" / "ci.yaml")
    tasks = {
        task["name"]: task for task in workflow["workflows"]["quality-checks"]["tasks"]
    }

    quality_cube_names = {
        cube["name"] for cube in tasks["run-quality-checks"]["cubes"]
    }
    assert "engine-contract-integration" not in quality_cube_names

    engine_task = tasks["engine-contract-integration"]
    assert len(engine_task["cubes"]) == 1
    cube = engine_task["cubes"][0]
    assert "coverage-report" not in cube.get("needs", [])

    script = "\n".join(cube["script"])
    assert "bash scripts/setup_python311.sh" in script
    assert "pip install -e configurable-automl-contracts" in script
    assert 'pip install -e ".[all,test]"' in script
    assert "pip install build" in script
    assert "scripts/smoke_engine_install.py" in script
    assert "--expected-contract-version" in script
    assert "--forbid-source-root" in script
