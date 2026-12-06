"""Purity heuristic: a function must not mutate a data mapping or array.

The scan flags a function when it mutates a parameter (``self`` and ``cls``
are never considered) that is declared as a mapping, a pandas frame / series
or a numpy array. Four mutation forms are recognized: subscript assignment
(``param[key] = ...``), attribute assignment (``param.attr = ...``),
augmented assignment (``param += ...``) and a mutating method call
(``param.update(...)``, ``param.clear()`` ...).

Plain ``list`` / ``Sequence`` parameters are intentionally out of scope: they
are the conventional ordered output buffer of the markdown renderers, so
flagging them would bury the signal. Configuration carriers, state owners and
result objects are not data containers by annotation either: mutating them is
the sanctioned owner pattern (``tests/test_ownership.py``) or an explicit
in-out contract, not an accidental mutation of caller data.

The one sanctioned exception is a pre-allocated numpy buffer that a function
fills in place; such buffers are named in ``ALLOWED_MUTATIONS`` with the
reason. Every other function must return a value instead of writing into an
argument, so the remaining mutating functions are pinned in
``REVIEWED_MUTATIONS`` and the scan must match that set exactly: fixing one
function while introducing a mutation elsewhere fails instead of silently
keeping the same count. Both tables must stay in sync with the code — a stale
entry fails the test.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import configurable_automl_engine

PACKAGE_ROOT = Path(configurable_automl_engine.__file__).parent

#: Calls that mutate their receiver in place.
MUTATING_METHODS = frozenset(
    {
        "add",
        "append",
        "clear",
        "difference_update",
        "discard",
        "extend",
        "fill",
        "insert",
        "intersection_update",
        "pop",
        "put",
        "remove",
        "reverse",
        "setdefault",
        "sort",
        "symmetric_difference_update",
        "update",
    }
)

#: Substrings that mark a parameter annotation as a mutable data container.
_CONTAINER_HINTS = (
    "array",
    "dataframe",
    "dict",
    "frame",
    "mapping",
    "params",
    "series",
    "trainresult",
)

#: The budget for functions that still mutate a data parameter.
MAX_MUTATING_FUNCTIONS = 15


@dataclass(frozen=True)
class Mutation:
    """One in-place mutation of a data parameter."""

    module: str
    function: str
    param: str
    line: int


#: (module, function, param, reason) of the pre-allocated numpy buffers that
#: are filled in place. Only numpy buffers whose docstring states the in-place
#: fill are allowed here; everything else must be fixed in the code.
ALLOWED_MUTATIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "hpo/evaluation.py",
        "_run_intermediate_folds",
        "oof_out",
        "pre-allocated numpy OOF buffer filled in place",
    ),
    (
        "hpo/evaluation.py",
        "_run_pooled_folds",
        "oof_out",
        "pre-allocated numpy OOF buffer filled in place",
    ),
    (
        "hpo/evaluation.py",
        "_score_fold_mean_once",
        "oof_out",
        "pre-allocated numpy OOF buffer filled in place",
    ),
    (
        "hpo/evaluation.py",
        "_score_holdout",
        "oof_out",
        "pre-allocated numpy OOF buffer filled in place",
    ),
    (
        "trainer_scoring.py",
        "_collect_fold_oof",
        "oof_expected_buffer",
        "pre-allocated numpy OOF buffer filled in place",
    ),
    (
        "trainer_scoring.py",
        "_collect_fold_oof",
        "oof_pred_buffer",
        "pre-allocated numpy OOF buffer filled in place",
    ),
    (
        "trainer_scoring.py",
        "_collect_fold_oof",
        "oof_y_buffer",
        "pre-allocated numpy OOF buffer filled in place",
    ),
)


#: (module, function, param, reason) of the data parameters that are still
#: mutated in place. The set is pinned: the scan must match it exactly, so
#: fixing one function while introducing a mutation elsewhere fails instead of
#: silently keeping the same count.
REVIEWED_MUTATIONS: tuple[tuple[str, str, str, str], ...] = (
    (
        "experiment/leaderboard.py",
        "_register_algorithm_names",
        "order",
        "fills the shared algorithm-order map",
    ),
    (
        "explain.py",
        "explain_permutation_importance",
        "X",
        "reorders the input frame columns for permutation importance",
    ),
    (
        "models.py",
        "_gpr_defaults",
        "hyperparams",
        "adds the GPR defaults to the caller's hyperparameter dict",
    ),
    (
        "models.py",
        "_inject_random_state",
        "hyperparams",
        "injects random_state into the caller's hyperparameter dict",
    ),
    (
        "models.py",
        "_isotonic_defaults",
        "hyperparams",
        "adds the isotonic defaults to the caller's hyperparameter dict",
    ),
    (
        "models.py",
        "_svr_defaults",
        "hyperparams",
        "adds the SVR defaults to the caller's hyperparameter dict",
    ),
    (
        "oversampling/columns.py",
        "_add_gaussian_noise",
        "df",
        "adds noise to the frame columns in place",
    ),
    (
        "oversampling/columns.py",
        "_restore_dtypes",
        "df",
        "restores the dtypes of the same frame in place",
    ),
    (
        "trainer_scoring.py",
        "_score_additional_metrics_on_fold",
        "add_raw",
        "accumulates the raw additional-metric values per fold",
    ),
    (
        "training_engine/artifact.py",
        "_add_repeat_statistics",
        "result",
        "populates the repeat-statistics keys of the result",
    ),
    (
        "training_engine/artifact.py",
        "_attach_honest_estimates",
        "result",
        "attaches the honest estimates to the result",
    ),
    (
        "training_engine/artifact.py",
        "_attach_oof_score",
        "result",
        "attaches the OOF score to the result",
    ),
    (
        "training_engine/artifact.py",
        "_attach_report_metadata",
        "result",
        "attaches the optional report sections to the result",
    ),
    (
        "training_engine/component.py",
        "_apply_worker_outcome",
        "phase_results",
        "the phase owner applies the worker outcome to the shared map",
    ),
    (
        "training_engine/component.py",
        "_build_and_attach_ensemble",
        "result",
        "attaches the ensemble to the result",
    ),
)


def _is_data_container(annotation: ast.expr | None) -> bool:
    """Whether an annotation denotes a mutable data container or array."""
    if annotation is None:
        return False
    text = ast.unparse(annotation).lower()
    return any(hint in text for hint in _CONTAINER_HINTS)


def _root_name(node: ast.AST) -> str | None:
    """The name at the root of an ``a.b[c].d`` chain (``None`` otherwise)."""
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


class _Scanner(ast.NodeVisitor):
    """Collect the in-place mutations of data-container parameters."""

    def __init__(self, module: str) -> None:
        self.module = module
        self.stack: list[str] = []
        self.containers: list[set[str]] = [set()]
        self.found: list[Mutation] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        args = node.args
        containers = {
            arg.arg
            for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]
            if arg.arg not in {"self", "cls"} and _is_data_container(arg.annotation)
        }
        self.stack.append(node.name)
        self.containers.append(self.containers[-1] | containers)
        self.generic_visit(node)
        self.containers.pop()
        self.stack.pop()

    def _check_target(self, target: ast.AST) -> None:
        if isinstance(target, (ast.Tuple, ast.List)):
            for element in target.elts:
                self._check_target(element)
            return
        if isinstance(target, ast.Starred):
            self._check_target(target.value)
            return
        if isinstance(target, (ast.Attribute, ast.Subscript)):
            self._report(_root_name(target), target)

    def _report(self, name: str | None, node: ast.AST) -> None:
        if name is None or name not in self.containers[-1] or not self.stack:
            return
        self.found.append(
            Mutation(
                self.module,
                ".".join(self.stack),
                name,
                getattr(node, "lineno", 0),
            )
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._check_target(target)
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        target = node.target
        if isinstance(target, ast.Name):
            # ``param += ...`` / ``param |= ...`` mutate the bound container
            # in place through ``__iadd__`` / ``__ior__``.
            self._report(target.id, node)
        else:
            self._check_target(target)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self._check_target(node.target)
        self.generic_visit(node)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            self._check_target(target)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        if isinstance(func, ast.Attribute) and func.attr in MUTATING_METHODS:
            self._report(_root_name(func.value), node)
        self.generic_visit(node)


def _modules() -> list[Path]:
    return sorted(
        path for path in PACKAGE_ROOT.rglob("*.py") if path.name != "_version.py"
    )


def find_mutations() -> list[Mutation]:
    """Scan the package for in-place mutations of data parameters."""
    found: list[Mutation] = []
    for path in _modules():
        module = path.relative_to(PACKAGE_ROOT).as_posix()
        scanner = _Scanner(module)
        scanner.visit(ast.parse(path.read_text(encoding="utf-8")))
        found.extend(scanner.found)
    return found


def _keys(mutations: list[Mutation]) -> set[tuple[str, str, str]]:
    return {(m.module, m.function, m.param) for m in mutations}


def test_only_reviewed_parameter_mutations() -> None:
    """The pinned set of mutating functions matches the scan exactly."""
    found = _keys(find_mutations())
    allowed = {(m[0], m[1], m[2]) for m in ALLOWED_MUTATIONS}
    reviewed = {(m[0], m[1], m[2]) for m in REVIEWED_MUTATIONS}
    assert len({(module, function) for module, function, _ in reviewed}) <= (
        MAX_MUTATING_FUNCTIONS
    )
    unexpected = sorted(found - allowed - reviewed)
    assert not unexpected, (
        "Functions mutate a data container they received; return a value "
        "instead (allow only pre-allocated numpy buffers):\n"
        + "\n".join(
            f"{module}::{function} mutates {param}"
            for module, function, param in unexpected
        )
    )
    stale = sorted(reviewed - found)
    assert not stale, f"Remove the fixed entries from REVIEWED_MUTATIONS: {stale}"


def test_allowlist_has_no_stale_entries() -> None:
    """Every allowlisted buffer is still detected, so entries do not rot."""
    found = _keys(find_mutations())
    stale = sorted({(m[0], m[1], m[2]) for m in ALLOWED_MUTATIONS} - found)
    assert not stale, f"Remove the fixed entries from ALLOWED_MUTATIONS: {stale}"


def test_reviewed_mutations_are_justified() -> None:
    """Every reviewed mutation carries a written reason."""
    for module, function, param, reason in REVIEWED_MUTATIONS:
        assert reason, f"{module}::{function} ({param}) has no reason"


def test_allowlist_entries_are_justified() -> None:
    """Each allowlisted buffer is a numpy array with a written reason."""
    for module, function, param, reason in ALLOWED_MUTATIONS:
        assert reason, f"{module}::{function} ({param}) has no reason"
        source = (PACKAGE_ROOT / module).read_text(encoding="utf-8")
        tree = ast.parse(source)
        annotations = _parameter_annotations(tree, function)
        assert param in annotations, f"{module}::{function} has no {param}"
        assert "array" in ast.unparse(annotations[param]).lower(), (
            f"{module}::{function} ({param}) is not a numpy array"
        )


def _parameter_annotations(tree: ast.Module, function: str) -> dict[str, ast.expr]:
    """Return the annotations of ``function``, skipping unannotated params."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
            node.name == function
        ):
            args = node.args
            return {
                arg.arg: arg.annotation
                for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]
                if arg.annotation is not None
            }
    raise AssertionError(f"function {function!r} not found")


# ── self-tests of the scanner ───────────────────────────────────────────────


def _scan(source: str, module: str = "some/module.py") -> set[tuple[str, str]]:
    scanner = _Scanner(module)
    scanner.visit(ast.parse(source))
    return {(m.function, m.param) for m in scanner.found}


def test_scanner_detects_every_mutation_form() -> None:
    """Subscript, attribute, augmented and mutating-method mutations."""
    source = """
def mutate(items: dict[str, int], frame: "DataFrame") -> None:
    items["k"] = 1
    items.update({})
    frame.attrs = {}
    frame["k"] += 1
"""
    assert _scan(source) == {("mutate", "items"), ("mutate", "frame")}


def test_scanner_detects_bare_name_augmented_assignment() -> None:
    """``param += ...`` / ``param |= ...`` mutate the container in place."""
    source = """
def mutate(values: "np.ndarray", mapping: dict[str, int]) -> None:
    values += 1
    mapping |= {"x": 1}
"""
    assert _scan(source) == {("mutate", "values"), ("mutate", "mapping")}


def test_scanner_reports_attributes_and_deletes() -> None:
    """Attribute assignment, deletion and augmented assignment are detected."""
    source = """
def mutate(frame: "DataFrame") -> None:
    frame.attrs = {}
    del frame["col"]
    frame["col"] += 1
"""
    assert _scan(source) == {("mutate", "frame")}


def test_scanner_ignores_self_and_non_containers() -> None:
    """``self`` and non-container parameters are not flagged."""
    source = """
class Builder:
    def build(self, name: str, scalars: dict[str, int]) -> None:
        self.name = name
        name.strip()
        scalars.update({})
"""
    assert _scan(source) == {("build", "scalars")}


def test_scanner_ignores_reads_and_rebinds() -> None:
    """Reading a container or rebinding the name is not a mutation."""
    source = """
def read(items: dict[str, int]) -> dict[str, int]:
    first = items["k"]
    items = {"k": first}
    return items
"""
    assert _scan(source) == set()


def test_scanner_handles_nested_functions() -> None:
    """A nested function is qualified by its enclosing function."""
    source = """
def outer(items: dict[str, int]) -> None:
    def inner() -> None:
        items["k"] = 1
    inner()
"""
    assert _scan(source) == {("outer.inner", "items")}
