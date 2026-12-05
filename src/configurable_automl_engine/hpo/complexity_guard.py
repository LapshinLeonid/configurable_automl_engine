"""Adaptive complexity guard for tree and boosting search spaces.

On small data the search ranges of tree/boosting hyperparameters are too
wide: trials are spent on values that do not change the model and the search
drifts toward overfit models. This guard tightens the ranges depending on
the row count (``n``) and the feature count. The user-facing description
lives in API_REFERENCE.md ("Complexity Guard configuration").

Two feature counts are used deliberately:

* **Original columns** (a categorical column counts as 1) drive the
  size-mode ratio ``n / p``: the one-hot expansion must not push
  large-but-wide data into a smaller size mode;
* **Features after preprocessing** (what the model sees, including one-hot
  columns and missing-value indicators) feed the rules that depend on the
  feature count — ``max_features`` and ``colsample_bytree``.

Two independent levels of restrictions:

* **Level A — lossless clipping.** Removes values that cannot change the
  model on data of the given size (for example, ``max_depth=25`` on 15 rows
  is equivalent to ``max_depth=6``). Safe, enabled by default. For
  ``min_samples_leaf`` the level A cap is a *physical* bound (larger leaves
  are unreachable on that sample size), not a claim about model quality:
  values below the cap still change the model.
* **Level B — regularization.** Deliberately shifts the space toward simpler
  models on small data. A heuristic, enabled by default and switched off
  independently. For boosting this includes the ``n_estimators`` budget
  (``n_estimators`` x ``learning_rate`` is the main complexity knob of a
  boosting ensemble — see :func:`_rule_boost_n_estimators_b`).
* **Time-only restrictions** (``n_estimators`` caps of the BAGGING ensembles:
  RF and Extra trees) are marked explicitly as "for time" rather than "for
  regularization": bagging averages independent trees, so more trees only
  reduce the variance of the ensemble.

The rules are declared declaratively (a rule table per algorithm and
parameter) so that new rules can be added without rewriting the mechanism.

Configuration is passed as a plain dataclass (:class:`ComplexityGuardConfig`)
so that the module stays decoupled from the Pydantic config schema
(:mod:`configurable_automl_engine.training_engine.config_parser`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TypedDict, cast

from pydantic import BaseModel

from configurable_automl_engine.hpo.complexity_rules import (
    _RULE_TABLE,
    BOOSTING_ALGORITHMS,
    TREE_ALGORITHMS,
    Rule,
    _apply_rule,
    _clamp_for_param,
    _is_fraction_param,
    _learning_rate_high,
    _small_boosting_rules,
)
from configurable_automl_engine.hpo.default_spaces import (
    FloatSpace,
    IntSpace,
    SearchSpaceEntry,
    align_entry_bounds,
)
from configurable_automl_engine.models import resolve_algorithm_name

# ─────────────────────────────── configuration ─────────────────────────────── #


class _ConfigKwargs(TypedDict, total=False):
    """Typed keyword arguments accepted by :class:`ComplexityGuardConfig`."""

    mode: str
    lossless: bool
    regularize: bool
    user_range_policy: str
    small_n_threshold: int
    small_np_ratio_threshold: float
    medium_n_threshold: int
    medium_np_ratio_threshold: float
    size_basis: str


@dataclass
class ComplexityGuardConfig:
    """Runtime configuration of the complexity guard.

    Attributes:
        mode: ``"off"`` — the guard is disabled; ``"warn"`` — restrictions
            are computed and logged but NOT applied; ``"apply"`` — computed
            and applied.
        lossless: Enable level A (lossless clipping).
        regularize: Enable level B (regularization heuristic).
        user_range_policy: ``"user_wins"`` — on an empty intersection with a
            user range the user range stays (an explicit setting beats the
            heuristic); ``"engine_wins"`` — the guard restriction is applied.
        small_n_threshold: ``n < threshold`` marks the "small" mode.
        small_np_ratio_threshold: ``n / p < threshold`` marks the "small"
            mode. The ratio uses the ORIGINAL column count (a categorical
            column counts as 1, before one-hot expansion).
        medium_n_threshold: ``n < threshold`` marks the "medium" mode.
        medium_np_ratio_threshold: ``n / p < threshold`` marks the "medium"
            mode. The ratio uses the ORIGINAL column count (a categorical
            column counts as 1, before one-hot expansion).
        size_basis: ``"rows"`` — ``n`` counts rows; ``"groups"`` — reserved
            for group-based validation (repeats of one group carry less
            information than independent rows). Only ``"rows"`` is used
            today.
    """

    mode: str = "apply"
    lossless: bool = True
    regularize: bool = True
    user_range_policy: str = "user_wins"
    small_n_threshold: int = 50
    small_np_ratio_threshold: float = 5.0
    medium_n_threshold: int = 300
    medium_np_ratio_threshold: float = 20.0
    size_basis: str = "rows"

    @classmethod
    def from_dict(
        cls, data: Mapping[str, object] | BaseModel | None
    ) -> ComplexityGuardConfig:
        """Build a config from a plain dict (e.g. ``model_dump`` of the schema).

        Accepts either a mapping or a Pydantic model exposing ``model_dump``
        (normalized with ``mode='json'`` so that enum fields become their
        string values). Unknown keys are ignored.

        Args:
            data: A mapping of field names to values, a Pydantic model, or
                ``None``.

        Returns:
            ComplexityGuardConfig: The populated config (defaults for missing
                keys).
        """
        if not data:
            return cls()
        if isinstance(data, BaseModel):
            data = data.model_dump(mode="json")
        allowed = set(cls.__dataclass_fields__)
        values = {k: v for k, v in data.items() if k in allowed}
        return cls(**cast(_ConfigKwargs, values))


# ─────────────────────────────── size mode ─────────────────────────────────── #


def resolve_size_mode(n: int, p_ratio: int, cfg: ComplexityGuardConfig) -> str:
    """Resolve the data-size mode by ``n`` and the ratio ``n / p``.

    The ratio uses the ORIGINAL column count (a categorical column counts
    as 1, i.e. before the one-hot expansion): the number of features the
    model sees after preprocessing is intentionally NOT used here, so that
    large-but-wide data (one-hot expanded) is not pushed into a smaller size
    mode. The post-preprocessing feature count still feeds the rules that
    depend on it (``max_features``, ``colsample_bytree``).

    Rules:
    * ``"small"``: ``n < small_n_threshold`` or ``n / p < small_np_ratio_threshold``;
    * ``"medium"``: ``n < medium_n_threshold`` or ``n / p < medium_np_ratio_threshold``
      (and not small);
    * ``"ordinary"``: everything else.

    Args:
        n: Number of rows in the training fold (``n_samples_eff``).
        p_ratio: Number of ORIGINAL columns for the ratio (a categorical
            column counts as 1).
        cfg: The guard configuration (holds the thresholds).

    Returns:
        str: ``"small"``, ``"medium"`` or ``"ordinary"``.
    """
    if n < cfg.small_n_threshold or _ratio(n, p_ratio) < cfg.small_np_ratio_threshold:
        return "small"
    if n < cfg.medium_n_threshold or _ratio(n, p_ratio) < cfg.medium_np_ratio_threshold:
        return "medium"
    return "ordinary"


def _ratio(n: int, p: int) -> float:
    """Return ``n / p`` guarding against a zero feature count."""
    if p <= 0:
        return float("inf")
    return n / p


# ─────────────────────────────── application ───────────────────────────────── #


def _leaf_size_param(space: Mapping[str, object], is_boosting: bool) -> str:
    """Name of the parameter that defines the leaf size for ``max_depth``.

    For boosting families the leaf size comes from ``min_child_weight``
    (approximately the minimum rows in a leaf for a squared loss) when it is
    present; otherwise from ``min_samples_leaf``. Trees use
    ``min_samples_leaf``."""
    if is_boosting and "min_child_weight" in space:
        return "min_child_weight"
    if "min_samples_leaf" in space:
        return "min_samples_leaf"
    return ""


def _effective_leaf_min(param: str, entry: SearchSpaceEntry | None, n: int) -> float:
    """Compute the effective minimum leaf size from a leaf-size range.

    For trees and GradientBoosting the leaf size comes from
    ``min_samples_leaf``; for XGBoost from ``min_child_weight`` when present.
    The entry is the FINAL range of the parameter (after the guard rules and
    the ``user_range_policy`` were applied), so the value reflects the
    resolved range — not the raw user range. When the parameter is absent,
    the sklearn/XGBoost default of 1 is used. A fractional
    ``min_samples_leaf`` (float in (0, 1)) is converted to rows
    (``value * n``) and the resulting absolute leaf size is returned.

    Args:
        param: The leaf-size parameter name (may be empty).
        entry: The final ``SearchSpaceEntry`` of the parameter.
        n: Number of rows.
    """
    if not param or entry is None:
        return 1.0
    config = entry.config
    if not isinstance(config, (IntSpace, FloatSpace)):
        return 1.0
    low, high = float(config.low), float(config.high)
    is_float = isinstance(config, FloatSpace)
    is_fraction = _is_fraction_param(param, is_float=is_float, low=low, high=high)
    if is_fraction:
        # The effective absolute leaf size: the fraction scaled to rows, at
        # least one row.
        return max(1.0, low * n)
    return max(1.0, low)


def _build_entry(
    entry: SearchSpaceEntry,
    low: float,
    high: float,
) -> SearchSpaceEntry:
    """Build a deep-copied entry with the new bounds preserving type/log scale.

    The upper bound is re-aligned to the step grid of a stepped range (e.g.
    an int step): a rule may compute ``high`` that does not lie on the grid,
    and Optuna would silently narrow such a range (``high`` is shifted down
    to the last grid point). When the aligned grid becomes empty, the range
    collapses to a single grid value — the parameter is fixed."""
    config = entry.config
    new_entry = entry.model_copy(deep=True)
    if isinstance(config, FloatSpace):
        new_entry.config = config.model_copy(update={"low": low, "high": high})
    else:
        low_i, high_i = round(low), round(high)
        low_i = min(low_i, high_i)
        new_entry.config = config.model_copy(update={"low": low_i, "high": high_i})
    return align_entry_bounds(new_entry)


def _domain_for_param(
    param: str, n: int, p: int, is_float: bool
) -> tuple[float, float]:
    """Full (unrestricted) domain of a parameter, for ``engine_wins``.

    Used when a user range conflicts with the guard: the guard restriction is
    computed from the parameter's full domain, not from the (possibly narrow)
    user range, so that e.g. ``min_samples_leaf`` level B yields ``[2, n/4]``
    regardless of the user's ``[1, 1]``.

    Args:
        param: The hyperparameter name.
        n: Number of rows.
        p: Number of features after preprocessing.
        is_float: Whether the parameter is a float in the search space (for
            ``max_features`` and ``min_samples_leaf`` the domain differs: a
            fraction vs a plain count).
    """
    if param == "min_samples_leaf" and is_float:
        # A float min_samples_leaf may be a fraction of the sample (0, 1).
        return 1e-9, 1.0
    if param in {"min_samples_leaf", "min_child_weight", "max_depth"}:
        return 1.0, float(max(n, 1))
    if param == "n_estimators":
        return 1.0, 10000.0
    if param in {"subsample", "colsample_bytree"}:
        return 1e-9, 1.0
    if param == "max_features":
        # float — a fraction of the features (0, 1]; int — a feature count.
        if is_float:
            return 1e-9, 1.0
        return 1.0, float(max(p, 1))
    if param == "reg_lambda":
        return 1e-9, 1e6
    return 0.0, 1e6


# ─────────────────────────── guard pass objects ────────────────────────────── #


@dataclass(frozen=True)
class GuardPassContext:
    """Immutable inputs of a single guard pass.

    One pass applies a subset of the rule table (``params``) with a single
    resolved ``leaf_min``. Grouping the inputs keeps :func:`_run_guard_rules`
    free of a long parameter list and makes a pass reproducible from one
    value.

    Attributes:
        rules: The rule table of the run (parameter name -> rule).
        params: The parameter names this pass is responsible for.
        leaf_min: Effective minimum leaf size in rows (at least 1).
        n: Number of rows in the training fold.
        p: Number of features after preprocessing.
        p_size: Number of ORIGINAL columns for the size-mode ratio, or the
            post-preprocessing count when not provided.
        user_keys: Names of parameters set explicitly by the user.
        cfg: The guard configuration.
        algo: The resolved algorithm name.
        size_mode: The resolved size mode (``"small"``/``"medium"``).
    """

    rules: tuple[tuple[str, Rule], ...]
    params: frozenset[str]
    leaf_min: float
    n: int
    p: int
    p_size: int | None
    user_keys: frozenset[str]
    cfg: ComplexityGuardConfig
    algo: str
    size_mode: str


@dataclass(frozen=True)
class GuardPassOutcome:
    """Result of a single guard pass, returned instead of mutating arguments.

    Attributes:
        applied_entries: Entries to write into the space (``apply`` mode only;
            empty in ``warn``/``off`` mode).
        computed_entries: The would-be entries of every applied rule,
            populated in ``warn`` mode too so that the resolved leaf range is
            readable after the rules.
        records: The log records of the pass, one per applied rule. Stored as
            a tuple so that the frozen dataclass is immutable by value, not
            only by reference.
    """

    applied_entries: dict[str, SearchSpaceEntry]
    computed_entries: dict[str, SearchSpaceEntry]
    records: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class _RuleTarget:
    """Numeric context of applying one rule to one entry.

    ``before`` is the entry's current bounds and ``target`` the range the rule
    wants. ``is_fraction`` records whether a fraction range was converted to
    rows before the rule applied.
    """

    param: str
    n: int
    before: tuple[float, float]
    target: tuple[float, float]
    is_float: bool
    is_fraction: bool


def _rule_target(
    entry: SearchSpaceEntry,
    rule: Rule,
    *,
    param: str,
    n: int,
    p: int,
    leaf_min: float,
) -> _RuleTarget | None:
    """Normalize an entry's range and compute the rule's target range.

    Returns ``None`` for a non-numeric entry. A fraction range (e.g. a float
    ``min_samples_leaf`` in (0, 1]) is converted to rows before the rule
    applies; the ``is_fraction`` flag lets the caller convert back.
    """
    config = entry.config
    if not isinstance(config, (IntSpace, FloatSpace)):
        return None
    is_float = isinstance(config, FloatSpace)
    low, high = float(config.low), float(config.high)
    is_fraction = _is_fraction_param(param, is_float=is_float, low=low, high=high)
    low_c, high_c = _apply_rule(rule, low, high, n, p, leaf_min, param, is_fraction)
    return _RuleTarget(param, n, (low, high), (low_c, high_c), is_float, is_fraction)


def _final_bounds(
    entry: SearchSpaceEntry, fallback: tuple[float, float]
) -> tuple[float, float]:
    """Bounds of a built entry; the step grid may re-align the upper bound."""
    config = entry.config
    if isinstance(config, (IntSpace, FloatSpace)):
        return float(config.low), float(config.high)
    return fallback


def _change_record(
    new_entry: SearchSpaceEntry,
    before: tuple[float, float],
    after: tuple[float, float],
    *,
    conflict: bool,
) -> dict[str, object]:
    """Build a log record for a rule that changed the range.

    The record documents the FINAL bounds: for a stepped range the upper
    bound may be re-aligned to the step grid inside ``_build_entry``
    (``after`` would otherwise claim a range Optuna silently narrows).
    """
    final_after = _final_bounds(new_entry, after)
    return {
        "before": list(before),
        "after": list(final_after),
        "conflict": conflict,
        "applied": True,
        "fixed": final_after[0] == final_after[1],
    }


def _engine_wins_range(
    rule: Rule,
    target: _RuleTarget,
    *,
    p: int,
    leaf_min: float,
) -> tuple[float, float]:
    """Recompute the rule range from the full domain for ``engine_wins``.

    The guard restriction is computed from the parameter's full domain, not
    from the (narrow) user range, so that e.g. ``min_samples_leaf`` level B
    yields ``[2, n/4]`` regardless of the user's ``[1, 1]``.
    """
    dom_low, dom_high = _domain_for_param(target.param, target.n, p, target.is_float)
    dom_fraction = _is_fraction_param(
        target.param, is_float=target.is_float, low=dom_low, high=dom_high
    )
    low_c, high_c = _apply_rule(
        rule, dom_low, dom_high, target.n, p, leaf_min, target.param, dom_fraction
    )
    return _clamp_for_param(
        target.param, low_c, high_c, target.n, is_float=target.is_float
    )


def _apply_user_range_rule(
    entry: SearchSpaceEntry,
    rule: Rule,
    target: _RuleTarget,
    *,
    p: int,
    leaf_min: float,
    cfg: ComplexityGuardConfig,
) -> tuple[SearchSpaceEntry, dict[str, object] | None]:
    """Apply a rule to a user-set parameter: narrow or resolve the conflict."""
    low, high = target.before
    low_c, high_c = target.target
    # The target range is intersected BEFORE clamping so that a genuinely
    # empty intersection is detected.
    new_low, new_high = max(low, low_c), min(high, high_c)
    conflict = new_low > new_high
    if conflict and cfg.user_range_policy == "user_wins":
        # The user range stays; the record carries the guard's target range
        # in ``rule_range`` so that the logger can report the conflict
        # without special-casing missing keys.
        return entry, {
            "conflict": True,
            "applied": False,
            "before": list(target.before),
            "after": list(target.before),
            "rule_range": [low_c, high_c],
        }
    if conflict:
        # engine_wins: the guard restriction is applied, recomputed from the
        # full domain so that it does not depend on the narrow user range.
        new_low, new_high = _engine_wins_range(rule, target, p=p, leaf_min=leaf_min)
    else:
        new_low, new_high = _clamp_for_param(
            target.param, new_low, new_high, target.n, is_float=target.is_float
        )
    after = (new_low, new_high)
    if not conflict and target.before == after:
        return entry, None
    new_entry = _build_entry(entry, *after)
    return new_entry, _change_record(new_entry, target.before, after, conflict=conflict)


def _apply_default_rule(
    entry: SearchSpaceEntry, target: _RuleTarget
) -> tuple[SearchSpaceEntry, dict[str, object] | None]:
    """Apply a rule to a default parameter: the target replaces the default."""
    low_c, high_c = _clamp_for_param(
        target.param, *target.target, target.n, is_float=target.is_float
    )
    after = (low_c, high_c)
    if target.before == after:
        return entry, None
    new_entry = _build_entry(entry, *after)
    return new_entry, _change_record(new_entry, target.before, after, conflict=False)


def _apply_rule_to_entry(
    entry: SearchSpaceEntry,
    rule: Rule,
    *,
    param: str,
    n: int,
    p: int,
    leaf_min: float,
    user_key: bool,
    cfg: ComplexityGuardConfig,
) -> tuple[SearchSpaceEntry, dict[str, object] | None]:
    """Apply a single rule to one search-space entry.

    The rule computes a target range that tightens the parameter. For a
    default (non-user) parameter the target range replaces the default one
    (the default spaces adapt automatically); for a user parameter the target
    range is intersected with the user's range and, on an empty intersection,
    ``cfg.user_range_policy`` decides (by default the user range wins: an
    explicit setting beats the heuristic).

    In all cases the result is a valid non-empty range: ``low <= high``, the
    int/float type and the log scale are preserved, and a range collapsed to
    a single value fixes the parameter (logged).

    Args:
        entry: The search-space entry to restrict.
        rule: The rule to apply.
        param: The hyperparameter name.
        n: Number of rows.
        p: Number of features.
        leaf_min: Effective minimum leaf size (for ``max_depth`` rules).
        user_key: Whether the parameter was set explicitly by the user.
        cfg: The guard configuration.
    """
    if rule.level == "A" and not cfg.lossless:
        return entry, None
    if rule.level == "B" and not cfg.regularize:
        return entry, None
    target = _rule_target(entry, rule, param=param, n=n, p=p, leaf_min=leaf_min)
    if target is None:
        return entry, None
    if user_key:
        return _apply_user_range_rule(
            entry, rule, target, p=p, leaf_min=leaf_min, cfg=cfg
        )
    return _apply_default_rule(entry, target)


def apply_complexity_guard(
    space: dict[str, object],
    algo: str,
    *,
    n: int,
    p: int,
    config: ComplexityGuardConfig | None = None,
    user_space_keys: Iterable[str] | None = None,
    p_size: int | None = None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Apply the adaptive complexity guard to a search space.

    Extends ``clip_search_space``: physical restrictions stay there, this
    guard tightens the tree/boosting ranges based on ``n`` and the feature
    count.

    The size mode (``small``/``medium``/``ordinary``) is resolved from the
    ratio ``n / p_size``, where ``p_size`` is the number of ORIGINAL columns
    (a categorical column counts as 1, before the one-hot expansion): the
    one-hot expansion must not push large-but-wide data into a smaller size
    mode. When ``p_size`` is not given, it falls back to ``p`` (a direct
    caller may pass only the post-preprocessing count). The rules that
    depend on the feature count (``max_features``, ``colsample_bytree``)
    always use ``p`` — the number of features after preprocessing (what the
    model sees).

    Args:
        space: The search space dict (parameter name -> ``SearchSpaceEntry``).
        algo: The algorithm name (case-insensitive).
        n: Number of rows in the training fold (``n_samples_eff``).
        p: Number of features after preprocessing.
        config: The guard configuration; ``None`` — the defaults.
        user_space_keys: Names of parameters set explicitly by the user
            (``algo.hyperparameters``). Defaults to an empty set.
        p_size: Number of ORIGINAL columns (a categorical column counts as
            1) used only for the size-mode ratio ``n / p``. ``None`` — fall
            back to ``p``.

    Returns:
        tuple[dict[str, object], list[dict[str, object]]]: The (possibly adjusted)
            space and the list of log records. In ``warn`` mode the space is
            returned unchanged while the records describe the would-be
            changes; in ``off`` mode both are empty.
    """
    cfg = config or ComplexityGuardConfig()
    algo = resolve_algorithm_name(algo)
    if cfg.mode == "off":
        return dict(space), []
    if algo not in TREE_ALGORITHMS and algo not in BOOSTING_ALGORITHMS:
        return dict(space), []

    is_boosting = algo in BOOSTING_ALGORITHMS
    size_mode = resolve_size_mode(n, p_size if p_size is not None else p, cfg)
    if size_mode == "ordinary":
        return dict(space), []

    rules = _RULE_TABLE[(size_mode, is_boosting)]
    if is_boosting and size_mode == "small":
        # The boosting n_estimators level B cap depends on the space's
        # learning_rate upper bound — rebuild the small boosting table with
        # the actual lr range of this run.
        rules = _small_boosting_rules(_learning_rate_high(space))
    rule_items = tuple(rules)
    user_keys = frozenset(user_space_keys or ())
    result = dict(space)
    logs: list[dict[str, object]] = []
    # Would-be computed entries (even of an unapplied warn run) so that the
    # resolved leaf range is readable after the rules.
    computed_entries: dict[str, SearchSpaceEntry] = {}

    # The leaf-size parameter is processed FIRST: its final range (after the
    # guard rules and ``user_range_policy``) defines ``leaf_min``, which the
    # ``max_depth`` rules use. Resolving it from the final range — not from
    # the raw user range — keeps ``max_depth`` consistent with the resolved
    # ``min_samples_leaf``/``min_child_weight`` (e.g. with engine_wins a user
    # ``min_samples_leaf=[1, 1]`` resolves to ``[2, n/4]`` and ``max_depth``
    # must use the resolved leaf_min=2, not the user's 1).
    leaf_param = _leaf_size_param(result, is_boosting)
    if leaf_param:
        first = _run_guard_rules(
            result,
            GuardPassContext(
                rules=rule_items,
                params=frozenset({leaf_param}),
                leaf_min=1.0,
                n=n,
                p=p,
                p_size=p_size,
                user_keys=user_keys,
                cfg=cfg,
                algo=algo,
                size_mode=size_mode,
            ),
        )
        result.update(first.applied_entries)
        computed_entries.update(first.computed_entries)
        logs.extend(first.records)

    raw_leaf_entry = computed_entries.get(leaf_param, result.get(leaf_param))
    leaf_entry = (
        raw_leaf_entry if isinstance(raw_leaf_entry, SearchSpaceEntry) else None
    )
    leaf_min = _effective_leaf_min(leaf_param, leaf_entry, n)
    # Invariant of the two-pass scheme: the second pass runs only with the
    # resolved leaf size (in rows, at least 1), never with a raw user value;
    # the first pass (the leaf-size rules) must not consume ``leaf_min``, so
    # the resolved value is always available before any consumer runs.
    if leaf_min < 1.0:
        raise ValueError(f"The resolved leaf size must be at least 1, got {leaf_min}.")
    # The leaf-size rules themselves do not use ``leaf_min`` (only the
    # ``max_depth`` rules do); report the resolved value in their records too
    # so that all records of the run carry the same effective leaf size.
    for record in logs:
        if record["param"] == leaf_param:
            record["leaf_min"] = leaf_min

    second = _run_guard_rules(
        result,
        GuardPassContext(
            rules=rule_items,
            params=frozenset(param for param, _ in rule_items) - {leaf_param},
            leaf_min=leaf_min,
            n=n,
            p=p,
            p_size=p_size,
            user_keys=user_keys,
            cfg=cfg,
            algo=algo,
            size_mode=size_mode,
        ),
    )
    result.update(second.applied_entries)
    computed_entries.update(second.computed_entries)
    logs.extend(second.records)

    return result, logs


def _run_guard_rules(
    space: Mapping[str, object],
    context: GuardPassContext,
) -> GuardPassOutcome:
    """Apply the guard rules of one pass, returning the would-be changes.

    ``space`` is read-only. The entries produced by earlier rules of the same
    pass are tracked locally so that the level A and level B rules of one
    parameter still chain, without mutating the caller's space.
    """
    applied_entries: dict[str, SearchSpaceEntry] = {}
    computed_entries: dict[str, SearchSpaceEntry] = {}
    records: list[dict[str, object]] = []
    for param, rule in context.rules:
        if param not in context.params:
            continue
        entry = applied_entries.get(param, space.get(param))
        if not isinstance(entry, SearchSpaceEntry):
            continue
        applied, record = _apply_rule_to_entry(
            entry,
            rule,
            param=param,
            n=context.n,
            p=context.p,
            leaf_min=context.leaf_min,
            user_key=param in context.user_keys,
            cfg=context.cfg,
        )
        if record is None:
            continue
        computed_entries[param] = applied
        record.update(
            {
                "algo": context.algo,
                "param": param,
                "level": rule.level,
                "size_mode": context.size_mode,
                "n": context.n,
                "p": context.p,
                "p_size": context.p_size if context.p_size is not None else context.p,
                "leaf_min": context.leaf_min,
                "reason": rule.reason,
                "user_range_policy": context.cfg.user_range_policy,
                "applied": record["applied"] and context.cfg.mode == "apply",
            }
        )
        records.append(record)
        if context.cfg.mode == "apply" and record.get("applied"):
            applied_entries[param] = applied
    return GuardPassOutcome(
        applied_entries=applied_entries,
        computed_entries=computed_entries,
        records=tuple(records),
    )
