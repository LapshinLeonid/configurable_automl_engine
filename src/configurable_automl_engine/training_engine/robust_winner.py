"""Robust winner selection over the trained finalists (Training Engine).

Holds ``select_robust_winner`` — the Sanity Gate audit of the finalists in
the ``off`` / ``active`` modes, the fallback ranking by circuit severity when
every candidate is rejected, and the audit-budget handling — with its ranking
and audit helpers. It may import ``state`` and ``sanity_gate`` and must not
import ``finalists``, ``select_steps`` or ``component``.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from enum import Enum

import numpy as np
import pandas as pd

from configurable_automl_engine.common.errors import TrainingError
from configurable_automl_engine.common.types import BoolArray, Series
from configurable_automl_engine.training_engine.config.sanity_gate import (
    SanityGateMode,
)

from .sanity_gate import Circuit, ModelSanityGate, SanityCheckResult
from .state import FinalistCandidate, RobustWinnerResult

_LOG = logging.getLogger(__name__)


# Circuit significance for the fallback criterion: D > A > B > C.
# The higher the rank, the "heavier" the violation. Ranks are fixed in code.
# Note: in the warn mode of circuit D no violation (neither a finite gap
# above the threshold nor an infinite gap from division by zero) produces a
# reason — everything goes to soft_warnings and does not take part in the
# fallback ranking; the D rank (3) applies only to the reject mode.
_CIRCUIT_RANK: dict[Circuit, int] = {
    Circuit.A: 2,  # A — diversity
    Circuit.B: 1,  # B — unique
    Circuit.C: 0,  # C — dead features
    Circuit.D: 3,  # D — generalization gap (the most severe)
}


def _circuit_rank(circuit: Circuit | None) -> int:
    """Significance rank of a circuit (D > A > B > C).

    The circuit identity is structured data attached to the audit result, so
    the rank never depends on the wording of a reason. ``None`` (a reason not
    tied to a circuit) is treated as the least significant (rank 0) — a
    defensive fallback so the fallback ranking never fails on custom reasons.

    Returns:
        int: The significance rank (0..3); 3 — circuit D, 2 — A, 1 — B,
            0 — C/unknown.
    """
    if circuit is None:
        return 0
    return _CIRCUIT_RANK.get(circuit, 0)


def _severity_signature(audit: SanityCheckResult) -> tuple[int, ...]:
    """Violation severity signature for the fallback criterion.

    A tuple of circuit significance ranks sorted in descending order (the most
    severe violation first). A lexicographically smaller signature means a less
    problematic model given the same number of violated circuits. The ranks
    come from the structured ``reason_circuits`` of the audit, not from the
    reason text; a reason without structured circuit information is unknown
    (rank 0).

    Returns:
        tuple[int, ...]: The severity signature sorted in descending order.
    """
    circuits = audit.reason_circuits
    ranks = [
        _circuit_rank(circuits[index] if index < len(circuits) else None)
        for index in range(len(audit.reasons))
    ]
    return tuple(sorted(ranks, reverse=True))


def _common_row_mask(
    names: Sequence[str],
    candidates: Mapping[str, FinalistCandidate],
    y: object,
) -> BoolArray:
    """The common row set of the candidates (BBC-CV contract).

    The rows with a finite target that EVERY candidate predicted with a
    finite OOF value. A candidate whose OOF vector is missing or misaligned
    with the target makes the common set empty (it cannot be compared on any
    shared row). This is the split-design-independent part of the contract:
    the rows every configuration predicted — never a per-candidate private
    subset.

    Args:
        names: Candidates to intersect, in deterministic order.
        candidates: The candidate pool.
        y: The full target vector aligned with the OOF vectors.

    Returns:
        BoolArray: The boolean common-row mask (length of ``y``).
    """
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    common: BoolArray = np.asarray(np.isfinite(y_arr), dtype=bool)
    for name in names:
        vector = candidates[name].y_pred_oof
        if vector is None:
            return np.zeros(y_arr.shape[0], dtype=bool)
        arr = np.asarray(vector, dtype=float).reshape(-1)
        if arr.shape != y_arr.shape:
            return np.zeros(y_arr.shape[0], dtype=bool)
        common = common & np.asarray(np.isfinite(arr), dtype=bool)
    return np.asarray(common, dtype=bool)


def common_row_rmse(
    names: Sequence[str],
    candidates: Mapping[str, FinalistCandidate],
    y: object,
) -> tuple[dict[str, float | None], int]:
    """Per-candidate RMSE over the common row set (BBC-CV contract).

    Every candidate is scored on the SAME rows — the rows with a finite
    target that EVERY candidate predicted (see ``_common_row_mask``), so a
    candidate with non-finite predictions on a row another candidate
    predicted is compared on the shrunken common set (its own better-covered
    rows never give it a better score), and when fewer than two common rows
    remain no candidate gets a value at all.

    Args:
        names: Candidates to score, in deterministic order.
        candidates: The candidate pool.
        y: The full target vector aligned with the OOF vectors.

    Returns:
        tuple[dict[str, float | None], int]: The per-candidate common-row RMSE
            (``None`` for every candidate when fewer than two common rows
            remain) and the number of common rows.
    """
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    common = _common_row_mask(names, candidates, y_arr)
    n_common = int(common.sum())
    if n_common < 2:
        return dict.fromkeys(names), n_common
    y_common = y_arr[common]
    scores: dict[str, float | None] = {}
    for name in names:
        arr = np.asarray(candidates[name].y_pred_oof, dtype=float).reshape(-1)
        scores[name] = float(np.sqrt(np.mean((arr[common] - y_common) ** 2)))
    return scores, n_common


def _best_by_rmse_oof(
    names: Sequence[str], rmse_scores: Mapping[str, float | None]
) -> str:
    """Select the candidate with the best (minimal) common-row ``RMSE_oof``.

    The compared value is the candidate's RMSE over the common row set of the
    pool (``common_row_rmse``) — every candidate is scored on the SAME rows,
    so a candidate with non-finite predictions cannot win on a private
    subset.

    Tie-break: on equal ``RMSE_oof`` the first in list order wins (the pool
    order is deterministic).

    Args:
        names: Candidates in deterministic order.
        rmse_scores: The precomputed common-row RMSE per candidate.

    Raises:
        TrainingError: If the common row set has fewer than two rows (no
            candidate has a comparable estimate). It is a ``RuntimeError``,
            so the run fails with a recorded failed ``ExperimentResult``
            instead of silently ranking on an incomparable estimate.
    """
    if len(names) == 1:
        # A single valid candidate wins without any comparison: there is no
        # common row set to constrain and no tie to break.
        return names[0]
    # Narrow the scores to plain floats here: a ``None`` score means the
    # common row set has fewer than two rows, so no candidate has a
    # comparable estimate.
    values: dict[str, float] = {}
    for name in names:
        value = rmse_scores.get(name)
        if value is None:
            raise TrainingError(
                "Cannot rank the finalists by RMSE_oof: fewer than 2 common "
                "rows with finite OOF predictions across the pool."
            )
        values[name] = value

    return min(names, key=lambda name: values[name])


def _fallback_sort_key(
    name: str,
    audits: Mapping[str, SanityCheckResult],
    candidate_models: Mapping[str, FinalistCandidate],
    rmse_scores: Mapping[str, float | None],
) -> tuple[bool, int, tuple[int, ...], bool, float]:
    """Fallback ranking key (see ``_select_active_winner``).

    A candidate without any valid OOF repeat sorts after every candidate that
    has a valid OOF estimate; among the auditable candidates the order is
    minimum number of violated circuits → minimum severity (D > A > B > C) →
    best common-row ``RMSE_oof``. Hoisted to module level so the select step
    ranking (``output: top_k``/``pool``) matches the winner selection."""
    candidate = candidate_models[name]
    audit = audits[name]
    rmse = rmse_scores.get(name)
    return (
        not candidate.has_valid_oof,
        len(audit.reasons),
        _severity_signature(audit),
        rmse is None,
        rmse if rmse is not None else float("inf"),
    )


def _select_active_winner(
    pool_order: list[str],
    audits: Mapping[str, SanityCheckResult],
    candidate_models: Mapping[str, FinalistCandidate],
    y: object,
) -> str:
    """Select the winner in ``active`` mode.

    First — the best ``RMSE_oof`` over the COMMON row set of the candidates
    that passed the audit (``common_row_rmse``; CV and ``RMSE_full`` do not
    participate in the ranking). If there are no valid candidates (total pool
    failure) — the formal fallback criterion of the "least problematic"
    model: a candidate without any valid OOF repeat sorts after every
    candidate that has one, then minimum number of violated circuits →
    minimum severity (circuit significance is fixed in code: D > A > B > C,
    see ``_circuit_rank``) → best common-row ``RMSE_oof``.

    Raises:
        TrainingError: If the audited-valid candidates share fewer than two
            finite OOF rows (the comparison is impossible — see
            ``_best_by_rmse_oof``). The fallback criterion is used only when
            there are no valid candidates at all."""
    valid = [n for n in pool_order if audits[n].is_valid]
    if valid:
        rmse_scores, _n_common = common_row_rmse(valid, candidate_models, y)
        return _best_by_rmse_oof(valid, rmse_scores)
    rmse_scores, _n_common = common_row_rmse(pool_order, candidate_models, y)
    return min(
        pool_order,
        key=lambda n: _fallback_sort_key(n, audits, candidate_models, rmse_scores),
    )


def _fmt_audit_value(value: float) -> str:
    """Format a numeric audit metric for logs.

    NaN/±inf (circuit disabled or not computable) are rendered as ``"n/a"`` so
    that the winner's audit summary log stays compact and readable.

    Note: the formatter is used in the INFO log of the audit summary of the
    ``sanity_gate`` select step; it is also used by the report mechanisms (see
    also ``select_finalists`` / ``_train_finalists`` / ``select_robust_winner``)."""
    return f"{value:.4f}" if np.isfinite(value) else "n/a"


class _AuditSkipReason(str, Enum):
    """Reasons for skipping the Sanity Gate audit.

    An audit skip differs from a failure: the check did not run because of a
    resource limit of the phase (``audit_time_budget_seconds``), not because
    of the model quality. A candidate with such a reason cannot win the
    current select step (there is no audit), but must NOT be disqualified
    forever: the limit of one phase does not throw the algorithm out of all
    subsequent ones.
    """

    BUDGET_EXCEEDED = "Sanity audit skipped: audit time budget"


def _audit_budget_skip_reason(budget_seconds: float) -> str:
    """Build the reason text for a time-budget audit skip.

    The single source of the format: used by ``select_robust_winner`` when
    building the ``SanityCheckResult`` and by tests — the string is not
    duplicated anywhere.

    Args:
        budget_seconds: The phase's ``audit_time_budget_seconds`` value.
    """
    return f"{_AuditSkipReason.BUDGET_EXCEEDED.value} ({budget_seconds:g}s) exceeded"


# Full match of the audit-skip reason to the "{prefix} (Ns) exceeded" format,
# where N is a number in the %g format (integer/decimal/exponent). The
# fullmatch check rules out false positives on reasons that only start with
# the prefix.
_AUDIT_BUDGET_SKIP_RE = re.compile(
    rf"{re.escape(_AuditSkipReason.BUDGET_EXCEEDED.value)} "
    r"\([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?s\) exceeded"
)


def _is_audit_budget_skip(reasons: list[str]) -> bool:
    """True if ALL candidate reasons are a time-budget audit skip.

    Used in ``select_steps._gate_disqualifications`` so that such candidates do not
    enter the circuit breaker (``disqualified_algorithms``) — the phase
    budget must not throw the algorithm out of all subsequent phases.

    Returns:
        bool: True if the reasons reduce to a skip caused by an exhausted
            ``audit_time_budget_seconds`` (at least one reason exists).
    """
    return bool(reasons) and all(
        _AUDIT_BUDGET_SKIP_RE.fullmatch(reason) is not None for reason in reasons
    )


def select_robust_winner(
    candidate_models: Mapping[str, FinalistCandidate],
    X: pd.DataFrame,
    y: Series,
    sanity_gate: ModelSanityGate,
    *,
    mode: SanityGateMode = "off",
    audit_time_budget_seconds: float = 0,
) -> RobustWinnerResult:
    """Two-stage winner selection with a Sanity Gate audit.

    Iterates over the candidate pool (already trained on 100% of the data),
    runs each candidate through ``ModelSanityGate.check`` (diversity/unique and
    the generalization gap are computed per repeat and aggregated by the
    median when repeat vectors are available; circuit D uses full-fit
    predictions) and ranks the candidates that passed the audit by
    ``RMSE_oof`` over the COMMON row set of the compared candidates
    (``common_row_rmse``: the rows every candidate predicted; CV and
    ``RMSE_full`` do NOT participate in the ranking).

    Modes (``mode``):
    - ``off``: plain ranking — winner = best ``cv_score`` (no audit;
      ``audit`` stays empty);
    - ``active``: disqualifications are applied; winner = best common-row
      ``RMSE_oof`` among those that passed all checks. Pipeline select steps
      with ``strategy: sanity_gate`` run exactly this mode.

    Audit time budget (``audit_time_budget_seconds``): the total time of the
    audit phase is limited; when the budget is exhausted the remaining
    candidates are not audited and receive the explicit reason "audit skipped:
    budget exceeded" (in ``active`` mode they cannot win). ``0`` — no limit.

    Fallback (formalized): if all candidates are rejected, the "least
    problematic" model is chosen — a candidate without any valid OOF repeat
    sorts after every candidate that has one; then minimum number of violated
    circuits, on ties — minimum violation severity (circuit significance is
    fixed in code: D > A > B > C, see ``_circuit_rank``), on further ties —
    best common-row ``RMSE_oof``; a WARNING with the reasons is logged. The
    fallback is used only when NO candidate passed the audit; a pool whose
    audited-valid candidates share fewer than two finite OOF rows fails with
    an explicit ``TrainingError`` (the comparison is impossible) rather than
    silently ranking on an incomparable estimate.

    Args:
        candidate_models: The candidate pool
            (trained on 100% of the data, OOF vectors available). Insertion
            order is the deterministic pool order.
        X: The full feature matrix.
        y: The full target vector.
        sanity_gate: The configured gate instance.
        mode: The operation mode ('off'/'active').
        audit_time_budget_seconds: The total audit phase time budget in
            seconds; 0 — no limit.

    Returns:
        RobustWinnerResult: The winner, the audit of each candidate, the
            applied disqualifications, and the fallback flag.

    Raises:
        RuntimeError: If the candidate pool is empty — no winner exists.
        ValueError: If ``mode`` is unknown.
        TrainingError: If the audited-valid candidates share fewer than two
            finite OOF rows (the common-row comparison is impossible). It is
            a ``RuntimeError``, so ``run()`` catches it and records a failed
            ``ExperimentResult``.
    """
    if not candidate_models:
        raise RuntimeError("Cannot select a robust winner from an empty candidate pool")

    pool_order = list(candidate_models)

    if mode == "off":
        winner = _cv_winner(pool_order, candidate_models)
        return RobustWinnerResult(
            winner_algo=winner,
            mode=mode,
            pool=pool_order,
            winner_rmse_oof=candidate_models[winner].rmse_oof,
        )

    if mode not in ("off", "active"):
        raise ValueError(f"mode must be 'off' or 'active'; got {mode!r}")

    audits = _audit_pool(
        pool_order,
        candidate_models,
        X,
        y,
        sanity_gate,
        audit_time_budget_seconds,
    )

    disqualified = {
        name: list(audits[name].reasons) for name in pool_order if audits[name].reasons
    }

    # For each rejected candidate — a WARNING listing the disqualification
    # reasons (active mode applies to winner selection).
    for name, reasons in disqualified.items():
        _LOG.warning(
            "[sanity_gate active] Candidate %s disqualified by the sanity gate: %s",
            name,
            reasons,
        )

    # mode == "active": apply disqualifications, rank by RMSE_oof.
    winner = _select_active_winner(pool_order, audits, candidate_models, y)
    all_failed = not any(audits[n].is_valid for n in pool_order)
    if all_failed:
        # Fallback: all candidates were rejected — pick the "least
        # problematic" model. The formal criterion is stated explicitly in the
        # log.
        _LOG.warning(
            "[sanity_gate active] All %d candidate(s) failed the sanity audit; "
            "falling back to the least problematic model %s. Formal criterion: "
            "valid OOF (candidates without it last) -> min violated circuits "
            "-> min severity (D > A > B > C) -> best RMSE_oof. Reasons: %s",
            len(pool_order),
            winner,
            {n: audits[n].reasons for n in pool_order},
        )
    return RobustWinnerResult(
        winner_algo=winner,
        mode=mode,
        pool=pool_order,
        audit=audits,
        disqualified=disqualified,
        fallback_used=all_failed,
        winner_rmse_oof=candidate_models[winner].rmse_oof,
    )


def _cv_winner(
    pool_order: list[str], candidate_models: Mapping[str, FinalistCandidate]
) -> str:
    """Plain ranking: best raw CV score, ties — pool order."""
    return max(pool_order, key=lambda n: candidate_models[n].cv_score)


def _audit_pool(
    pool_order: list[str],
    candidate_models: Mapping[str, FinalistCandidate],
    X: pd.DataFrame,
    y: Series,
    sanity_gate: ModelSanityGate,
    audit_time_budget_seconds: float,
) -> dict[str, SanityCheckResult]:
    """Audit every finalist, honouring the total audit time budget."""
    audits: dict[str, SanityCheckResult] = {}
    audit_started = time.monotonic()

    def _audit_budget_exhausted() -> bool:
        return (
            audit_time_budget_seconds > 0
            and time.monotonic() - audit_started >= audit_time_budget_seconds
        )

    for name in pool_order:
        cand = candidate_models[name]
        repeats = max(cand.n_repeats, len(cand.y_pred_oof_by_repeat or []))
        if not cand.has_valid_oof:
            _LOG.warning(
                "[sanity_gate] candidate %s has no valid OOF repeats; "
                "rejecting without auditing",
                name,
            )
            audits[name] = SanityCheckResult(
                is_valid=False,
                reasons=[
                    (
                        "Sanity Gate: no valid OOF repeats "
                        "(every per-repeat RMSE_oof is non-finite)"
                    )
                ],
                reason_circuits=(None,),
                severity=2,
                n_repeats=repeats,
                n_valid_repeats=0,
            )
            continue
        if _audit_budget_exhausted():
            _LOG.warning(
                "[sanity_gate] audit time budget (%.3fs) exceeded; "
                "skipping audit of candidate %s",
                audit_time_budget_seconds,
                name,
            )
            audits[name] = SanityCheckResult(
                is_valid=False,
                reasons=[_audit_budget_skip_reason(audit_time_budget_seconds)],
                reason_circuits=(None,),
                severity=0,
                n_repeats=repeats,
                n_valid_repeats=0,
            )
            continue
        try:
            audit = sanity_gate.check(
                y=y,
                y_pred_oof=cand.y_pred_oof,
                y_pred_full=cand.y_pred_full,
                X=X,
                model=cand.model,
                candidate_name=name,
                y_pred_oof_by_repeat=cand.y_pred_oof_by_repeat,
            )
            audits[name] = replace(audit, n_repeats=cand.n_repeats)
        except Exception as err:  # noqa: BLE001 — audit failure = disqualification
            _LOG.warning("Sanity audit failed for candidate %s: %s", name, err)
            audits[name] = SanityCheckResult(
                is_valid=False,
                reasons=[f"Sanity audit failed: {err}"],
                reason_circuits=(None,),
                severity=4,
                n_repeats=repeats,
                n_valid_repeats=0,
            )
    return audits
