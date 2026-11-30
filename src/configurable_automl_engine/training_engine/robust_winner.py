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
from collections.abc import Mapping
from dataclasses import replace
from enum import Enum

import numpy as np
import pandas as pd

from configurable_automl_engine.common.types import Series
from configurable_automl_engine.training_engine.config_parser import (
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


def _best_by_rmse_oof(
    names: list[str], candidates: Mapping[str, FinalistCandidate]
) -> str:
    """Select the candidate with the best (minimal) aggregated ``RMSE_oof``.

    The compared value is the finalist's multi-split aggregate (median or
    mean per ``split_aggregation``) from ``trainer.oof_score_``; the ranking
    label remains "ranking by RMSE_oof", its scalar comes from the aggregated
    estimate.

    Tie-break: on equal ``RMSE_oof`` the first in list order wins (the pool
    order is deterministic). A candidate with unavailable ``RMSE_oof`` (None)
    is ranked last.

    Args:
        names: Candidates in deterministic order.
        candidates: Candidates.
    """

    def _key(name: str) -> tuple[int, float]:
        rmse = candidates[name].rmse_oof
        return (rmse is None, rmse if rmse is not None else float("inf"))

    return min(names, key=_key)


def _fallback_sort_key(
    name: str,
    audits: Mapping[str, SanityCheckResult],
    candidate_models: Mapping[str, FinalistCandidate],
) -> tuple[bool, int, tuple[int, ...], bool, float]:
    """Fallback ranking key (see ``_select_active_winner``).

    A candidate without any valid OOF repeat sorts after every candidate that
    has a valid OOF estimate; among the auditable candidates the order is
    minimum number of violated circuits → minimum severity (D > A > B > C) →
    best aggregated ``RMSE_oof``. Hoisted to module level so the select step
    ranking (``output: top_k``/``pool``) matches the winner selection."""
    candidate = candidate_models[name]
    audit = audits[name]
    rmse = candidate.rmse_oof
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
) -> str:
    """Select the winner in ``active`` mode.

    First — the best aggregated ``RMSE_oof`` among the candidates that passed
    the audit (CV and ``RMSE_full`` do not participate in the ranking). If
    there are no valid candidates (total pool failure) — the formal fallback
    criterion of the "least problematic" model: a candidate without any valid
    OOF repeat sorts after every candidate that has one, then minimum number
    of violated circuits → minimum severity (circuit significance is fixed in
    code: D > A > B > C, see ``_circuit_rank``) → best aggregated
    ``RMSE_oof``. The run never fails."""
    valid = [n for n in pool_order if audits[n].is_valid]
    if valid:
        return _best_by_rmse_oof(valid, candidate_models)
    return min(
        pool_order,
        key=lambda n: _fallback_sort_key(n, audits, candidate_models),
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
    predictions) and ranks the candidates that passed the audit by the
    aggregated ``RMSE_oof``
    (CV and ``RMSE_full`` do NOT participate in the ranking).

    Modes (``mode``):
    - ``off``: plain ranking — winner = best ``cv_score`` (no audit;
      ``audit`` stays empty);
    - ``active``: disqualifications are applied; winner = best ``RMSE_oof``
      among those that passed all checks. Pipeline select steps with
      ``strategy: sanity_gate`` run exactly this mode.

    Audit time budget (``audit_time_budget_seconds``): the total time of the
    audit phase is limited; when the budget is exhausted the remaining
    candidates are not audited and receive the explicit reason "audit skipped:
    budget exceeded" (in ``active`` mode they cannot win). ``0`` — no limit.

    Fallback (formalized): if all candidates are rejected, the "least
    problematic" model is chosen — a candidate without any valid OOF repeat
    sorts after every candidate that has one; then minimum number of violated
    circuits, on ties — minimum violation severity (circuit significance is
    fixed in code: D > A > B > C, see ``_circuit_rank``), on further ties —
    best ``RMSE_oof``. The run never fails; a WARNING with the reasons is
    logged.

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
    winner = _select_active_winner(pool_order, audits, candidate_models)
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
