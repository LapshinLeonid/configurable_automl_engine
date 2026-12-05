"""Parallel execution of tasks in threads or in processes.

``run_parallel`` (public) and ``run_parallel_outcomes`` (internal, used by
the orchestrator) are thin wrappers over small parts:

    - ``parallel_transport``: ``PayloadTransport`` sends heavy
      ``pandas.DataFrame`` arguments through shared memory, the disk cache
      (``DiskPersistenceManager``) or pickle, and frees what it created.
    - ``parallel_deadlines``: the pure deadline policy (task timeout from the
      real start, queue budget, ``POLL_INTERVAL`` cap).
    - ``parallel_supervisor``: ``ProcessPoolSupervisor`` owns the process
      pool, restarts it on a hard timeout and on a crashed worker.
    - ``parallel_executor``: the adapter over ``ProcessPoolExecutor``.
    - ``parallel_outcome``: ``TaskOutcome``, the result of one task.

Usage example:
    results = run_parallel(
        ParallelTask(my_heavy_function, args_seq=[(df1,), (df2,)]),
        mode="processes",
        shared_args_indices=[0]
    )
"""

from __future__ import annotations

import logging
import multiprocessing
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass
from functools import partial
from multiprocessing.context import BaseContext
from typing import Generic, ParamSpec, Protocol, cast

from .parallel_deadlines import POLL_INTERVAL
from .parallel_executor import (
    _Initializer as _ExecutorInitializer,
    create_process_pool,
    resolve_context,
)
from .parallel_logging import WorkerLogForwarding
from .parallel_outcome import TaskError, TaskOutcome
from .parallel_supervisor import (
    MAX_CRASH_ATTEMPTS,
    ProcessPoolSupervisor,
    is_infrastructure_error,
)
from .parallel_transport import DiskPersistenceManager, PayloadTransport
from .parallel_worker import _TaskFunc

_P = ParamSpec("_P")


@dataclass(frozen=True, slots=True)
class ParallelTask(Generic[_P]):
    """The callable and its argument sequences to run in parallel.

    Groups the task definition (``func`` plus the per-task argument
    sequences) so that ``run_parallel``/``run_parallel_outcomes`` keep only
    the scheduling and transport options as separate arguments.

    Attributes:
        func: The function to run (picklable in processes mode).
        args_seq: Sequence of argument tuples; ``None`` — one call without
            arguments, an explicitly empty sequence — no calls.
        kwargs_seq: Sequence of keyword-argument dicts, aligned with
            ``args_seq``; ``None`` — empty keyword arguments for every call.
    """

    func: Callable[_P, object]
    args_seq: Iterable[Sequence[object]] | None = None
    kwargs_seq: Iterable[Mapping[str, object]] | None = None


class _DynamicCallable(Protocol):
    """A callable invoked with a runtime-built argument list."""

    def __call__(self, *args: object, **kwargs: object) -> object:
        """Forward the given positional and keyword arguments."""
        ...  # pragma: no cover - protocol definition


__all__ = [
    "DEFAULT_START_METHOD",
    "MAX_CRASH_ATTEMPTS",
    "POLL_INTERVAL",
    "DiskPersistenceManager",
    "ParallelTask",
    "TaskOutcome",
    "run_parallel",
    "run_parallel_outcomes",
]

logger = logging.getLogger(__name__)

_MODES = ("threads", "processes")

#: The start method of the worker processes when ``mp_context`` is None:
#: ``forkserver`` where the platform has it, ``spawn`` otherwise — the same on
#: every supported Python version. ``fork`` copies a multi-threaded parent
#: (pandas/BLAS threads, the executor's own threads) and can deadlock the
#: child; Python 3.12+ warns about it and 3.14 made ``forkserver`` the POSIX
#: default, so pinning it keeps 3.11–3.14 consistent.
DEFAULT_START_METHOD = (
    "forkserver" if "forkserver" in multiprocessing.get_all_start_methods() else "spawn"
)


def _importable_module(func: Callable[_P, object]) -> list[str]:
    """The module of ``func`` if a worker can import it by name."""
    module = getattr(func, "__module__", None)
    return [module] if module and module != "__main__" else []


def _normalize_tasks(
    args_seq: Iterable[Sequence[object]] | None,
    kwargs_seq: Iterable[Mapping[str, object]] | None,
) -> tuple[list[Sequence[object]], list[Mapping[str, object]]]:
    """Materialize the task arguments.

    ``args_seq=None`` means one call without arguments; an explicitly empty
    ``args_seq`` means zero tasks."""
    args_list: list[Sequence[object]] = [()] if args_seq is None else list(args_seq)
    kwargs_list: list[Mapping[str, object]] = (
        [{} for _ in args_list] if kwargs_seq is None else list(kwargs_seq)
    )
    if len(args_list) != len(kwargs_list):
        raise ValueError("args_seq and kwargs_seq must be of equal length")
    return args_list, kwargs_list


def _warn_threads_timeouts(timeout: float | None, task_timeout: float | None) -> None:
    # Config validation forbids timeouts in the threads mode, but it does not
    # protect direct run_parallel calls — they are ignored with a warning
    # rather than silently.
    if timeout is not None or task_timeout is not None:
        logger.warning(
            "Timeouts are ignored in threads mode: an "
            "already-running Python function cannot be interrupted, so "
            "a soft timeout does not save time and only discards the "
            "ready results of completed algorithms. "
            f"timeout={timeout!r}, task_timeout={task_timeout!r} are being "
            "ignored. Remove the timeouts or switch mode to 'processes' "
            "(where timeouts are hard and enforced)."
        )


def _run_threads(
    func: Callable[_P, object],
    args_list: Sequence[Sequence[object]],
    kwargs_list: Sequence[Mapping[str, object]],
    max_workers: int | None,
) -> list[TaskOutcome]:
    """Run the tasks in a thread pool, without timeouts."""
    started: list[float | None] = [None] * len(args_list)
    dynamic = cast(_DynamicCallable, func)

    def call(idx: int) -> object:
        started[idx] = time.time()
        return dynamic(*args_list[idx], **kwargs_list[idx])

    outcomes: list[TaskOutcome] = []
    with ThreadPoolExecutor(max_workers) as pool:
        futures = [pool.submit(call, i) for i in range(len(args_list))]
        try:
            for _ in as_completed(futures):
                pass  # collect in the input order below
        except KeyboardInterrupt:
            logger.error("Interrupted by user")
            for fut in futures:
                fut.cancel()
            raise
        for idx, fut in enumerate(futures):
            t0 = started[idx]
            duration = time.time() - t0 if t0 is not None else None
            outcomes.append(_thread_outcome(idx, fut, duration))
    return outcomes


def _thread_outcome(
    idx: int, fut: Future[object], duration: float | None
) -> TaskOutcome:
    exc = fut.exception()
    if exc is None:
        return TaskOutcome("ok", fut.result(), duration=duration)
    if isinstance(exc, KeyboardInterrupt):
        logger.error("Interrupted by user")
        raise exc
    logger.error(f"Task {idx} failed: {exc}")
    return TaskOutcome("failed", None, TaskError.from_exception(exc), duration=duration)


def _fallback_to_threads(
    what: str,
    exc: BaseException,
    func: Callable[_P, object],
    args_list: Sequence[Sequence[object]],
    kwargs_list: Sequence[Mapping[str, object]],
    max_workers: int | None,
) -> list[TaskOutcome]:
    logger.warning(
        "%s failed before any task was submitted (%s); falling back to threads. "
        "The timeouts are dropped: a task running in a thread cannot be "
        "interrupted.",
        what,
        exc,
    )
    return _run_threads(func, args_list, kwargs_list, max_workers)


def _run_processes(
    func: Callable[_P, object],
    args_list: Sequence[Sequence[object]],
    kwargs_list: Sequence[Mapping[str, object]],
    *,
    max_workers: int | None,
    mp_context: BaseContext | None,
    timeout: float | None,
    task_timeout: float | None,
    shared_args_indices: list[int] | None,
    disk_args_indices: list[int] | None,
    shutdown_grace_period: float,
) -> list[TaskOutcome]:
    """Run the tasks in a supervised process pool.

    Threads are used instead only when nothing has run yet: the payload
    transport cannot be set up, or the process pool cannot be created.
    """
    ctx = mp_context or multiprocessing.get_context()
    with (
        PayloadTransport(shared_args_indices, disk_args_indices) as transport,
        ExitStack() as stack,
    ):
        try:
            payloads = transport.prepare(args_list, kwargs_list)
            # The workers' log records reach the parent's handlers (with
            # forkserver/spawn the workers do not inherit them).
            forwarding = stack.enter_context(
                WorkerLogForwarding(ctx, _importable_module(func))
            )
            supervisor = ProcessPoolSupervisor(
                cast(_TaskFunc, func),
                payloads,
                max_workers=max_workers,
                mp_context=ctx,
                task_timeout=task_timeout,
                timeout=timeout,
                shutdown_grace_period=shutdown_grace_period,
                pool_factory=partial(
                    create_process_pool,
                    initializer=cast(_ExecutorInitializer, forwarding.initializer),
                    initargs=forwarding.initargs,
                ),
            )
            supervisor.start()
        except Exception as e:
            if not is_infrastructure_error(e):
                raise
            transport.close()
            return _fallback_to_threads(
                "Setting up the process pool",
                e,
                func,
                args_list,
                kwargs_list,
                max_workers,
            )
        return supervisor.run()


def run_parallel_outcomes(
    task: ParallelTask[_P],
    *,
    max_workers: int | None = None,
    mode: str = "threads",
    timeout: float | None = None,
    shared_args_indices: list[int] | None = None,
    disk_args_indices: list[int] | None = None,
    shutdown_grace_period: float = 5.0,
    task_timeout: float | None = None,
    mp_context: str | BaseContext | None = None,
) -> list[TaskOutcome]:
    """Run ``task.func`` over the tasks and return one ``TaskOutcome`` per task.

    The internal entry point behind :func:`run_parallel` (same scheduling
    options); the orchestrator uses it to report why a task has no value.

    Args:
        task: The callable and its argument sequences to run (see
            :class:`ParallelTask`).

    Returns:
        list[TaskOutcome]: The outcomes in the input order.

    Raises:
        ValueError: If ``mode`` is unknown, or ``args_seq`` and
            ``kwargs_seq`` differ in length.
        KeyboardInterrupt: Re-raised after the workers and the shared
            resources are cleaned up.
    """
    func = task.func
    args_seq = task.args_seq
    kwargs_seq = task.kwargs_seq
    if mode not in _MODES:
        raise ValueError(f"mode must be 'threads' or 'processes', got {mode!r}")
    args_list, kwargs_list = _normalize_tasks(args_seq, kwargs_seq)
    if not args_list:
        return []
    if mode == "threads":
        _warn_threads_timeouts(timeout, task_timeout)
        return _run_threads(func, args_list, kwargs_list, max_workers)
    return _run_processes(
        func,
        args_list,
        kwargs_list,
        max_workers=max_workers,
        mp_context=resolve_context(
            DEFAULT_START_METHOD if mp_context is None else mp_context,
            preload=_importable_module(func),
        ),
        timeout=timeout,
        task_timeout=task_timeout,
        shared_args_indices=shared_args_indices,
        disk_args_indices=disk_args_indices,
        shutdown_grace_period=shutdown_grace_period,
    )


def run_parallel(
    task: ParallelTask[_P],
    *,
    max_workers: int | None = None,
    mode: str = "threads",
    timeout: float | None = None,
    shared_args_indices: list[int] | None = None,
    disk_args_indices: list[int] | None = None,
    shutdown_grace_period: float = 5.0,
    task_timeout: float | None = None,  # per-task timeout
    mp_context: str | BaseContext | None = None,
) -> list[object]:
    """Run a function in parallel with memory and lifecycle management.

    Semantics:

    1. Tasks: ``args_seq=None`` runs ``func`` once without arguments; an
       empty ``args_seq`` runs nothing and returns ``[]``.
    2. Data transport (processes mode): DataFrame arguments go through
       shared memory or the disk cache instead of pickle, and every
       segment / temp file is freed on every exit path.
    3. Timeouts (processes mode, hard): ``task_timeout`` counts from the
       real start of a task in the worker; a task that never starts is
       bounded by ``submit + task_timeout + queue_budget`` with
       ``queue_budget = ceil(n_tasks / max_workers) * task_timeout``. A
       timed-out task's worker is terminated and the pool is restarted
       for the remaining tasks (a healthy task in flight at that moment
       is resubmitted from scratch). ``timeout`` bounds the whole batch.
       While tasks have not started, the wait is capped at
       ``POLL_INTERVAL``. In threads mode the timeouts are ignored with a
       warning: a running Python function cannot be interrupted.
    4. Crash recovery (processes mode): when a worker process dies
       (``os._exit``, a signal, the OOM killer), only its task is lost:
       the pool is restarted and the unfinished tasks are resubmitted. A
       task that crashes its worker ``MAX_CRASH_ATTEMPTS`` times is given
       up on, so the run always terminates.
    5. Fallback to threads: only when nothing has run yet — the process
       pool cannot be created, or the payload transport cannot be set
       up (a WARNING says the timeouts are dropped). An infrastructure
       failure after tasks were submitted fails the unfinished tasks and
       keeps the finished results; nothing is rerun.

    Args:
        task: The callable and its argument sequences to run (see
            :class:`ParallelTask`).
        max_workers: Maximum number of workers.
        mode: Parallelism mode ("threads" or "processes").
        timeout: Global time limit in seconds for the whole
            batch (processes mode only). None — no limit.
        shared_args_indices: DataFrame indices for Shared Memory.
            Data in shared memory is passed positionally and the index is
            NOT transferred: the worker always receives the frame with a
            RangeIndex(0, n) — worker code must not align X and y by index.
            An int64/uint64 column mixed with a float column is promoted to
            float64 for the worker (lossless up to 2**53 in absolute value).
        disk_args_indices: DataFrame indices for the disk cache.
        shutdown_grace_period: Seconds a terminated worker gets
            between SIGTERM and SIGKILL.
        task_timeout: Per-task timeout in seconds, from the
            real start in the worker (processes mode only).
        mp_context: The start method of the
            worker processes (``"forkserver"``, ``"spawn"``, ``"fork"``) or a
            multiprocessing context; ``None`` — ``DEFAULT_START_METHOD``
            (``forkserver`` where available, else ``spawn``).

    Returns:
        list[object]: The results in the input order. A task that failed, timed
            out, crashed its worker or was cancelled gives ``None``
            (``run_parallel_outcomes`` tells which).

    Raises:
        ValueError: If ``mode`` is unknown, or ``args_seq`` and
            ``kwargs_seq`` differ in length.
        KeyboardInterrupt: Re-raised to the caller after cleanup.
    """
    outcomes = run_parallel_outcomes(
        task,
        max_workers=max_workers,
        mode=mode,
        timeout=timeout,
        shared_args_indices=shared_args_indices,
        disk_args_indices=disk_args_indices,
        shutdown_grace_period=shutdown_grace_period,
        task_timeout=task_timeout,
        mp_context=mp_context,
    )
    return [o.value if o.status == "ok" else None for o in outcomes]
