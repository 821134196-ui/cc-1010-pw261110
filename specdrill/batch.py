"""Batch runner: heterogeneous session lengths and cancellation of running branches.

Semantics exercised here (and tested in ``tests/``):

* A batch may mix sessions of different lengths.  Each session has its
  own watermark, so a short session finishing does not move a long one's
  frontier, and a phase may complete some sessions while others continue.
* Sessions advance round-robin, one *step* at a time.  This keeps the
  interleaving deterministic while still letting a cancellation arrive
  after some branches have proposed tokens but before they were charged a
  main call.
* ``cancel_on_session`` cancels the run as soon as that session
  completes; branches that are still ``running`` are terminated at their
  own watermarks and marked ``cancelled`` in the report.
* ``fail_session`` + ``fail_at_round`` injects a main-executor error.
  With ``halt_on_error=False`` the rest of the batch continues, and the
  failed session's :class:`Usage` keeps everything spent before the
  failure so the cost of one bad batch is measurable.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from .errors import SpecDrillError
from .executors import CancellationToken, FakeDraftExecutor, FakeMainExecutor
from .metrics import BatchReport, CostModel, SessionResult, Usage
from .session import MainOnlyDriver, SessionConfig, SpeculativeDriver
from .sink import VerifiedSink


@dataclass
class BatchConfig:
    sessions: tuple[SessionConfig, ...]
    k: int = 4
    plans: dict[str, dict[int, int]] = field(default_factory=dict)
    fail_session: str | None = None
    fail_at_round: int | None = None
    cancel_on_session: str | None = None
    halt_on_error: bool = False

    def __post_init__(self) -> None:
        ids = [session.session_id for session in self.sessions]
        if len(ids) != len(set(ids)):
            raise ValueError("session ids must be unique within a batch")
        if self.fail_session is not None and self.fail_session not in ids:
            raise ValueError(f"fail_session {self.fail_session!r} not in batch")
        if self.cancel_on_session is not None and self.cancel_on_session not in ids:
            raise ValueError(
                f"cancel_on_session {self.cancel_on_session!r} not in batch"
            )


def _make_driver(
    config: SessionConfig,
    *,
    strategy: str,
    sink: VerifiedSink,
    batch: BatchConfig,
    cancellation: CancellationToken,
    usage: Usage,
):
    main = FakeMainExecutor(
        fail_at_round=(
            batch.fail_at_round if config.session_id == batch.fail_session else None
        )
    )
    if strategy == "main":
        return MainOnlyDriver(
            config, sink, cancellation=cancellation, main=main, usage=usage
        )
    draft = FakeDraftExecutor(
        plan=batch.plans.get(config.session_id), cancellation=cancellation
    )
    return SpeculativeDriver(
        config,
        sink,
        k=batch.k,
        cancellation=cancellation,
        main=main,
        draft=draft,
        usage=usage,
    )


def run_batch(
    batch: BatchConfig,
    *,
    strategy: str = "speculative",
    cost_model: CostModel | None = None,
    sink: VerifiedSink | None = None,
    cancellation: CancellationToken | None = None,
    pace_seconds: float = 0.0,
) -> BatchReport:
    """Run all sessions with round-robin stepping and one cancellation token.

    ``cancellation`` may be supplied from another thread; every step
    checks it, so a batch can be cancelled mid-flight.  Publication
    happens on the sink as soon as tokens are verified, so a transport
    that subclasses :class:`VerifiedSink` sees each token immediately.
    ``pace_seconds`` slows the loop for demos only; it never changes the
    trace.
    """
    if strategy not in {"main", "speculative"}:
        raise ValueError("strategy must be 'main' or 'speculative'")
    cost_model = cost_model or CostModel()
    sink = sink or VerifiedSink()
    cancellation = cancellation or CancellationToken()
    sleep = time.sleep if pace_seconds > 0 else None

    drivers = {}
    order: list[str] = []
    results: dict[str, SessionResult] = {}
    usages: dict[str, Usage] = {}

    for config in batch.sessions:
        cancellation.register(config.session_id)
        order.append(config.session_id)
        usages[config.session_id] = Usage()

    def finish_branch(session_id: str) -> None:
        if session_id in results:
            return
        driver = drivers[session_id]
        results[session_id] = driver.build_result()
        cancellation.mark(session_id, driver.status)

    def terminate_running() -> None:
        """Mark every not-yet-finished branch as cancelled at its watermark."""
        for config in batch.sessions:
            session_id = config.session_id
            if session_id in results:
                continue
            driver = drivers[session_id]
            if not driver.finished:
                # Every driver exists before the loop starts, so a branch
                # is cancelled either after some steps (it has an
                # in-flight round to terminate) or before its first step.
                if strategy == "speculative" and driver.steps_taken > 0:
                    driver.usage.draft_branches_cancelled += 1
                driver.cancelled_at = driver.watermark
                driver.status = "cancelled"
                driver.stop_reason = "cancelled"
                driver.finished = True
            results[session_id] = driver.build_result()
            cancellation.mark(session_id, driver.status)

    # Create drivers up front so every branch exists before any step.
    for config in batch.sessions:
        drivers[config.session_id] = _make_driver(
            config,
            strategy=strategy,
            sink=sink,
            batch=batch,
            cancellation=cancellation,
            usage=usages[config.session_id],
        )

    halted = False
    while len(results) < len(order):
        progressed = False
        for session_id in order:
            if session_id in results:
                continue
            if halted:
                terminate_running()
                break
            driver = drivers[session_id]
            try:
                driver.step()
            except SpecDrillError as exc:  # defensive: drivers should not leak
                driver.error = str(exc)
                driver.status = "error"
                driver.stop_reason = "batch_error"
                driver.finished = True
            progressed = True
            if sleep is not None:
                sleep(pace_seconds)
            if driver.finished:
                finish_branch(session_id)
                if (
                    driver.status == "completed"
                    and batch.cancel_on_session == session_id
                ):
                    cancellation.cancel()
                    terminate_running()
                    break
                if driver.status == "error" and batch.halt_on_error:
                    halted = True
                    cancellation.cancel()
                    terminate_running()
                    break
        if not progressed and len(results) < len(order):
            # Nothing could advance: terminate whatever is left.
            terminate_running()

    ordered_results = tuple(results[session_id] for session_id in order)
    total = Usage()
    for result in ordered_results:
        total = total.merged(result.usage)

    return BatchReport(
        sessions=ordered_results,
        usage=total,
        cost=total.cost(cost_model),
        cost_model=cost_model,
    )
