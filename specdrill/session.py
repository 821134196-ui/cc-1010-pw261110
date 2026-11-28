"""Session drivers as deterministic, steppable state machines.

A driver performs one *step* at a time so the batch runner can interleave
sessions without any wall-clock dependency:

* main-only step  = generate one token with the main executor;
* speculative step = one draft/verify round.

Both commit only main-executor-confirmed tokens to the verified prefix,
and publication is routed exclusively through :class:`VerifiedSink`.

Speculative-round protocol
--------------------------
1. The lightweight executor proposes up to ``k`` tokens starting at the
   verified watermark.
2. The main executor evaluates the draft in one call and returns the
   longest accepted *initial segment* plus one correction token.
3. Only those confirmed tokens are committed and published.
4. If anything was rejected, the next round restarts at the first
   rejected absolute position.
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import MainExecutorError, SessionCancelled
from .executors import (
    CancellationToken,
    FakeDraftExecutor,
    FakeMainExecutor,
    World,
)
from .metrics import RoundRecord, SessionResult, Usage
from .sink import VerifiedSink


@dataclass(frozen=True)
class SessionConfig:
    session_id: str
    prompt: tuple[str, ...]
    length: int


def _publish_current(
    sink: VerifiedSink,
    session_id: str,
    round_index: int,
    usage: Usage,
) -> None:
    """Publish every verified-but-unpublished token of a session."""
    published = len(sink.published(session_id))
    watermark = sink.watermark(session_id)
    for position in range(published, watermark):
        token = sink.verified_prefix(session_id)[position]
        sink.publish(session_id, token, round_index)
        usage.published_tokens += 1


class _Driver:
    """Common state shared by both drivers."""

    def __init__(
        self,
        config: SessionConfig,
        sink: VerifiedSink,
        usage: Usage | None,
    ) -> None:
        self.config = config
        self.sink = sink
        self.world = World(config.session_id, config.prompt, config.length)
        self.usage = usage if usage is not None else Usage()
        self.rounds: list[RoundRecord] = []
        self.finished = False
        self.steps_taken = 0
        self.status = "running"
        self.stop_reason: str | None = None
        self.cancelled_at: int | None = None
        self.error: str | None = None
        if not sink.has_session(config.session_id):
            sink.open_session(config.session_id)

    @property
    def watermark(self) -> int:
        return self.sink.watermark(self.config.session_id)

    def build_result(self) -> SessionResult:
        session_id = self.config.session_id
        return SessionResult(
            session_id=session_id,
            status=self.status,
            prompt=self.config.prompt,
            output=self.sink.published(session_id),
            rounds=tuple(self.rounds),
            usage=self.usage.copy(),
            published_events=tuple(
                event
                for event in self.sink.events()
                if event.session_id == session_id
            ),
            stop_reason=self.stop_reason,
            cancelled_at=self.cancelled_at,
            error=self.error,
        )

    def _finish(self, status: str, reason: str) -> None:
        self.status = status
        self.stop_reason = reason
        self.finished = True


class MainOnlyDriver(_Driver):
    """Baseline: one main-executor call per generated token, no drafts."""

    def __init__(
        self,
        config: SessionConfig,
        sink: VerifiedSink,
        *,
        cancellation: CancellationToken | None = None,
        main: FakeMainExecutor | None = None,
        usage: Usage | None = None,
    ) -> None:
        super().__init__(config, sink, usage)
        self.cancellation = cancellation
        self.main = main or FakeMainExecutor()
        if self.world.length == 0:
            self._finish("completed", "empty")

    def step(self) -> None:
        if self.finished:
            return
        self.steps_taken += 1
        position = self.watermark
        if position >= self.world.length:
            self._finish("completed", "length")
            return
        if self.cancellation is not None and self.cancellation.cancelled:
            self.cancelled_at = position
            self._finish("cancelled", "cancelled")
            return

        try:
            verification = self.main.verify(
                self.world,
                self.config.prompt,
                position,
                (),
                position,
                self.usage,
            )
        except MainExecutorError as exc:
            self.error = str(exc)
            self._finish("error", "main_error")
            return

        token = verification.target_token
        if token is None:
            self._finish("completed", "length")
            return

        self.sink.commit(self.config.session_id, (token,))
        _publish_current(self.sink, self.config.session_id, position, self.usage)
        self.rounds.append(
            RoundRecord(
                round_index=position,
                start_position=position,
                proposals=(),
                accepted=(token,),
                rejected=(),
                target_token=token,
                target_positions=verification.target_positions,
                restart_at=None,
                stop_reason=None,
            )
        )
        if self.watermark >= self.world.length:
            self._finish("completed", "length")


class SpeculativeDriver(_Driver):
    """One draft/verify round per step."""

    def __init__(
        self,
        config: SessionConfig,
        sink: VerifiedSink,
        *,
        k: int,
        plan: dict[int, int] | None = None,
        cancellation: CancellationToken | None = None,
        main: FakeMainExecutor | None = None,
        draft: FakeDraftExecutor | None = None,
        usage: Usage | None = None,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        super().__init__(config, sink, usage)
        self.k = k
        self.cancellation = cancellation
        self.main = main or FakeMainExecutor()
        self.draft = draft or FakeDraftExecutor(
            plan=plan, cancellation=cancellation
        )
        if self.world.length == 0:
            self._finish("completed", "empty")

    # -- cancellation helpers -------------------------------------------

    def _cancelled(self) -> bool:
        if self.finished:
            return True
        if self.cancellation is not None and self.cancellation.cancelled:
            self.usage.draft_branches_cancelled += 1
            self.cancelled_at = self.watermark
            self._finish("cancelled", "cancelled")
            return True
        return False

    def step(self) -> None:
        if self.finished:
            return
        self.steps_taken += 1
        start = self.watermark
        if start >= self.world.length:
            self._finish("completed", "length")
            return
        if self._cancelled():
            return

        round_index = len(self.rounds)
        self.usage.draft_branches_started += 1
        try:
            proposal = self.draft.propose(
                self.world, start, self.k, round_index, self.usage
            )
        except SessionCancelled:
            self.usage.draft_branches_cancelled += 1
            self.cancelled_at = start
            self._finish("cancelled", "cancelled")
            return
        self.usage.draft_branches_completed += 1

        if not proposal.tokens:
            self._finish("completed", "length")
            return

        # A branch may have been cancelled while it was proposing.
        if self._cancelled():
            return

        try:
            verification = self.main.verify(
                self.world,
                self.config.prompt,
                start,
                proposal.tokens,
                round_index,
                self.usage,
            )
        except SessionCancelled:
            self.usage.draft_branches_cancelled += 1
            self.cancelled_at = start
            self._finish("cancelled", "cancelled")
            return
        except MainExecutorError as exc:
            self.usage.draft_branches_failed += 1
            self.error = str(exc)
            self._finish("error", "main_error")
            return

        accepted = verification.accepted
        rejected = verification.rejected
        # The next round restarts after the correction token, which
        # replaces the first rejected draft token.
        restart_at = start + len(accepted) + 1 if rejected else None

        self.sink.commit(self.config.session_id, accepted)
        if verification.target_token is not None:
            self.sink.commit(self.config.session_id, (verification.target_token,))
        _publish_current(
            self.sink, self.config.session_id, round_index, self.usage
        )

        self.rounds.append(
            RoundRecord(
                round_index=round_index,
                start_position=start,
                proposals=proposal.tokens,
                accepted=accepted,
                rejected=rejected,
                target_token=verification.target_token,
                target_positions=verification.target_positions,
                restart_at=restart_at,
                stop_reason=None,
            )
        )

        if self.watermark >= self.world.length:
            self._finish("completed", "length")


# ---------------------------------------------------------------------------
# Convenience wrappers for single sessions
# ---------------------------------------------------------------------------


def run_main_only(
    config: SessionConfig,
    sink: VerifiedSink,
    *,
    cancellation: CancellationToken | None = None,
    main: FakeMainExecutor | None = None,
    usage: Usage | None = None,
) -> SessionResult:
    driver = MainOnlyDriver(
        config,
        sink,
        cancellation=cancellation,
        main=main,
        usage=usage,
    )
    while not driver.finished:
        driver.step()
    return driver.build_result()


def run_speculative(
    config: SessionConfig,
    sink: VerifiedSink,
    *,
    k: int,
    plan: dict[int, int] | None = None,
    cancellation: CancellationToken | None = None,
    main: FakeMainExecutor | None = None,
    draft: FakeDraftExecutor | None = None,
    usage: Usage | None = None,
) -> SessionResult:
    driver = SpeculativeDriver(
        config,
        sink,
        k=k,
        plan=plan,
        cancellation=cancellation,
        main=main,
        draft=draft,
        usage=usage,
    )
    while not driver.finished:
        driver.step()
    return driver.build_result()
