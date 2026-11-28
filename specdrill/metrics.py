"""Deterministic accounting for the speculative-decoding drill.

Everything in here is a plain data record.  No wall-clock timing is used:
the fake executors have a synthetic cost model so that two runs can be
compared bit-for-bit in CI.
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CostModel:
    """Synthetic price of one unit of work.

    The point of speculative decoding is that a main-executor *call* is
    much more expensive than the positions it evaluates, while the
    lightweight executor is cheap.  The defaults encode that asymmetry in
    whole units so that every reported cost is exact.
    """

    target_call: float = 100.0
    target_position: float = 10.0
    draft_call: float = 5.0
    draft_position: float = 1.0

    def cost(self, usage: "Usage") -> float:
        total = (
            usage.draft_calls * self.draft_call
            + usage.draft_tokens * self.draft_position
            + usage.target_calls * self.target_call
            + usage.target_positions * self.target_position
        )
        # Costs are compared exactly in tests; keep float artefacts out.
        return round(total, 6)


# ---------------------------------------------------------------------------
# Resource usage
# ---------------------------------------------------------------------------


@dataclass
class Usage:
    """Counters for work actually performed, including aborted work.

    A cancelled or failed batch keeps the counters that were spent before
    the abort, which is what makes "how much did the bad batch cost?"
    answerable after the fact.
    """

    draft_calls: int = 0
    draft_tokens: int = 0
    target_calls: int = 0
    target_positions: int = 0
    draft_branches_started: int = 0
    draft_branches_completed: int = 0
    draft_branches_cancelled: int = 0
    draft_branches_failed: int = 0
    published_tokens: int = 0

    def cost(self, model: CostModel) -> float:
        return model.cost(self)

    def merged(self, other: "Usage") -> "Usage":
        """Return a new Usage holding the sum of both counters."""
        total = Usage()
        for name in self.__dataclass_fields__:
            setattr(total, name, getattr(self, name) + getattr(other, name))
        return total

    def copy(self) -> "Usage":
        clone = Usage()
        for name in self.__dataclass_fields__:
            setattr(clone, name, getattr(self, name))
        return clone


# ---------------------------------------------------------------------------
# Per-round trace
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PublishEvent:
    """One token handed to the outside world.

    ``verified_through`` is the length of the verified prefix at the moment
    of publication.  A sink refuses to publish a token at or beyond it, so
    unverified draft tokens can never leak.
    """

    session_id: str
    position: int
    token: str
    round_index: int
    verified_through: int


@dataclass(frozen=True)
class RoundRecord:
    """Trace of one draft/verify round.

    Positions are absolute indices into the session's generated sequence
    (prompt excluded).

    ``rejected_start`` is where the first rejected draft token sat;
    ``restart_at`` is where the *next* round begins, i.e. one past the
    correction token that replaced the rejected draft.  With a full
    acceptance there is no restart and ``restart_at`` is ``None``.
    """

    round_index: int
    start_position: int
    proposals: tuple[str, ...]
    accepted: tuple[str, ...]
    rejected: tuple[str, ...]
    target_token: str | None
    target_positions: int
    restart_at: int | None
    stop_reason: str | None

    @property
    def rejected_start(self) -> int | None:
        """Absolute position of the first rejected draft token, if any."""
        if not self.rejected:
            return None
        return self.start_position + len(self.accepted)

    @property
    def proposed_tokens(self) -> int:
        return len(self.proposals)

    @property
    def accepted_tokens(self) -> int:
        return len(self.accepted)

    @property
    def rejected_tokens(self) -> int:
        return len(self.rejected)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SessionResult:
    session_id: str
    status: str  # completed | cancelled | error
    prompt: tuple[str, ...]
    output: tuple[str, ...]
    rounds: tuple[RoundRecord, ...]
    usage: Usage
    published_events: tuple[PublishEvent, ...]
    stop_reason: str | None = None
    cancelled_at: int | None = None
    error: str | None = None

    @property
    def proposed_tokens(self) -> int:
        return sum(round_.proposed_tokens for round_ in self.rounds)

    @property
    def accepted_tokens(self) -> int:
        return sum(round_.accepted_tokens for round_ in self.rounds)

    @property
    def rejected_tokens(self) -> int:
        return sum(round_.rejected_tokens for round_ in self.rounds)

    @property
    def restart_positions(self) -> tuple[int, ...]:
        return tuple(
            round_.restart_at
            for round_ in self.rounds
            if round_.restart_at is not None
        )

    @property
    def rejected_suffixes(self) -> tuple[tuple[int, tuple[str, ...]], ...]:
        return tuple(
            (record.rejected_start, record.rejected)
            for record in self.rounds
            if record.rejected and record.rejected_start is not None
        )


@dataclass(frozen=True)
class BatchReport:
    sessions: tuple[SessionResult, ...]
    usage: Usage
    cost: float
    cost_model: CostModel

    def by_id(self, session_id: str) -> SessionResult:
        for result in self.sessions:
            if result.session_id == session_id:
                return result
        raise KeyError(session_id)

    @property
    def completed(self) -> tuple[SessionResult, ...]:
        return tuple(s for s in self.sessions if s.status == "completed")

    @property
    def cancelled(self) -> tuple[SessionResult, ...]:
        return tuple(s for s in self.sessions if s.status == "cancelled")

    @property
    def failed(self) -> tuple[SessionResult, ...]:
        return tuple(s for s in self.sessions if s.status == "error")


def sum_usage(results: tuple[SessionResult, ...] | list[SessionResult]) -> Usage:
    total = Usage()
    for result in results:
        total = total.merged(result.usage)
    return total
