"""Token sources and a deterministic fake world.

The "world" is a per-session reference sequence produced by a known
generator.  The main executor agrees with the world.  The lightweight
executor may be given a *disagreement plan*: for specific draft rounds it
returns tokens that diverge from the world at a known offset, which makes
every rejection, restart point and counter reproducible.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Sequence, TypeAlias

from .errors import MainExecutorError, SessionCancelled
from .metrics import Usage


TOKENS = (
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
    "hotel", "india", "juliet", "kilo", "lima", "mike", "november",
    "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform",
    "victor", "whiskey", "xray", "yankee", "zulu",
)


def _seed(*parts: str) -> int:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def token_for(seed_parts: Sequence[str], position: int) -> str:
    """Deterministic token for an absolute position under a seed."""
    return TOKENS[_seed(*seed_parts, str(position)) % len(TOKENS)]


class World:
    """Reference continuation for one session.

    ``World(session, prompt, length)`` yields a fixed list of tokens.
    The main executor always agrees with it; the draft executor can be
    told to disagree at chosen rounds.
    """

    def __init__(self, session_id: str, prompt: Sequence[str], length: int) -> None:
        if length < 0:
            raise ValueError("length must be >= 0")
        self.session_id = session_id
        self.prompt = tuple(prompt)
        self.length = length
        seed = ("world", session_id, *self.prompt)
        self.tokens: tuple[str, ...] = tuple(
            token_for(seed, i) for i in range(length)
        )

    def __len__(self) -> int:
        return self.length

    def token(self, position: int) -> str:
        return self.tokens[position]

    def slice(self, start: int, stop: int) -> tuple[str, ...]:
        return self.tokens[start:stop]


# A disagreement plan maps a round index to the number of *correct*
# draft tokens before divergence.  0 means the very first proposal is
# wrong.  Rounds not mentioned produce fully correct drafts.
DisagreementPlan: TypeAlias = Mapping[int, int]


@dataclass(frozen=True)
class DraftProposal:
    """What the lightweight executor returned for one round."""

    tokens: tuple[str, ...]
    divergent: bool
    divergence_offset: int | None


class FakeDraftExecutor:
    """Lightweight executor: proposes up to ``k`` tokens per call.

    It is deterministic given the world and the disagreement plan.  It
    also has a cooperative cancellation checkpoint so that a branch that
    is still running can be stopped.
    """

    def __init__(
        self,
        *,
        plan: DisagreementPlan | None = None,
        cancellation: "CancellationToken | None" = None,
    ) -> None:
        self.plan = dict(plan or {})
        self.cancellation = cancellation

    def propose(
        self,
        world: World,
        start_position: int,
        k: int,
        round_index: int,
        usage: Usage,
    ) -> DraftProposal:
        offset = self.plan.get(round_index)
        usage.draft_calls += 1
        tokens: list[str] = []
        for step in range(k):
            position = start_position + step
            if position >= world.length:
                break
            if self.cancellation is not None:
                self.cancellation.raise_if_cancelled()
            if offset is not None and step >= offset:
                # A deliberately wrong token that is also guaranteed to
                # differ from the *next* round's world token, so a bad
                # proposal cannot accidentally be accepted later.
                tokens.append(f"<wrong:{round_index}:{step}>")
            else:
                tokens.append(world.token(position))
            usage.draft_tokens += 1
        return DraftProposal(
            tokens=tuple(tokens),
            divergent=offset is not None,
            divergence_offset=offset,
        )


@dataclass(frozen=True)
class Verification:
    """Outcome of one main-executor call over one draft."""

    accepted: tuple[str, ...]
    rejected: tuple[str, ...]
    target_token: str | None
    target_positions: int


class FakeMainExecutor:
    """Main executor: verifies a draft and emits the correction token.

    A single call evaluates ``len(proposals) + 1`` positions: every draft
    token plus the position that produces the correction (or the next
    token when the whole draft is accepted).  This mirrors real
    block-verification accounting.

    ``fail_at_round`` injects a main-executor error before the round is
    charged, so failure batches can be measured.
    """

    def __init__(self, *, fail_at_round: int | None = None) -> None:
        self.fail_at_round = fail_at_round

    def verify(
        self,
        world: World,
        prompt_tokens: Sequence[str],
        start_position: int,
        proposals: Sequence[str],
        round_index: int,
        usage: Usage,
    ) -> Verification:
        if self.fail_at_round is not None and round_index == self.fail_at_round:
            raise MainExecutorError(
                f"injected main-executor failure in round {round_index}"
            )

        usage.target_calls += 1
        limit = world.length
        accepted: list[str] = []
        for offset, proposal in enumerate(proposals):
            position = start_position + offset
            if position >= limit:
                break
            # Every evaluated draft position is charged, including the
            # one that turns out to be wrong.
            usage.target_positions += 1
            if proposal == world.token(position):
                accepted.append(proposal)
            else:
                break

        accepted_count = len(accepted)
        rejected_start = start_position + accepted_count
        rejected = tuple(proposals[accepted_count:])

        # The correction token is free when the mismatch position itself
        # produced it; otherwise (full acceptance) the block verification
        # evaluates one extra position for the next token.
        target_token: str | None = None
        if rejected and rejected_start < limit:
            target_token = world.token(rejected_start)
        elif not rejected and rejected_start < limit:
            usage.target_positions += 1
            target_token = world.token(rejected_start)

        return Verification(
            accepted=tuple(accepted),
            rejected=rejected,
            target_token=target_token,
            target_positions=accepted_count + (1 if target_token is not None else 0),
        )


# ---------------------------------------------------------------------------
# Cancellation
# ---------------------------------------------------------------------------


class CancellationToken:
    """Cooperative cancellation shared by all branches of a batch.

    Draining is deliberately independent per branch: ``drain`` sets the
    flag once, and every executor checks the same token at its next
    checkpoint.  ``cancelled`` records which branches were terminated so
    the report can prove that a still-running branch really stopped.
    """

    def __init__(self) -> None:
        self._cancelled = False
        self._branches: dict[str, str] = {}
        self._terminated: set[str] = set()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def register(self, branch_id: str) -> None:
        self._branches[branch_id] = "running"

    def mark(self, branch_id: str, state: str) -> None:
        self._branches[branch_id] = state

    def cancel(self) -> None:
        self._cancelled = True

    def raise_if_cancelled(self) -> None:
        if self._cancelled:
            raise SessionCancelled("batch cancelled")

    @property
    def branches(self) -> dict[str, str]:
        return dict(self._branches)
