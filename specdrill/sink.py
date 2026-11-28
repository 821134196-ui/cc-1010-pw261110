"""The only door to the outside world: a sink for verified prefixes.

Invariants enforced here, not merely documented:

* A token can be published only if it is already part of that session's
  verified prefix.
* The published token must be exactly the verified token at that
  position (no substitution after the fact).
* Per-session publishing is contiguous and starts at position 0.
* Watermarks are per session, so sessions of different lengths in the
  same batch never share a frontier.

Every refusal raises :class:`UnverifiedPublishError` and no state is
mutated.
"""

from __future__ import annotations

from .errors import SinkError, UnverifiedPublishError
from .metrics import PublishEvent


class VerifiedSink:
    """Collects tokens that have passed main-executor verification."""

    def __init__(self) -> None:
        self._verified: dict[str, list[str]] = {}
        self._published: dict[str, list[str]] = {}
        self._events: list[PublishEvent] = []

    # -- session lifecycle -------------------------------------------------

    def open_session(self, session_id: str) -> None:
        if session_id in self._verified:
            raise SinkError(f"session {session_id!r} already open")
        self._verified[session_id] = []
        self._published[session_id] = []

    def has_session(self, session_id: str) -> bool:
        return session_id in self._verified

    def _require(self, session_id: str) -> None:
        if session_id not in self._verified:
            raise SinkError(f"unknown session {session_id!r}")

    # -- verification ------------------------------------------------------

    def commit(self, session_id: str, tokens: tuple[str, ...] | list[str]) -> None:
        """Extend the verified prefix with tokens confirmed by the main executor."""
        self._require(session_id)
        self._verified[session_id].extend(tokens)

    def verified_prefix(self, session_id: str) -> tuple[str, ...]:
        self._require(session_id)
        return tuple(self._verified[session_id])

    def watermark(self, session_id: str) -> int:
        """Number of positions verified for this session so far."""
        self._require(session_id)
        return len(self._verified[session_id])

    # -- publication -------------------------------------------------------

    def publish(self, session_id: str, token: str, round_index: int) -> PublishEvent:
        """Publish the next verified token for ``session_id``.

        The position is implied (``len(published)``); callers cannot
        skip ahead.  The token is checked against the verified prefix.
        """
        self._require(session_id)
        position = len(self._published[session_id])
        watermark = len(self._verified[session_id])
        if position >= watermark:
            raise UnverifiedPublishError(session_id, position, watermark)
        expected = self._verified[session_id][position]
        if token != expected:
            raise SinkError(
                f"session {session_id!r}: token at position {position} is "
                f"{expected!r}, refusing to publish {token!r}"
            )
        self._published[session_id].append(token)
        event = PublishEvent(
            session_id=session_id,
            position=position,
            token=token,
            round_index=round_index,
            verified_through=watermark,
        )
        self._events.append(event)
        return event

    def published(self, session_id: str) -> tuple[str, ...]:
        self._require(session_id)
        return tuple(self._published[session_id])

    def events(self) -> tuple[PublishEvent, ...]:
        return tuple(self._events)

    def snapshot(self) -> dict[str, dict[str, object]]:
        return {
            session_id: {
                "published": tuple(self._published[session_id]),
                "verified": tuple(self._verified[session_id]),
                "watermark": len(self._verified[session_id]),
            }
            for session_id in self._verified
        }
