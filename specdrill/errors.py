"""Exceptions for the speculative-decoding drill."""

from __future__ import annotations


class SpecDrillError(Exception):
    """Base class for everything raised by this package."""


class SessionCancelled(SpecDrillError):
    """Raised at a cooperative cancellation checkpoint."""


class MainExecutorError(SpecDrillError):
    """Injected failure of the main executor.

    The fake main executor raises this on the round that starts at the
    configured failure position.  The session keeps every counter spent
    before the failure so the error batch's resource usage is auditable.
    """


class UnverifiedPublishError(SpecDrillError):
    """A producer tried to publish a token outside the verified prefix.

    This is the hard boundary between the speculative machinery and the
    outside world.  It is never supposed to happen; a test drives it on
    purpose with a misbehaving producer.
    """

    def __init__(self, session_id: str, position: int, verified_through: int) -> None:
        super().__init__(
            f"session {session_id!r}: cannot publish position {position}; "
            f"verified prefix ends at {verified_through}"
        )
        self.session_id = session_id
        self.position = position
        self.verified_through = verified_through


class SinkError(SpecDrillError):
    """Misuse of the verified sink (unknown session, shrinking watermark, ...)."""
