"""VerifiedSink tests: nothing unverified may leave the process."""

from __future__ import annotations

import unittest

from specdrill import SinkError, UnverifiedPublishError, VerifiedSink


class VerifiedSinkTests(unittest.TestCase):
    def test_publish_requires_verified_position(self) -> None:
        sink = VerifiedSink()
        sink.open_session("a")
        sink.commit("a", ("x",))
        event = sink.publish("a", "x", round_index=0)
        self.assertEqual(event.position, 0)
        self.assertEqual(event.verified_through, 1)
        self.assertEqual(sink.published("a"), ("x",))

    def test_cannot_publish_beyond_watermark(self) -> None:
        sink = VerifiedSink()
        sink.open_session("a")
        sink.commit("a", ("x",))
        sink.publish("a", "x", round_index=0)
        with self.assertRaises(UnverifiedPublishError) as ctx:
            sink.publish("a", "y", round_index=0)
        self.assertEqual(ctx.exception.position, 1)
        self.assertEqual(ctx.exception.verified_through, 1)
        self.assertEqual(sink.published("a"), ("x",))

    def test_cannot_publish_before_any_verification(self) -> None:
        sink = VerifiedSink()
        sink.open_session("a")
        with self.assertRaises(UnverifiedPublishError):
            sink.publish("a", "x", round_index=0)
        self.assertEqual(sink.published("a"), ())

    def test_cannot_substitute_token_at_verified_position(self) -> None:
        sink = VerifiedSink()
        sink.open_session("a")
        sink.commit("a", ("x", "y"))
        with self.assertRaises(SinkError):
            sink.publish("a", "y", round_index=0)
        self.assertEqual(sink.published("a"), ())

    def test_watermarks_are_per_session(self) -> None:
        sink = VerifiedSink()
        sink.open_session("short")
        sink.open_session("long")
        sink.commit("short", ("a",))
        sink.commit("long", ("a", "b", "c"))
        self.assertEqual(sink.watermark("short"), 1)
        self.assertEqual(sink.watermark("long"), 3)
        sink.publish("short", "a", 0)
        with self.assertRaises(UnverifiedPublishError):
            sink.publish("short", "b", 0)
        sink.publish("long", "a", 0)
        sink.publish("long", "b", 0)
        self.assertEqual(sink.published("long"), ("a", "b"))

    def test_unknown_session_rejected(self) -> None:
        sink = VerifiedSink()
        with self.assertRaises(SinkError):
            sink.publish("ghost", "x", 0)
        with self.assertRaises(SinkError):
            sink.commit("ghost", ("x",))

    def test_events_record_watermark_at_publication(self) -> None:
        sink = VerifiedSink()
        sink.open_session("a")
        sink.commit("a", ("x", "y", "z"))
        e0 = sink.publish("a", "x", round_index=0)
        e1 = sink.publish("a", "y", round_index=1)
        self.assertEqual((e0.verified_through, e1.verified_through), (3, 3))


if __name__ == "__main__":
    unittest.main()
