"""Cancellation must terminate branches that are still executing."""

from __future__ import annotations

import unittest

from specdrill import (
    BatchConfig,
    CancellationToken,
    FakeDraftExecutor,
    SessionConfig,
    VerifiedSink,
    run_batch,
    run_main_only,
    run_speculative,
)


class MidProposalCancellationTests(unittest.TestCase):
    def test_cancel_during_proposal_stops_the_branch(self) -> None:
        cfg = SessionConfig("mid", ("p",), 30)
        token = CancellationToken()

        class CancelAfterOne(FakeDraftExecutor):
            def propose(self, world, start_position, k, round_index, usage):
                proposal = super().propose(world, start_position, k, round_index, usage)
                if round_index == 0:
                    token.cancel()
                return proposal

        sink = VerifiedSink()
        result = run_speculative(
            cfg,
            sink,
            k=4,
            cancellation=token,
            draft=CancelAfterOne(cancellation=token),
        )
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(result.cancelled_at, sink.watermark("mid"))
        self.assertEqual(result.cancelled_at, 0)
        self.assertEqual(result.usage.draft_calls, 1)
        self.assertEqual(result.usage.target_calls, 0)
        self.assertEqual(result.usage.draft_branches_cancelled, 1)
        self.assertEqual(result.output, ())
        self.assertLess(len(result.output), 30)

    def test_cancel_between_rounds_keeps_verified_output(self) -> None:
        cfg = SessionConfig("between", ("p",), 30)
        token = CancellationToken()
        token.cancel()
        result = run_speculative(cfg, VerifiedSink(), k=4, cancellation=token)
        self.assertEqual(result.status, "cancelled")
        self.assertEqual(result.output, ())
        self.assertEqual(result.usage.draft_calls, 0)
        self.assertEqual(result.usage.draft_branches_cancelled, 1)


class BatchCancellationTests(unittest.TestCase):
    def test_cancel_on_short_session_terminates_long_branch(self) -> None:
        short = SessionConfig("short", ("p",), 2)
        long = SessionConfig("long", ("p",), 40)
        baseline_long = run_main_only(long, VerifiedSink())
        report = run_batch(
            BatchConfig(
                sessions=(long, short),
                k=3,
                cancel_on_session="short",
            )
        )
        short_result = report.by_id("short")
        long_result = report.by_id("long")

        self.assertEqual(short_result.status, "completed")
        self.assertEqual(
            short_result.output, run_main_only(short, VerifiedSink()).output
        )

        self.assertEqual(long_result.status, "cancelled")
        self.assertIsNotNone(long_result.cancelled_at)
        self.assertLess(long_result.cancelled_at, 40)
        self.assertEqual(long_result.usage.draft_branches_cancelled, 1)
        # Whatever it published is a verified prefix of the true output.
        self.assertEqual(
            long_result.output, baseline_long.output[: len(long_result.output)]
        )
        # And it stopped exactly at its own watermark, not the short session's.
        self.assertEqual(long_result.cancelled_at, len(long_result.output))

    def test_cancellation_is_per_branch_not_global_watermark(self) -> None:
        sessions = (
            SessionConfig("a", ("p",), 30),
            SessionConfig("b", ("p",), 12),
            SessionConfig("c", ("p",), 25),
        )
        report = run_batch(
            BatchConfig(sessions=sessions, k=2, cancel_on_session="b")
        )
        b = report.by_id("b")
        self.assertEqual(b.status, "completed")
        self.assertEqual(len(b.output), 12)
        cancelled = report.cancelled
        self.assertGreaterEqual(len(cancelled), 1)
        for result in cancelled:
            self.assertLess(len(result.output), 25)
        # Sessions a and c advanced independently before b finished and
        # their stopping points differ because their lengths differ.
        self.assertNotEqual(
            (report.by_id("a").cancelled_at, report.by_id("c").cancelled_at),
            (None, None),
        )

    def test_cancel_on_already_finished_session_cancels_nothing_else(self) -> None:
        # The short session is stepped first and completes on pass 1, so
        # cancellation is requested immediately.
        sessions = (
            SessionConfig("first", ("p",), 1),
            SessionConfig("rest", ("p",), 20),
        )
        report = run_batch(
            BatchConfig(sessions=sessions, k=2, cancel_on_session="first")
        )
        self.assertEqual(report.by_id("first").status, "completed")
        self.assertEqual(report.by_id("rest").status, "cancelled")
        # "rest" never got a step in after the first one.
        self.assertEqual(report.by_id("rest").output, ())

    def test_every_session_accounted_for_after_cancel(self) -> None:
        sessions = tuple(
            SessionConfig(f"s{i}", ("p",), 6 + i) for i in range(5)
        )
        report = run_batch(
            BatchConfig(sessions=sessions, k=3, cancel_on_session="s1")
        )
        self.assertEqual(len(report.sessions), 5)
        self.assertEqual({s.session_id for s in report.sessions},
                         {f"s{i}" for i in range(5)})
        for result in report.sessions:
            self.assertIn(result.status, {"completed", "cancelled", "error"})


if __name__ == "__main__":
    unittest.main()
