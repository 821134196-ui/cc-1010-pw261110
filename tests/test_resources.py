"""Resource accounting for an error batch."""

from __future__ import annotations

import unittest

from specdrill import (
    BatchConfig,
    SessionConfig,
    VerifiedSink,
    run_batch,
    run_main_only,
)


class ErrorBatchTests(unittest.TestCase):
    def test_error_usage_keeps_work_spent_before_failure(self) -> None:
        cfg = SessionConfig("bad", ("p",), 30)
        report = run_batch(
            BatchConfig(sessions=(cfg,), k=3, fail_session="bad", fail_at_round=2)
        )
        result = report.by_id("bad")
        self.assertEqual(result.status, "error")
        self.assertIn("round 2", result.error)
        # Rounds 0 and 1 completed; round 2's draft was proposed and then
        # the main call failed, so three draft calls and two billed main
        # calls are charged, and the failed call is not billed.
        self.assertEqual(result.usage.draft_calls, 3)
        self.assertEqual(result.usage.target_calls, 2)
        self.assertEqual(result.usage.draft_branches_failed, 1)
        self.assertGreater(report.cost, 0)
        self.assertEqual(
            result.usage.target_positions,
            sum(r.target_positions for r in result.rounds),
        )

    def test_failed_session_output_is_a_verified_prefix(self) -> None:
        cfg = SessionConfig("bad2", ("p",), 30)
        baseline = run_main_only(cfg, VerifiedSink())
        report = run_batch(
            BatchConfig(sessions=(cfg,), k=4, fail_session="bad2", fail_at_round=3)
        )
        result = report.by_id("bad2")
        self.assertEqual(result.status, "error")
        self.assertEqual(result.output, baseline.output[: len(result.output)])
        for event in result.published_events:
            self.assertLess(event.position, event.verified_through)

    def test_rest_of_batch_continues_past_error(self) -> None:
        good = SessionConfig("good", ("p",), 10)
        bad = SessionConfig("bad", ("p",), 10)
        report = run_batch(
            BatchConfig(
                sessions=(good, bad, SessionConfig("after", ("p",), 6)),
                k=3,
                fail_session="bad",
                fail_at_round=1,
            )
        )
        self.assertEqual(report.by_id("bad").status, "error")
        self.assertEqual(report.by_id("good").status, "completed")
        self.assertEqual(report.by_id("after").status, "completed")

    def test_halt_on_error_cancels_remaining_branches(self) -> None:
        sessions = tuple(
            SessionConfig(f"s{i}", ("p",), 20) for i in range(4)
        )
        report = run_batch(
            BatchConfig(
                sessions=sessions,
                k=2,
                fail_session="s1",
                fail_at_round=0,
                halt_on_error=True,
            )
        )
        self.assertEqual(report.by_id("s1").status, "error")
        # s0, s2 and s3 may not have finished; none may be "running".
        for result in report.sessions:
            self.assertNotEqual(result.status, "running")
        # The failure's own cost is isolated and non-zero.
        self.assertGreater(report.by_id("s1").usage.draft_calls, 0)

    def test_main_only_batch_error_accounting(self) -> None:
        cfg = SessionConfig("m", ("p",), 10)
        report = run_batch(
            BatchConfig(
                sessions=(cfg,),
                fail_session="m",
                fail_at_round=4,
            ),
            strategy="main",
        )
        result = report.by_id("m")
        self.assertEqual(result.status, "error")
        # Four successful single-token calls before the failing one.
        self.assertEqual(result.usage.target_calls, 4)
        self.assertEqual(result.usage.target_positions, 4)
        self.assertEqual(result.usage.draft_calls, 0)
        self.assertEqual(len(result.output), 4)

    def test_batch_totals_equal_sum_of_sessions(self) -> None:
        sessions = (
            SessionConfig("a", ("p",), 5),
            SessionConfig("b", ("p",), 12),
            SessionConfig("c", ("p",), 8),
        )
        report = run_batch(
            BatchConfig(sessions=sessions, k=3, plans={"b": {0: 1}})
        )
        summed = sum(s.usage.target_calls for s in report.sessions)
        self.assertEqual(report.usage.target_calls, summed)
        expected_cost = sum(
            s.usage.cost(report.cost_model) for s in report.sessions
        )
        self.assertAlmostEqual(report.cost, expected_cost, places=6)


class DeterminismTests(unittest.TestCase):
    def test_same_config_produces_identical_reports(self) -> None:
        sessions = (
            SessionConfig("x", ("p",), 14),
            SessionConfig("y", ("q", "r"), 9),
            SessionConfig("z", ("p",), 21),
        )
        config = BatchConfig(
            sessions=sessions, k=4, plans={"x": {1: 2}, "z": {0: 0, 3: 1}}
        )
        first = run_batch(config)
        second = run_batch(config)
        self.assertEqual(first.usage, second.usage)
        self.assertEqual(first.cost, second.cost)
        for a, b in zip(first.sessions, second.sessions):
            self.assertEqual(a.output, b.output)
            self.assertEqual(a.rounds, b.rounds)
            self.assertEqual(a.published_events, b.published_events)


if __name__ == "__main__":
    unittest.main()
