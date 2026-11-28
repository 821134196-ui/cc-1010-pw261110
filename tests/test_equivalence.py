"""Equivalence of pure-main and speculative decoding, verified prefix, rejections."""

from __future__ import annotations

import unittest

from specdrill import (
    BatchConfig,
    SessionConfig,
    VerifiedSink,
    run_batch,
    run_main_only,
    run_speculative,
)


def session(name: str, length: int, prompt: tuple[str, ...] = ("p",)) -> SessionConfig:
    return SessionConfig(session_id=name, prompt=prompt, length=length)


class EquivalenceTests(unittest.TestCase):
    def test_speculative_output_equals_main_only_output(self) -> None:
        for length in (0, 1, 2, 5, 11, 20):
            for k in (1, 2, 3, 4, 8):
                with self.subTest(length=length, k=k):
                    cfg = session(f"eq-{length}-{k}", length)
                    main = run_main_only(cfg, VerifiedSink())
                    spec = run_speculative(cfg, VerifiedSink(), k=k)
                    self.assertEqual(main.output, spec.output)
                    self.assertEqual(main.status, "completed")
                    self.assertEqual(spec.status, "completed")

    def test_divergent_drafts_do_not_change_output(self) -> None:
        cfg = session("div", 16)
        baseline = run_main_only(cfg, VerifiedSink())
        for offset in range(4):
            with self.subTest(offset=offset):
                plan = {round_index: offset for round_index in range(20)}
                spec = run_speculative(cfg, VerifiedSink(), k=4, plan=plan)
                self.assertEqual(baseline.output, spec.output)

    def test_all_published_tokens_were_verified(self) -> None:
        cfg = session("pub", 9)
        sink = VerifiedSink()
        result = run_speculative(cfg, sink, k=3, plan={1: 1})
        verified = sink.verified_prefix("pub")
        self.assertEqual(result.output, verified)
        for event in result.published_events:
            self.assertLess(event.position, event.verified_through)
            self.assertEqual(event.token, verified[event.position])

    def test_accepted_segment_is_a_prefix_of_the_proposal(self) -> None:
        cfg = session("seg", 12)
        result = run_speculative(cfg, VerifiedSink(), k=4, plan={0: 2, 2: 0, 3: 3})
        for record in result.rounds:
            self.assertEqual(
                record.proposals[: len(record.accepted)], record.accepted
            )
            self.assertEqual(
                record.proposals[len(record.accepted) :], record.rejected
            )

    def test_target_positions_never_exceed_one_block_plus_one(self) -> None:
        cfg = session("pos", 15)
        result = run_speculative(cfg, VerifiedSink(), k=4, plan={1: 0})
        for record in result.rounds:
            self.assertLessEqual(record.target_positions, len(record.proposals) + 1)
            self.assertGreaterEqual(record.target_positions, 1)


class RejectionTests(unittest.TestCase):
    def test_rejected_suffix_and_restart_position(self) -> None:
        cfg = session("rej", 8)
        result = run_speculative(cfg, VerifiedSink(), k=4, plan={0: 1})
        first = result.rounds[0]
        self.assertEqual(first.start_position, 0)
        self.assertEqual(len(first.accepted), 1)
        self.assertEqual(len(first.rejected), 3)
        self.assertTrue(all(tok.startswith("<wrong:0:") for tok in first.rejected))
        self.assertEqual(first.restart_at, 2)
        # The correction token lands exactly at the first rejected position.
        self.assertEqual(first.target_token, result.output[1])

        second = result.rounds[1]
        self.assertEqual(second.start_position, first.restart_at)

    def test_full_rejection_correction_claims_the_first_position(self) -> None:
        cfg = session("full", 4)
        result = run_speculative(cfg, VerifiedSink(), k=3, plan={0: 0})
        first = result.rounds[0]
        self.assertEqual(first.accepted, ())
        self.assertEqual(first.rejected_start, 0)
        # The correction token occupies position 0; the next round resumes
        # at position 1.  The rejected draft is gone, not shifted in.
        self.assertEqual(first.restart_at, 1)
        self.assertEqual(result.rounds[1].start_position, 1)
        self.assertEqual(result.output, run_main_only(cfg, VerifiedSink()).output)

    def test_restart_positions_are_monotonic_and_inside_output(self) -> None:
        cfg = session("mono", 20)
        result = run_speculative(
            cfg, VerifiedSink(), k=5, plan={1: 2, 4: 0, 6: 1}
        )
        positions = result.restart_positions
        self.assertEqual(list(positions), sorted(positions))
        for position in positions:
            self.assertLess(position, len(result.output))

    def test_no_rejected_suffix_is_ever_published(self) -> None:
        cfg = session("leak", 12)
        sink = VerifiedSink()
        result = run_speculative(cfg, sink, k=4, plan={0: 1, 2: 2})
        published = set(result.output)
        for record in result.rounds:
            for token in record.rejected:
                self.assertNotIn(token, published)
                self.assertNotIn(token, sink.verified_prefix("leak"))


class ComparisonTests(unittest.TestCase):
    def test_speculation_saves_main_calls(self) -> None:
        cfg = session("save", 24)
        main_report = run_batch(BatchConfig(sessions=(cfg,), k=4), strategy="main")
        spec_report = run_batch(BatchConfig(sessions=(cfg,), k=4), strategy="speculative")
        self.assertLess(
            spec_report.usage.target_calls, main_report.usage.target_calls
        )
        self.assertLess(spec_report.cost, main_report.cost)
        self.assertEqual(
            main_report.sessions[0].output, spec_report.sessions[0].output
        )

    def test_cost_model_charges_every_kind_of_work(self) -> None:
        from specdrill import CostModel, Usage

        usage = Usage(
            draft_calls=2,
            draft_tokens=3,
            target_calls=1,
            target_positions=4,
        )
        model = CostModel(
            target_call=100, target_position=10, draft_call=5, draft_position=1
        )
        self.assertEqual(model.cost(usage), 2 * 5 + 3 * 1 + 100 + 40)


if __name__ == "__main__":
    unittest.main()
