"""Demo: compare pure-main and speculative execution of the same batch.

Run:  python3 -m specdrill.demo
"""

from __future__ import annotations

import argparse
import json

from .batch import BatchConfig, run_batch
from .metrics import CostModel, Usage
from .session import SessionConfig


def _fmt_usage(usage: Usage) -> str:
    return (
        f"draft_calls={usage.draft_calls} draft_tokens={usage.draft_tokens} "
        f"target_calls={usage.target_calls} "
        f"target_positions={usage.target_positions}"
    )


def _session_table(result) -> str:
    rows = [
        f"  {result.session_id:<10} {result.status:<10} "
        f"out={len(result.output):<3} proposed={result.proposed_tokens:<3} "
        f"accepted={result.accepted_tokens:<3} rejected={result.rejected_tokens:<3} "
        f"restarts={result.restart_positions}"
    ]
    return "\n".join(rows)


def _round_lines(result, limit: int = 8) -> str:
    lines = []
    for record in result.rounds[:limit]:
        lines.append(
            f"    round {record.round_index}: start={record.start_position} "
            f"proposed={list(record.proposals)} accepted={list(record.accepted)} "
            f"rejected={list(record.rejected)} "
            f"rejected_start={record.rejected_start} "
            f"restart_at={record.restart_at}"
        )
    if len(result.rounds) > limit:
        lines.append(f"    ... {len(result.rounds) - limit} more rounds")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    sessions = (
        SessionConfig("short", ("once",), 6),
        SessionConfig("mid", ("upon", "a"), 14),
        SessionConfig("long", ("time",), 22),
    )
    plans = {
        "short": {0: 1},
        "mid": {1: 2, 3: 0},
        "long": {0: 0, 2: 1},
    }
    batch = BatchConfig(sessions=sessions, k=args.k, plans=plans)
    model = CostModel()

    main_report = run_batch(batch, strategy="main", cost_model=model)
    spec_report = run_batch(batch, strategy="speculative", cost_model=model)

    if args.json:
        print(json.dumps(
            {
                "main": {
                    "cost": main_report.cost,
                    "usage": main_report.usage.__dict__,
                    "sessions": [
                        {"id": s.session_id, "output": list(s.output)}
                        for s in main_report.sessions
                    ],
                },
                "speculative": {
                    "cost": spec_report.cost,
                    "usage": spec_report.usage.__dict__,
                    "sessions": [
                        {
                            "id": s.session_id,
                            "output": list(s.output),
                            "restarts": list(s.restart_positions),
                        }
                        for s in spec_report.sessions
                    ],
                },
                "same_outputs": all(
                    a.output == b.output
                    for a, b in zip(main_report.sessions, spec_report.sessions)
                ),
            },
            indent=2,
        ))
        return 0

    print("=== pure main ===")
    for result in main_report.sessions:
        print(_session_table(result))
    print(f"  batch usage: {_fmt_usage(main_report.usage)}")
    print(f"  cost: {main_report.cost}")
    print()
    print("=== speculative ===")
    for result in spec_report.sessions:
        print(_session_table(result))
        print(_round_lines(result, limit=3))
    print(f"  batch usage: {_fmt_usage(spec_report.usage)}")
    print(f"  cost: {spec_report.cost}")
    print()
    print(
        "same outputs:",
        [a.output == b.output for a, b in zip(main_report.sessions, spec_report.sessions)],
    )
    print(f"target calls: main={main_report.usage.target_calls} "
          f"spec={spec_report.usage.target_calls}")

    # Cancellation demo
    print()
    print("=== cancellation ===")
    cancelled = run_batch(
        BatchConfig(
            sessions=(
                SessionConfig("long", (), 40),
                SessionConfig("short", (), 2),
            ),
            k=2,
            cancel_on_session="short",
        )
    )
    for result in cancelled.sessions:
        print(
            f"  {result.session_id:<8} {result.status:<10} "
            f"out={len(result.output):<3} cancelled_at={result.cancelled_at} "
            f"branches_cancelled={result.usage.draft_branches_cancelled}"
        )

    # Error batch demo
    print()
    print("=== error batch ===")
    err = run_batch(
        BatchConfig(
            sessions=(SessionConfig("bad", (), 20), SessionConfig("ok", (), 5)),
            k=3,
            fail_session="bad",
            fail_at_round=2,
        )
    )
    for result in err.sessions:
        print(
            f"  {result.session_id:<5} {result.status:<10} out={len(result.output):<3} "
            f"{_fmt_usage(result.usage)} failed_branches="
            f"{result.usage.draft_branches_failed}"
        )
    print(f"  error batch cost: {err.cost} (failing session: "
          f"{err.by_id('bad').usage.cost(model)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
