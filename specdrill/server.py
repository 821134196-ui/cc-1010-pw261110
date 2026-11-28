"""Local text-generation service exposing the speculative drill over HTTP.

Standard library only.  Three operations:

``POST /generate``
    Runs a batch.  With ``"stream": true`` the response is
    ``application/x-ndjson``: one ``token`` event per published token, as
    soon as the token enters the verified prefix, then a final ``report``
    event.  Without it, the call returns ``202`` and the report is
    fetched from ``GET /report/<batch_id>``.

``GET /report/<batch_id>``
    The full report (verified outputs, per-round trace, resource usage).

``DELETE /batch/<batch_id>``
    Requests cooperative cancellation of a batch that is still running.
    Branches that are still executing are stopped at their own watermark;
    the resulting report marks them ``cancelled``.

The only tokens that ever reach a client are those released by
:class:`VerifiedSink`, i.e. tokens already in the main-verified prefix.
A draft suffix that gets rejected is never serialised.

Run:  python3 -m specdrill.server --port 8765
"""

from __future__ import annotations

import json
import queue
import threading
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from .batch import BatchConfig, run_batch
from .executors import CancellationToken
from .metrics import BatchReport, Usage
from .session import SessionConfig
from .sink import VerifiedSink


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def usage_dict(usage: Usage) -> dict[str, int]:
    return {name: getattr(usage, name) for name in usage.__dataclass_fields__}


def session_dict(result: Any) -> dict[str, Any]:
    return {
        "session_id": result.session_id,
        "status": result.status,
        "output": list(result.output),
        "output_length": len(result.output),
        "stop_reason": result.stop_reason,
        "cancelled_at": result.cancelled_at,
        "error": result.error,
        "usage": usage_dict(result.usage),
        "rounds": [
            {
                "round_index": record.round_index,
                "start_position": record.start_position,
                "proposals": list(record.proposals),
                "accepted": list(record.accepted),
                "rejected": list(record.rejected),
                "rejected_start": record.rejected_start,
                "restart_at": record.restart_at,
                "target_token": record.target_token,
                "target_positions": record.target_positions,
            }
            for record in result.rounds
        ],
        "published_events": [
            {
                "position": event.position,
                "token": event.token,
                "round_index": event.round_index,
                "verified_through": event.verified_through,
            }
            for event in result.published_events
        ],
    }


def report_dict(report: BatchReport) -> dict[str, Any]:
    return {
        "sessions": [session_dict(result) for result in report.sessions],
        "usage": usage_dict(report.usage),
        "cost": report.cost,
        "cost_model": asdict(report.cost_model),
    }


# ---------------------------------------------------------------------------
# A sink that announces publications
# ---------------------------------------------------------------------------


class StreamingSink(VerifiedSink):
    """VerifiedSink that pushes each published token onto a queue."""

    def __init__(self, events: "queue.Queue[dict[str, Any]]") -> None:
        super().__init__()
        self._event_queue = events

    def publish(self, session_id: str, token: str, round_index: int):
        event = super().publish(session_id, token, round_index)
        self._event_queue.put(
            {
                "type": "token",
                "session_id": session_id,
                "position": event.position,
                "token": event.token,
                "round_index": event.round_index,
                "verified_through": event.verified_through,
            }
        )
        return event


# ---------------------------------------------------------------------------
# Batch registry
# ---------------------------------------------------------------------------


class _Job:
    def __init__(self) -> None:
        self.cancellation = CancellationToken()
        self.events: queue.Queue[dict[str, Any]] = queue.Queue()
        self.report: BatchReport | None = None
        self.error: str | None = None
        self.done = threading.Event()


class BatchRegistry:
    """Runs batches on worker threads and remembers their reports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}

    def submit(
        self,
        sessions: tuple[SessionConfig, ...],
        *,
        strategy: str,
        k: int,
        plans: dict[str, dict[int, int]],
        fail_session: str | None,
        fail_at_round: int | None,
        cancel_on_session: str | None,
        pace_seconds: float = 0.0,
    ) -> tuple[str, _Job]:
        batch_id = uuid.uuid4().hex
        job = _Job()
        with self._lock:
            self._jobs[batch_id] = job

        batch = BatchConfig(
            sessions=sessions,
            k=k,
            plans=plans,
            fail_session=fail_session,
            fail_at_round=fail_at_round,
            cancel_on_session=cancel_on_session,
        )
        sink = StreamingSink(job.events)

        def worker() -> None:
            try:
                job.report = run_batch(
                    batch,
                    strategy=strategy,
                    sink=sink,
                    cancellation=job.cancellation,
                    pace_seconds=pace_seconds,
                )
            except Exception as exc:  # noqa: BLE001 - surfaced to the client
                job.error = f"{type(exc).__name__}: {exc}"
            finally:
                job.events.put({"type": "done"})
                job.done.set()

        threading.Thread(target=worker, daemon=True).start()
        return batch_id, job

    def job(self, batch_id: str) -> _Job | None:
        with self._lock:
            return self._jobs.get(batch_id)

    def cancel(self, batch_id: str) -> str:
        """Return ``cancelling``, ``finished`` or ``unknown``."""
        job = self.job(batch_id)
        if job is None:
            return "unknown"
        if job.done.is_set():
            return "finished"
        job.cancellation.cancel()
        return "cancelling"


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "SpecDrill/1.0"
    registry: BatchRegistry

    def log_message(self, fmt: str, *args: Any) -> None:
        pass

    # -- helpers -----------------------------------------------------------

    def _send(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("payload must be a JSON object")
        return data

    # -- routes ------------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/generate":
            self._send(404, {"error": "not found"})
            return
        try:
            payload = self._read_json()
            request = self._parse(payload)
        except ValueError as exc:
            self._send(400, {"error": str(exc)})
            return
        batch_id, job = self.registry.submit(**request)
        if payload.get("stream"):
            self._stream(batch_id, job)
        else:
            self._send(202, {"batch_id": batch_id, "state": "running"})

    def _stream(self, batch_id: str, job: _Job) -> None:
        """Emit verified tokens as NDJSON until the batch finishes."""
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.close_connection = True

        def write(event: dict[str, Any]) -> None:
            line = json.dumps(event) + "\n"
            self.wfile.write(line.encode("utf-8"))
            self.wfile.flush()

        while True:
            try:
                event = job.events.get(timeout=0.5)
            except queue.Empty:
                # The worker always posts "done", but a dropped connection
                # must not spin forever.
                if job.done.is_set():
                    break
                continue
            if event["type"] == "token":
                write(event)
                continue
            if event["type"] == "done":
                break
        if job.error is not None:
            write({"type": "error", "batch_id": batch_id, "error": job.error})
        elif job.report is not None:
            write(
                {
                    "type": "report",
                    "batch_id": batch_id,
                    "state": "done",
                    **report_dict(job.report),
                }
            )

    def do_GET(self) -> None:  # noqa: N802
        path = urlparse(self.path).path
        if path == "/healthz":
            self._send(200, {"ok": True})
            return
        parts = path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "report":
            job = self.registry.job(parts[1])
            if job is None:
                self._send(404, {"error": "unknown batch"})
                return
            if job.report is not None:
                self._send(
                    200,
                    {"batch_id": parts[1], "state": "done",
                     **report_dict(job.report)},
                )
                return
            if job.error is not None:
                self._send(
                    500,
                    {"batch_id": parts[1], "state": "error", "error": job.error},
                )
                return
            self._send(202, {"batch_id": parts[1], "state": "running"})
            return
        self._send(404, {"error": "not found"})

    def do_DELETE(self) -> None:  # noqa: N802
        parts = urlparse(self.path).path.strip("/").split("/")
        if len(parts) == 2 and parts[0] == "batch":
            state = self.registry.cancel(parts[1])
            if state == "unknown":
                self._send(404, {"error": "unknown batch"})
            elif state == "finished":
                self._send(409, {"error": "batch already finished"})
            else:
                self._send(202, {"batch_id": parts[1], "state": state})
            return
        self._send(404, {"error": "not found"})

    # -- request validation ------------------------------------------------

    def _parse(self, payload: dict[str, Any]) -> dict[str, Any]:
        raw_sessions = payload.get("sessions")
        if not isinstance(raw_sessions, list) or not raw_sessions:
            raise ValueError("'sessions' must be a non-empty list")

        sessions: list[SessionConfig] = []
        seen: set[str] = set()
        for entry in raw_sessions:
            if not isinstance(entry, dict):
                raise ValueError("each session must be an object")
            session_id = entry.get("session_id")
            if not isinstance(session_id, str) or not session_id:
                raise ValueError("session_id must be a non-empty string")
            if session_id in seen:
                raise ValueError(f"duplicate session_id {session_id!r}")
            seen.add(session_id)
            prompt = entry.get("prompt", [])
            if not isinstance(prompt, list) or not all(
                isinstance(tok, str) for tok in prompt
            ):
                raise ValueError("prompt must be a list of strings")
            length = entry.get("length")
            if not isinstance(length, int) or isinstance(length, bool) or length < 0:
                raise ValueError("length must be a non-negative integer")
            sessions.append(
                SessionConfig(
                    session_id=session_id, prompt=tuple(prompt), length=length
                )
            )

        strategy = payload.get("strategy", "speculative")
        if strategy not in {"main", "speculative"}:
            raise ValueError("strategy must be 'main' or 'speculative'")

        k = payload.get("k", 4)
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k must be an integer >= 1")

        raw_plans = payload.get("plans", {})
        if not isinstance(raw_plans, dict):
            raise ValueError("plans must be an object")
        plans: dict[str, dict[int, int]] = {}
        for session_id, plan in raw_plans.items():
            if session_id not in seen:
                raise ValueError(f"plan for unknown session {session_id!r}")
            if not isinstance(plan, dict):
                raise ValueError("each plan must be an object")
            parsed: dict[int, int] = {}
            for key, value in plan.items():
                try:
                    round_index = int(key)
                except (TypeError, ValueError) as exc:
                    raise ValueError("plan keys must be integers") from exc
                if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                    raise ValueError("plan offsets must be integers >= 0")
                parsed[round_index] = value
            plans[session_id] = parsed

        def optional_session(name: str) -> str | None:
            value = payload.get(name)
            if value is None:
                return None
            if not isinstance(value, str) or value not in seen:
                raise ValueError(f"{name} must name a session in the batch")
            return value

        fail_at_round = payload.get("fail_at_round")
        if fail_at_round is not None and (
            not isinstance(fail_at_round, int) or isinstance(fail_at_round, bool)
        ):
            raise ValueError("fail_at_round must be an integer")
        if fail_at_round is not None and fail_at_round < 0:
            raise ValueError("fail_at_round must be >= 0")

        pace_seconds = payload.get("pace_seconds", 0.0)
        if (
            not isinstance(pace_seconds, (int, float))
            or isinstance(pace_seconds, bool)
            or pace_seconds < 0
            or pace_seconds > 5
        ):
            raise ValueError("pace_seconds must be a number in [0, 5]")

        return {
            "sessions": tuple(sessions),
            "strategy": strategy,
            "k": k,
            "plans": plans,
            "fail_session": optional_session("fail_session"),
            "fail_at_round": fail_at_round,
            "cancel_on_session": optional_session("cancel_on_session"),
            "pace_seconds": float(pace_seconds),
        }


def make_server(host: str = "127.0.0.1", port: int = 0) -> ThreadingHTTPServer:
    registry = BatchRegistry()
    handler = type("BoundHandler", (Handler,), {"registry": registry})
    return ThreadingHTTPServer((host, port), handler)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="speculative decoding drill server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port)
    host, port = server.server_address[:2]
    print(f"specdrill listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
