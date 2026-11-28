"""End-to-end tests for the local service."""

from __future__ import annotations

import json
import threading
import time
import unittest
import urllib.error
import urllib.request

from specdrill import SessionConfig, VerifiedSink, run_main_only
from specdrill.server import make_server


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = make_server("127.0.0.1", 0)
        cls.base = "http://127.0.0.1:%d" % cls.server.server_address[1]
        cls.thread = threading.Thread(
            target=cls.server.serve_forever, daemon=True
        )
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    # -- helpers -----------------------------------------------------------

    def request(self, method: str, path: str, payload=None):
        data = None
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            self.base + path, data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def run_to_completion(self, payload, timeout: float = 10.0):
        status, body = self.request("POST", "/generate", payload)
        self.assertEqual(status, 202, body)
        batch_id = body["batch_id"]
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            status, body = self.request("GET", f"/report/{batch_id}")
            if status == 200:
                return body
            self.assertEqual(status, 202, body)
            time.sleep(0.01)
        self.fail("batch did not finish in time")

    # -- tests -------------------------------------------------------------

    def test_health(self) -> None:
        status, body = self.request("GET", "/healthz")
        self.assertEqual((status, body), (200, {"ok": True}))

    def test_generate_returns_only_verified_tokens(self) -> None:
        payload = {
            "sessions": [{"session_id": "s", "prompt": ["p"], "length": 12}],
            "k": 3,
            "plans": {"s": {"1": 1}},
        }
        report = self.run_to_completion(payload)
        session = report["sessions"][0]
        baseline = run_main_only(
            SessionConfig("s", ("p",), 12), VerifiedSink()
        ).output
        self.assertEqual(session["output"], list(baseline))
        for event in session["published_events"]:
            self.assertLess(event["position"], event["verified_through"])
        rejected = {
            token
            for round_ in session["rounds"]
            for token in round_["rejected"]
        }
        self.assertTrue(rejected)
        self.assertFalse(rejected & set(session["output"]))

    def test_streaming_emits_tokens_then_report(self) -> None:
        payload = {
            "sessions": [{"session_id": "s", "prompt": [], "length": 5}],
            "k": 2,
            "stream": True,
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base + "/generate",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            self.assertEqual(response.status, 200)
            self.assertEqual(
                response.headers["Content-Type"], "application/x-ndjson"
            )
            events = [json.loads(line) for line in response.read().splitlines()]
        tokens = [e for e in events if e["type"] == "token"]
        self.assertEqual(len(tokens), 5)
        self.assertEqual([e["position"] for e in tokens], list(range(5)))
        self.assertEqual(events[-1]["type"], "report")
        self.assertEqual(
            [e["token"] for e in tokens], events[-1]["sessions"][0]["output"]
        )

    def test_mixed_lengths_in_one_batch(self) -> None:
        payload = {
            "sessions": [
                {"session_id": "short", "prompt": [], "length": 2},
                {"session_id": "long", "prompt": [], "length": 15},
            ],
            "k": 4,
        }
        report = self.run_to_completion(payload)
        self.assertEqual(report["sessions"][0]["output_length"], 2)
        self.assertEqual(report["sessions"][1]["output_length"], 15)

    def test_cancel_on_session_terminates_running_branch(self) -> None:
        payload = {
            "sessions": [
                {"session_id": "long", "prompt": [], "length": 60},
                {"session_id": "short", "prompt": [], "length": 2},
            ],
            "k": 2,
            "cancel_on_session": "short",
        }
        report = self.run_to_completion(payload)
        long, short = report["sessions"]
        self.assertEqual(short["status"], "completed")
        self.assertEqual(long["status"], "cancelled")
        self.assertLess(long["output_length"], 60)
        self.assertEqual(long["cancelled_at"], long["output_length"])
        self.assertEqual(long["usage"]["draft_branches_cancelled"], 1)

    def test_delete_cancels_running_batch(self) -> None:
        payload = {
            "sessions": [
                {"session_id": "s", "prompt": [], "length": 200},
            ],
            "k": 2,
            "pace_seconds": 0.005,
        }
        status, body = self.request("POST", "/generate", payload)
        self.assertEqual(status, 202)
        batch_id = body["batch_id"]
        status, body = self.request("DELETE", f"/batch/{batch_id}")
        self.assertEqual(status, 202, body)
        self.assertEqual(body["state"], "cancelling")

        start = time.monotonic()
        while time.monotonic() - start < 10:
            status, body = self.request("GET", f"/report/{batch_id}")
            if status == 200:
                break
            time.sleep(0.01)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["sessions"][0]["status"], "cancelled")
        self.assertLess(body["sessions"][0]["output_length"], 200)

    def test_error_batch_reports_resource_usage(self) -> None:
        payload = {
            "sessions": [
                {"session_id": "bad", "prompt": [], "length": 20},
                {"session_id": "ok", "prompt": [], "length": 4},
            ],
            "k": 3,
            "fail_session": "bad",
            "fail_at_round": 2,
        }
        report = self.run_to_completion(payload)
        bad = report["sessions"][0]
        ok = report["sessions"][1]
        self.assertEqual(bad["status"], "error")
        self.assertEqual(bad["usage"]["draft_branches_failed"], 1)
        self.assertGreater(bad["usage"]["draft_calls"], 0)
        self.assertEqual(ok["status"], "completed")
        self.assertGreater(report["cost"], 0)

    def test_validation_rejects_bad_payloads(self) -> None:
        bad_payloads = [
            {},
            {"sessions": []},
            {"sessions": [{"session_id": "a", "length": -1}]},
            {"sessions": [{"session_id": "a", "length": 3, "prompt": [1]}]},
            {"sessions": [{"session_id": "a", "length": 3,
                           "session_id2": "x", "extra": 1}], "k": 0},
            {"sessions": [{"session_id": "a", "length": 3}],
             "plans": {"ghost": {"0": 1}}},
            {"sessions": [{"session_id": "a", "length": 3}],
             "cancel_on_session": "ghost"},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                status, body = self.request("POST", "/generate", payload)
                self.assertEqual(status, 400, body)
                self.assertIn("error", body)

    def test_unknown_batch_endpoints(self) -> None:
        status, _ = self.request("GET", "/report/nope")
        self.assertEqual(status, 404)
        status, _ = self.request("DELETE", "/batch/nope")
        self.assertEqual(status, 404)

    def test_duplicate_session_ids_rejected(self) -> None:
        payload = {
            "sessions": [
                {"session_id": "a", "length": 3},
                {"session_id": "a", "length": 4},
            ]
        }
        status, body = self.request("POST", "/generate", payload)
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main()
