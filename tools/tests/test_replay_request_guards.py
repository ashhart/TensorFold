"""Regression guards for replay_request journal parsing, output normalization, and origin checks."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import replay_request as rr

FP = "ab" * 32


class ReplayRequestGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "requests.jsonl"

    def test_read_journal_skips_corrupt_types_recursion_and_nan_without_crashing(self):
        now = int(time.time())
        lines = [
            json.dumps({"version": True, "kind": "start", "id": "bool-ver", "path": "/v1/completions", "body": {}}),
            json.dumps({"version": 1, "kind": "start", "id": ["unhashable"], "path": "/v1/completions", "body": {}}),
            json.dumps({"version": 1, "kind": "start", "id": "ok-1", "path": "/v1/completions", "fingerprint": FP, "body": {}}),
            json.dumps({"version": 1, "kind": "quarantine", "id": "ok-1", "fingerprint": ["bad"], "at": now}),
            json.dumps({"version": 1, "kind": "quarantine", "id": "ok-1", "fingerprint": FP, "at": None}),
            json.dumps({"version": 1, "kind": "quarantine", "id": "ok-1", "fingerprint": FP, "at": True}),
            json.dumps({"version": 1, "kind": "quarantine", "id": "ok-1", "fingerprint": FP, "at": 10**400}),
            json.dumps({"version": 1, "kind": "clear", "fingerprint": {"bad": 1}}),
            json.dumps({"version": 1, "kind": "finish", "id": {"bad": 1}, "status": 200}),
            '{"version":1,"kind":"start","id":"nan-rec","at":NaN,"path":"/v1/completions","body":{}}',
            "[" * 10000 + "]" * 10000,
        ]
        self.path.write_text("\n".join(lines) + "\n")
        entries, skipped = rr.read_journal(self.path, now=now)
        self.assertEqual(set(entries), {"ok-1"})
        self.assertFalse(entries["ok-1"]["refused"])
        self.assertEqual(skipped, len(lines) - 1)

        for bad_now in (True, float("nan"), float("inf"), 10**400, "now"):
            with self.subTest(now=bad_now), self.assertRaises(rr.ReplayError):
                rr.read_journal(self.path, now=bad_now)

    def test_output_of_rejects_malformed_shapes_nan_and_recursion_as_value_error(self):
        bad_nonstream = [
            b"null",
            b"[1, 2]",
            b'{"choices": 1}',
            b'{"choices": [null]}',
            b'{"choices": [{"index": 0, "message": "not-a-dict"}]}',
            b'{"choices": [{"index": 0, "message": {"tool_calls": [null]}}]}',
            b'{"choices": [], "usage": "bad"}',
            b'{"choices": [], "x": NaN}',
            b"[" * 10000 + b"]" * 10000,
        ]
        for raw in bad_nonstream:
            with self.subTest(raw=raw[:40]), self.assertRaises(ValueError):
                rr.output_of(raw, False)

        for raw in (b"data: null\n\ndata: [DONE]\n\n", b"data: " + b"[" * 10000 + b"]" * 10000 + b"\n\n"):
            with self.subTest(stream=raw[:30]), self.assertRaises(ValueError):
                rr.output_of(raw, True)

    def test_replay_validates_origin_ports_empty_user_and_bad_reference(self):
        entry = {
            "start": {"id": "r1", "path": "/v1/completions", "fingerprint": FP, "body": {"prompt": "hi"}},
            "prepared": None,
            "finish": {"status": 200, "stream": False, "reply_base64": 12345},
            "quarantine": [],
        }
        calls = []

        def send(url, body):
            calls.append((url, body))
            return 200, b"{}"

        for bad_base in (
            123,
            "http://@127.0.0.1:8080",
            "http://:8080",
            "http://127.0.0.1:0",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:8080\\x",
        ):
            with self.subTest(base=bad_base), self.assertRaises(rr.ReplayError):
                rr.replay(entry, bad_base, send)
        self.assertEqual(calls, [])

        with self.assertRaises(rr.ReplayError):
            rr.reference(entry)

    def test_clear_rejects_non_hex_and_missing_fingerprints(self):
        lock = Path(f"{self.path}.lock")
        lock.write_bytes(b"")
        self.path.write_bytes(b"")
        for bad_target in ("z" * 64, "short", "missing-id"):
            with self.subTest(target=bad_target), self.assertRaises(rr.ReplayError):
                rr.clear(self.path, bad_target, {"missing-id": {"start": {"id": "missing-id"}}})


if __name__ == "__main__":
    unittest.main()
