"""Focused stream-cut, census and gate guard tests for tools/conformance_lifecycle.py."""
import io
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent
for path in (str(TOOLS_DIR), str(TESTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import conformance  # noqa: E402
import conformance_lifecycle as lc  # noqa: E402
from fake_served_api import doc  # noqa: E402


class FakeResponse:
    def __init__(self, lines, status=200):
        self.status = status
        self._buf = io.BytesIO(b"".join(lines))

    def readline(self):
        return self._buf.readline()


class ConformanceLifecycleGuardTests(unittest.TestCase):
    BASE = {"running": 0, "waiting": 0, "active": 0, "lanes_free": 8}

    def test_census_and_unheld_reject_malformed_nonfinite_and_bool_values(self):
        bad_loads = [
            b'{"running": 0, "waiting": 0, "capacity": {"pools": [{"available_tokens": "bad"}]}}',
            b'{"running": false, "waiting": 0}',
            b'{"running": 0, "waiting": 0, "x": NaN}',
            b'[' * 12000 + b']' * 12000,
            b'{"running": 0, "waiting": 0, "capacity": {"pools": [{"promised_tokens": true, "available_tokens": 1}]}}',
        ]
        for raw in bad_loads:
            with self.subTest(raw=raw[:40]):
                client = type("Stub", (), {"get": lambda _s, _p, data=raw: (200, data)})()
                self.assertIsNone(lc.census(client))
        self.assertIsNone(lc.unheld({"available_tokens": "oops"}))
        self.assertIsNone(lc.unheld({"available_tokens": True}))
        self.assertFalse(lc.quiet({"running": False, "waiting": 0, "active": 0}))

    def test_stream_cut_uses_https_and_handles_malformed_sse_without_crashing(self):
        client = type("Client", (), {"base": "https://127.0.0.1:8443", "model": "m", "timeout": 5})()
        created = []

        class FakeHTTPS:
            def __init__(self, host, port, timeout=None):
                created.append((host, port))
                self.sock = mock.Mock()

            def request(self, *_args):
                pass

            def getresponse(self):
                return FakeResponse([b'data: {"choices": [{"delta": {"content": "a"}}]}\n'])

            def close(self):
                pass

        with mock.patch("http.client.HTTPSConnection", FakeHTTPS):
            got = lc.stream_cut(client, {"messages": []}, 1)
        self.assertEqual(created, [("127.0.0.1", 8443)])
        self.assertEqual((got["chunks"], got["ended"]), (1, False))
        self.assertNotIn("error", got)

        http_client = type("Client", (), {"base": "http://127.0.0.1:8080", "model": "m", "timeout": 5})()
        for bad_line in (b"data: []\n", b'data: {"choices": null}\n', b'data: {"choices": ["bad"]}\n'):
            with self.subTest(bad_line=bad_line):
                class BadHTTP:
                    def __init__(self, *_args, **_kw):
                        self.sock = None

                    def request(self, *_args):
                        pass

                    def getresponse(self):
                        return FakeResponse([bad_line])

                    def close(self):
                        pass

                with mock.patch("http.client.HTTPConnection", BadHTTP):
                    got = lc.stream_cut(http_client, {"messages": []}, 1)
                self.assertIn("error", got)

        bad_after = lc.stream_cut(http_client, {"messages": []}, 0)
        self.assertIn("error", bad_after)

    def test_cancel_and_evict_gates_reject_empty_bool_and_negative_counts(self):
        a = conformance.reply_row(200, doc())
        empty_cuts = lc.cancel_gate([(a, a)], [], [], [], 0, self.BASE)
        self.assertFalse(empty_cuts["passed"])
        bool_counted = lc.cancel_gate([(a, a)], [{"chunks": 4, "ended": False}], [True], [True], True, self.BASE)
        self.assertFalse(bool_counted["passed"])
        bool_chunks = lc.cancel_gate([(a, a)], [{"chunks": True, "ended": False}], [True], [True], 1, self.BASE)
        self.assertFalse(bool_chunks["passed"])

        def row(cached):
            return {**conformance.reply_row(200, doc()), "cached": cached}

        empty_warm = lc.evict_gate(row(0), [], row(0), [row(0)], True, self.BASE)
        self.assertFalse(empty_warm["passed"])
        for kept, now in ((True, False), (-5, -10), (10, -1), (10, False)):
            with self.subTest(kept=kept, now=now):
                gate = lc.evict_gate(row(0), [row(0), row(kept)], row(now), [row(0)], True, self.BASE)
                self.assertFalse(gate["passed"])


if __name__ == "__main__":
    unittest.main()
