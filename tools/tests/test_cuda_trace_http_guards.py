"""Focused endpoint, timeout and JSON guard tests for tools/cuda_trace_http.py."""
import io
import json
import math
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import cuda_trace_http as http_mod  # noqa: E402


class FakeReply:
    def __init__(self, body: bytes, status: int = 200):
        self.status = status
        self._buf = io.BytesIO(body)

    def read(self):
        return self._buf.read()

    def readline(self):
        return self._buf.readline()

    def close(self):
        pass


class CudaTraceHttpGuardTests(unittest.TestCase):
    def test_endpoint_rejects_empty_credentials_non_str_and_delimiters(self):
        self.assertEqual(http_mod.endpoint("http://127.0.0.1:8080"), 8080)
        bad_urls = [
            "http://@127.0.0.1:8080",
            "http://:@127.0.0.1:8080",
            "http://127.0.0.1:8080?",
            "http://127.0.0.1:8080#",
            "http://127.0.0.1:8080\n",
            None,
            123,
        ]
        for url in bad_urls:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    http_mod.endpoint(url)

    def test_remaining_response_and_lines_reject_bool_overflow_and_bad_timeouts(self):
        with self.assertRaises(ValueError):
            http_mod.remaining(True)
        with self.assertRaises(TimeoutError):
            http_mod.remaining(10**400)
        for bad_timeout in (True, False, 0, -1, math.nan, math.inf, 10**400):
            with self.subTest(timeout=bad_timeout):
                with self.assertRaises(ValueError):
                    with http_mod.response("http://127.0.0.1:8080", "/health", timeout=bad_timeout):
                        pass
                with self.assertRaises(ValueError):
                    list(http_mod.lines(FakeReply(b"a\n"), mock.Mock(), time.monotonic() + 10, timeout=bad_timeout))

    def test_response_and_request_reject_nonfinite_and_deep_json(self):
        class FakeConn:
            def __init__(self, *_args, **_kw):
                self.sock = mock.Mock()
                self.reply = FakeReply(b'{"ok": NaN}')

            def connect(self):
                pass

            def request(self, *_args):
                pass

            def getresponse(self):
                return self.reply

            def close(self):
                pass

        with mock.patch("http.client.HTTPConnection", FakeConn):
            with self.assertRaises(ValueError):
                with http_mod.response("http://127.0.0.1:8080", "/v1/tokenize", {"x": math.nan}, timeout=5):
                    pass
            with self.assertRaises(ValueError):
                http_mod.request("http://127.0.0.1:8080", "/health", timeout=5)

        class DeepConn(FakeConn):
            def __init__(self, *_args, **_kw):
                super().__init__()
                self.reply = FakeReply(b"[" * self.depth + b"]" * self.depth)

        for depth in (300, 12000):
            DeepConn.depth = depth
            with mock.patch("http.client.HTTPConnection", DeepConn), self.subTest(depth=depth):
                with self.assertRaisesRegex(ValueError, "deeply nested JSON"):
                    http_mod.request("http://127.0.0.1:8080", "/health", timeout=5)

    def test_loads_rejects_nesting_beyond_the_depth_bound(self):
        limit = http_mod._MAX_JSON_DEPTH
        for depth in (limit + 1, 300, 12000):
            for raw in ("[" * depth + "]" * depth, '{"a":' * depth + "0" + "}" * depth):
                for payload in (raw, raw.encode()):
                    with self.subTest(depth=depth, kind=type(payload).__name__, head=raw[:2]):
                        with self.assertRaisesRegex(ValueError, "deeply nested JSON"):
                            http_mod._loads(payload)

    def test_loads_accepts_nesting_up_to_the_bound(self):
        nested = []
        for _ in range(http_mod._MAX_JSON_DEPTH - 1):
            nested = [nested]
        self.assertEqual(http_mod._loads(json.dumps(nested)), nested)
        mixed = '{"a": [{"b": [1, {"c": [2, 3]}]}], "d": {"e": {}}, "f": []}'
        expected = {"a": [{"b": [1, {"c": [2, 3]}]}], "d": {"e": {}}, "f": []}
        self.assertEqual(http_mod._loads(mixed.encode()), expected)
        self.assertEqual(http_mod._loads(mixed.encode("utf-16")), http_mod._loads(mixed))

    def test_loads_skips_brackets_inside_strings_and_escapes(self):
        raw = '{"s": "' + "[" * 500 + '"}'
        self.assertEqual(http_mod._loads(raw), {"s": "[" * 500})
        value = {"q": '\\"' + "{[" * 300, "b": "\\", "n": [[["]]]}}"]]], "u": "\u00e9" + "[" * 200}
        self.assertEqual(http_mod._loads(json.dumps(value).encode()), value)
        self.assertEqual(http_mod._loads(json.dumps(value, ensure_ascii=False).encode()), value)
        limit = http_mod._MAX_JSON_DEPTH
        tail = '["\\\\", ' + "[" * limit + "]" * limit + "]"
        with self.assertRaisesRegex(ValueError, "deeply nested JSON"):
            http_mod._loads(tail)


if __name__ == "__main__":
    unittest.main()
