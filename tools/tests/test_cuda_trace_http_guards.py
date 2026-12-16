"""Focused endpoint, timeout and JSON guard tests for tools/cuda_trace_http.py."""
import io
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
                self.reply = FakeReply(b"[" * 12000 + b"]" * 12000)

        with mock.patch("http.client.HTTPConnection", DeepConn):
            with self.assertRaises(ValueError):
                http_mod.request("http://127.0.0.1:8080", "/health", timeout=5)


if __name__ == "__main__":
    unittest.main()
