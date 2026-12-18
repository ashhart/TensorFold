"""Regression guards for bench_trace_run SSE and HTTP error depth, timing jitter, and schedule bounds."""
import contextlib
import http.server
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_trace_run as trace_run
import bulk_http
import bulk_json


@contextlib.contextmanager
def _http_server(handler):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            handler(self)

        def log_message(self, *_):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def _sample_item():
    return {
        "custom_id": "r0",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "fixture", "messages": [{"role": "user", "content": "hi"}]},
    }


class _Resp:
    def __init__(self, content_type="text/event-stream"):
        self._ct = content_type

    def getheader(self, name, default=""):
        return self._ct if name.lower() == "content-type" else default


class _Client:
    def __init__(self, *, nonstream=None, lines=(), content_type="text/event-stream"):
        self.key = None
        self.stopped = None
        self._nonstream = nonstream
        self._lines = lines
        self._ct = content_type

    def post(self, _url, _body, consume):
        if self._nonstream is not None:
            return self._nonstream
        return consume(_Resp(self._ct), self._lines)

    def cancel(self):
        pass


class _Plan:
    def __init__(self, items):
        self._items = items
        self.count = len(items)

    def row(self, index):
        return index, self._items[index]


class BenchTraceRunHardeningTests(unittest.TestCase):
    def test_sse_decode_enforces_preparse_depth_and_allows_bracket_strings(self):
        deep_chunk = b'data: {"choices":[],"x":' + b"[" * 65 + b"0" + b"]" * 65 + b"}\n"
        with mock.patch.object(trace_run, "loads", side_effect=AssertionError("loads must not run on deep SSE")):
            row = trace_run.request(_Client(lines=[deep_chunk, b"data: [DONE]\n"]), 0, _sample_item(), 0.0, 0.0)
        self.assertFalse(row["complete"])
        self.assertEqual(row["error"], "ValueError")

        brackets = "[" * 200 + '"]' * 200
        ok_lines = [
            b"data: " + bulk_json.dumps(
                {"choices": [{"index": 0, "delta": {"content": brackets}, "finish_reason": "stop"}]}
            ) + b"\n",
            b"data: " + bulk_json.dumps({"choices": [], "usage": {"completion_tokens": 1}}) + b"\n",
            b"data: [DONE]\n",
        ]
        row_ok = trace_run.request(_Client(lines=ok_lines), 0, _sample_item(), 0.0, 0.0)
        self.assertTrue(row_ok["complete"])
        self.assertIsNone(row_ok["error"])

    def test_tpot_ms_rejects_booleans_and_huge_int_overflow_and_early_dispatch_clamps_latencies(self):
        self.assertIsNone(trace_run._tpot_ms(False, True, 2))
        self.assertIsNone(trace_run._tpot_ms(0, 10**400, 2))
        self.assertIsNone(trace_run._tpot_ms(10**400, 10**400 + 1, 2))

        lines = [
            b"data: " + bulk_json.dumps(
                {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}
            ) + b"\n",
            b"data: " + bulk_json.dumps({"choices": [], "usage": {"completion_tokens": 1}}) + b"\n",
            b"data: [DONE]\n",
        ]
        # Simulate wakeup 0.2ms before scheduled arrival=1.0s with fast 0.05ms first token.
        with mock.patch.object(trace_run.time, "perf_counter", side_effect=[0.9998, 0.99985, 0.9999, 0.9999]):
            row = trace_run.request(_Client(lines=lines), 0, _sample_item(), 1.0, 0.0)
        self.assertTrue(row["complete"])
        self.assertGreaterEqual(row["ttft_ms"], 0.0)
        self.assertGreaterEqual(row["e2e_ms"], 0.0)

        none_ct_row = trace_run.request(_Client(lines=lines, content_type=None), 0, _sample_item(), 0.0, 0.0)
        self.assertFalse(none_ct_row["complete"])
        self.assertEqual(none_ct_row["error"], "ValueError")

    def test_validate_request_and_run_reject_malformed_plans_items_and_offsets(self):
        for bad_plan in (_Plan([]), _Plan(["not-a-dict"]), _Plan([{"url": "/v1/chat/completions", "body": "bad"}])):
            with self.subTest(plan=bad_plan._items), self.assertRaises(ValueError):
                trace_run.validate(bad_plan)

        for bad_args in (
            (-1, _sample_item(), 0.0, 0.0),
            (True, _sample_item(), 0.0, 0.0),
            (0, _sample_item(), float("nan"), 0.0),
            (0, _sample_item(), 10**400, 0.0),
            (0, "bad", 0.0, 0.0),
        ):
            with self.subTest(bad_args=bad_args), self.assertRaises(ValueError):
                trace_run.request(_Client(), *bad_args)

        plan = _Plan([_sample_item(), _sample_item()])
        for bad_offsets in ([], [0.0], [0.0, -1.0], [1.0, 0.5], [0.0, True], [0.0, float("inf")], [0.0, 10**400]):
            with self.subTest(offsets=bad_offsets), self.assertRaises(ValueError):
                trace_run.run(_Client(), plan, bad_offsets, 1)

    def test_concrete_http_error_json_enforces_preparse_depth_and_allows_bracket_strings(self):
        deep_body = b'{"error":' + b"[" * 65 + b"0" + b"]" * 65 + b"}"

        def send_deep(handler):
            handler.send_response(503)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(deep_body)))
            handler.end_headers()
            handler.wfile.write(deep_body)

        try:
            with _http_server(send_deep) as url:
                client = bulk_http.Client(url, timeout=2)
                with mock.patch.object(json, "loads", side_effect=AssertionError("json.loads must not run")):
                    row = trace_run.request(client, 0, _sample_item(), 0.0, 0.0)
        except PermissionError:
            self.skipTest("loopback socket creation denied by host")
        self.assertFalse(row["complete"])
        self.assertEqual(row["error"], "ValueError")

        brackets = "[" * 200 + '"]' * 200
        ok_body = json.dumps({"error": {"message": brackets}}).encode("utf-8")

        def send_ok(handler):
            handler.send_response(503)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(ok_body)))
            handler.end_headers()
            handler.wfile.write(ok_body)

        with _http_server(send_ok) as url:
            row_ok = trace_run.request(bulk_http.Client(url, timeout=2), 0, _sample_item(), 0.0, 0.0)
        self.assertFalse(row_ok["complete"])
        self.assertEqual(row_ok["error"], "http_503")

        oversized = b'{"error":"' + b"a" * 2048 + b'"}'

        def send_large(handler):
            handler.send_response(503)
            handler.send_header("Content-Type", "application/json")
            handler.send_header("Content-Length", str(len(oversized)))
            handler.end_headers()
            handler.wfile.write(oversized)

        with _http_server(send_large) as url:
            row_big = trace_run.request(bulk_http.Client(url, timeout=2, max_bytes=1024), 0, _sample_item(), 0.0, 0.0)
        self.assertFalse(row_big["complete"])
        self.assertEqual(row_big["error"], "ValueError")


if __name__ == "__main__":
    unittest.main()
