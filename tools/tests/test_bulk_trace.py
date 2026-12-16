"""Failure-oriented tests for bounded bulk execution, durable resume and open-loop load accounting."""
import concurrent.futures
import contextlib
import copy
import http.server
import json
import os
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_trace_compare as comparison
import bench_trace_run as trace_run
import bench_trace_slo as slo
import bulk_json
from bulk_http import Client, resolve
from bulk_openai import main, run
from bulk_store import Ledger, Plan


def item(index=0, **body):
    return {"custom_id": f"r{index}", "method": "POST", "url": "/v1/chat/completions",
            "body": {"model": "fixture", "messages": [{"role": "user", "content": "test"}], **body}}


@contextlib.contextmanager
def server(handler):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            try:
                handler(self)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *_):
            pass

    host = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=host.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{host.server_port}"
    finally:
        host.shutdown()
        host.server_close()
        thread.join()


def reply(handler, body, status=200, **headers):
    raw = bulk_json.dumps(body)
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(raw)))
    for name, value in headers.items():
        handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(raw)


class Workspace(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.source, self.output = self.directory / "input.jsonl", self.directory / "output.jsonl"
        self.write([item()])

    def tearDown(self):
        self.temp.cleanup()

    def write(self, items):
        self.source.write_bytes(b"".join(bulk_json.dumps(row) + b"\n" for row in items))

    def plan(self):
        result = Plan(self.source, self.directory)
        self.addCleanup(result.close)
        return result

    def ledger(self, plan, **kwargs):
        result = Ledger(self.output, plan, "http://127.0.0.1:1", kwargs.pop("key", None), 2048, **kwargs)
        self.addCleanup(result.close)
        return result


class InputTests(Workspace):
    def test_strict_json(self):
        for raw in (b'{"x":1,"x":2}', b'{"nested":{"x":1,"x":2}}', b'{"x":NaN}',
                    b'{"x":1e999}', b'{"x":"\\ud800"}', b'\xef\xbb\xbf{}', b'"\xff"'):
            with self.subTest(raw=raw), self.assertRaises((ValueError, UnicodeError)):
                bulk_json.loads(raw)

    def test_depth_bound(self):
        with self.assertRaises(ValueError):
            bulk_json.loads("[" * 66 + "0" + "]" * 66)

    def test_urls_and_row_paths(self):
        self.assertEqual(bulk_json.origin("HTTP://LOCALHOST:80/v1/"), "http://localhost")
        self.assertEqual(bulk_json.origin("http://[::1]:8011"), "http://[::1]:8011")
        for url in ("http://user:pass@localhost", "file:///x", "http://localhost:0", "http://localhost/v1/x",
                    "http://localhost?x", "http://localhost#x", "http://local%68ost"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                bulk_json.origin(url)
        for path in ("https://remote.invalid", "/v1/../secret", "/v1/responses/123/cancel", "/v1/chat/completions?q"):
            row = item()
            row["url"] = path
            with self.assertRaises(ValueError):
                bulk_json.entry(row)

    def test_duplicate_late_input_never_executes(self):
        self.write([item(0), item(1), item(0)])
        with patch("bulk_openai.Client") as client:
            self.assertEqual(main(["http://localhost:9", str(self.source), str(self.output)]), 2)
            client.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_invalid_late_input_never_executes(self):
        with self.source.open("ab") as f:
            f.write(b'{"broken":')
        with patch("bulk_openai.Client") as client:
            self.assertEqual(main(["http://localhost:9", str(self.source), str(self.output)]), 2)
            client.assert_not_called()

    def test_stream_and_background_are_strict(self):
        for key in ("stream", "background"):
            for value in (True, 0, "false", []):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    bulk_json.entry(item(**{key: value}))

    def test_bounds(self):
        with patch("bulk_store.MAX_LINE", 4), self.assertRaises(ValueError):
            self.plan()
        with patch("bulk_store.MAX_ROWS", 0), self.assertRaises(ValueError):
            self.plan()


class ResumeTests(Workspace):
    def commit(self, ledger):
        ledger.append(0, {"status_code": 200, "body": {"text": "ok"}, "request_id": None}, None, 0.1)
        ledger.close()

    def test_resume_exact_prefix(self):
        self.write([item(0), item(1)])
        plan = self.plan()
        self.commit(self.ledger(plan))
        ledger = self.ledger(plan, resume=True)
        self.assertEqual(ledger.count, 1)

    def test_tamper_refused(self):
        plan = self.plan()
        self.commit(self.ledger(plan))
        raw = self.output.read_bytes().replace(b'"ok"', b'"tampered"')
        self.output.write_bytes(raw)
        with self.assertRaises(ValueError):
            self.ledger(plan, resume=True)

    def test_input_and_credential_changes_refused(self):
        plan = self.plan()
        self.commit(self.ledger(plan, key="fixture-credential"))
        with self.assertRaises(ValueError):
            self.ledger(plan, resume=True, key="different-credential")
        self.source.write_bytes(self.source.read_bytes().replace(b'"test"', b'"changed"'))
        with self.assertRaises(ValueError):
            self.ledger(self.plan(), resume=True, key="fixture-credential")

    def test_tail_needs_explicit_repair(self):
        plan = self.plan()
        self.commit(self.ledger(plan))
        good = self.output.read_bytes()
        self.output.write_bytes(good + b'{"torn"')
        with self.assertRaises(ValueError):
            self.ledger(plan, resume=True)
        ledger = self.ledger(plan, resume=True, repair_tail=True)
        self.assertEqual(ledger.count, 1)
        self.assertEqual(self.output.read_bytes(), good)

    def test_output_alias_and_duplicate_writer_refused(self):
        plan = self.plan()
        os.link(self.source, self.output)
        with self.assertRaises(ValueError):
            self.ledger(plan, resume=True)
        self.output.unlink()
        first = self.ledger(plan)
        with self.assertRaises(OSError):
            self.ledger(plan, resume=True)
        first.close()

    def test_failed_records_are_committed(self):
        plan = self.plan()
        ledger = self.ledger(plan)
        ledger.append(0, None, {"code": "TimeoutError", "message": "failed"}, 0.1)
        ledger.close()
        resumed = self.ledger(plan, resume=True)
        self.assertEqual((resumed.count, resumed.failed), (1, 1))

    def test_short_secret_does_not_rename_protocol(self):
        plan = self.plan()
        ledger = self.ledger(plan, key="e")
        ledger.append(0, {"status_code": 200, "body": {"secret": "e"}}, None, 0.1)
        ledger.close()
        record = json.loads(self.output.read_text())
        self.assertIn("_tensorfold", record)
        self.assertIn("response", record)
        self.assertEqual(len(record["_sha256"]), 64)
        self.assertEqual(self.ledger(plan, resume=True, key="e").count, 1)

    def test_redacted_api_error_is_failure_on_fresh_run_and_resume(self):
        args = ["http://127.0.0.1:1", str(self.source), str(self.output)]
        response = {"status_code": 200, "body": {"error": {"code": "bad"}}, "request_id": None}
        with patch("bulk_openai.read_api_key", return_value="e"), patch("bulk_openai.Client") as client:
            client.return_value.post.return_value = response
            self.assertEqual(main(args), 1)
            record = json.loads(self.output.read_text())
            self.assertIs(record["_failed"], True)
            self.assertNotIn("error", record["response"]["body"])
            client.reset_mock()
            self.assertEqual(main(args + ["--resume"]), 1)
            client.assert_not_called()

    def test_redaction_collisions_retain_keys_on_fresh_run_and_resume(self):
        args = ["http://127.0.0.1:1", str(self.source), str(self.output)]
        body = {"e": 1, "[REDACTED]": 2, "[REDACTED]#2": 3}
        response = {"status_code": 200, "body": body, "request_id": None}
        with patch("bulk_openai.read_api_key", return_value="e"), patch("bulk_openai.Client") as client:
            client.return_value.post.return_value = response
            self.assertEqual(main(args), 0)
            returned = json.loads(self.output.read_text())["response"]["body"]
            self.assertEqual(len(returned), len(body))
            self.assertEqual(sorted(returned.values()), [1, 2, 3])
            self.assertNotIn("e", returned)
            client.reset_mock()
            self.assertEqual(main(args + ["--resume"]), 0)
            client.assert_not_called()

    def test_null_error_field_in_http_200_responses_body_is_not_failure(self):
        self.write([{"custom_id": "resp-0", "method": "POST", "url": "/v1/responses",
                     "body": {"model": "fixture", "input": "hello"}}])
        args = ["http://127.0.0.1:1", str(self.source), str(self.output)]
        body = {"id": "resp_1", "object": "response", "status": "completed", "error": None, "output": []}
        response = {"status_code": 200, "body": body, "request_id": "req-1"}
        self.assertFalse(Ledger.failure({"response": response, "error": None}))
        with patch("bulk_openai.Client") as client:
            client.return_value.post.return_value = response
            self.assertEqual(main(args), 0)
            record = json.loads(self.output.read_text())
            self.assertIs(record["_failed"], False)
            client.reset_mock()
            self.assertEqual(main(args + ["--resume"]), 0)
            client.assert_not_called()


class TransportTests(Workspace):
    def test_ordered_results_and_bounded_concurrency(self):
        self.write([item(i, delay=0.04 if i == 0 else 0) for i in range(7)])
        plan = self.plan()
        ledger = self.ledger(plan)
        lock, live, peak = threading.Lock(), 0, 0

        def handler(h):
            nonlocal live, peak
            with lock:
                live += 1
                peak = max(peak, live)
            body = json.loads(h.body)
            time.sleep(body["delay"])
            reply(h, {"text": "done"})
            with lock:
                live -= 1

        with server(handler) as url:
            client = Client(url, timeout=2)
            run(plan, ledger, client, 2)
            client.cancel()
        records = [json.loads(line) for line in self.output.read_text().splitlines()]
        self.assertEqual([r["custom_id"] for r in records], [f"r{i}" for i in range(7)])
        self.assertLessEqual(peak, 2)

    def test_redirect_never_followed(self):
        calls = []

        def handler(h):
            calls.append(h.path)
            reply(h, {}, 302, Location="http://127.0.0.1:1/secret")

        with server(handler) as url:
            result = Client(url).post("/v1/completions", {"model": "fixture"})
        self.assertEqual(result["status_code"], 302)
        self.assertEqual(calls, ["/v1/completions"])

    def test_response_and_strict_json_bounds(self):
        with server(lambda h: reply(h, {"text": "x" * 3000})) as url:
            with self.assertRaises(ValueError):
                Client(url, max_bytes=1024).post("/v1/completions", {})

    def test_valid_json_in_truncated_http_body_is_a_failure(self):
        def handler(h):
            h.send_response(200)
            h.send_header("Content-Length", "52")
            h.end_headers()
            h.wfile.write(b"{}")

        with server(handler) as url:
            with self.assertRaises(Exception):
                Client(url, timeout=1).post("/v1/completions", {})

    def test_cancel_closes_http10_body(self):
        ready, finish = threading.Event(), threading.Event()

        def handler(h):
            h.send_response(200)
            h.send_header("Content-Length", "100")
            h.end_headers()
            h.wfile.write(b"{")
            h.wfile.flush()
            ready.set()
            finish.wait(2)

        with server(handler) as url:
            client = Client(url, timeout=3)
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                future = pool.submit(client.post, "/v1/completions", {})
                self.assertTrue(ready.wait(1))
                client.cancel()
                try:
                    with self.assertRaises(Exception):
                        future.result(timeout=0.7)
                finally:
                    finish.set()

    def test_deadline_bounds_dribbling_body(self):
        def handler(h):
            h.send_response(200)
            h.send_header("Content-Length", "1000")
            h.end_headers()
            for _ in range(15):
                h.wfile.write(b" ")
                h.wfile.flush()
                time.sleep(0.03)

        with server(handler) as url:
            start = time.perf_counter()
            with self.assertRaises(Exception):
                Client(url, timeout=0.08).post("/v1/completions", {})
            self.assertLess(time.perf_counter() - start, 0.5)

    def test_dns_has_deadline(self):
        event = threading.Event()
        try:
            with patch("bulk_http.socket.getaddrinfo", side_effect=lambda *_a, **_k: event.wait(1)):
                with self.assertRaises(TimeoutError):
                    resolve("fixture.invalid", 80, 0.02)
        finally:
            event.set()

    def test_cancel_during_tls_handshake(self):
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        ready, finish = threading.Event(), threading.Event()

        def accept():
            connection, _ = listener.accept()
            with connection:
                connection.recv(4096)
                ready.set()
                finish.wait(2)

        thread = threading.Thread(target=accept, daemon=True)
        thread.start()
        try:
            client = Client(f"https://127.0.0.1:{listener.getsockname()[1]}", timeout=3)
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                future = pool.submit(client.post, "/v1/completions", {})
                self.assertTrue(ready.wait(1))
                client.cancel()
                try:
                    with self.assertRaises(Exception):
                        future.result(timeout=0.7)
                finally:
                    finish.set()
        finally:
            finish.set()
            listener.close()
            thread.join(2)


class TraceTests(Workspace):
    def test_schedules_are_reproducible_and_bounded(self):
        self.assertEqual(slo.schedule(3, rate=2), [0, 0.5, 1])
        self.assertEqual(slo.schedule(8, "poisson", seed=5), slo.schedule(8, "poisson", seed=5))
        self.assertNotEqual(slo.schedule(8, "poisson", seed=5), slo.schedule(8, "poisson", seed=6))
        for offsets in ([0, -1], [1, 0], [0, float("nan")], [0, 86401], [False, 1]):
            with self.assertRaises(ValueError):
                slo.schedule(2, "explicit", explicit=offsets)

    def test_joint_slo_keeps_failures_in_denominator(self):
        good = {"complete": True, "error": None, "completion": "finished", "tokens": 4,
                "ttft_ms": 20, "tpot_ms": 5, "e2e_ms": 40}
        bad = {**good, "ttft_ms": 80}
        missing = {**good, "tokens": None}
        summary = slo.summarize([good, bad, missing, {"error": "client_overload"}], 2,
                                slo.thresholds(50, 10, 100))
        self.assertEqual(summary["slo_fraction"], 0.25)
        self.assertEqual(summary["request_goodput_per_s"], 0.5)
        self.assertEqual(summary["token_goodput_per_s"], 2)
        self.assertEqual(summary["failed_or_unverified"], 2)
        self.assertIsNone(slo.summarize([good], 2, slo.thresholds(50), True)["request_goodput_per_s"])

    def test_overload_not_hidden_in_executor_queue(self):
        self.write([item(i) for i in range(8)])
        plan = self.plan()

        def slow(*args):
            time.sleep(0.08)
            return trace_run.failed(args[1], args[3], "fixture")

        class Stub:
            def cancel(self):
                pass

        with patch("bench_trace_run.request", side_effect=slow):
            rows, elapsed, interrupted = trace_run.run(Stub(), plan, [0.0] * 8, 2)
        self.assertEqual(sum(r["error"] == "client_overload" for r in rows), 6)
        self.assertGreaterEqual(elapsed, 0.07)
        self.assertFalse(interrupted)

    def test_sse_stream_and_incomplete_stream(self):
        for done in (True, False):
            def handler(h):
                h.send_response(200)
                h.send_header("Content-Type", "text/event-stream")
                h.end_headers()
                for chunk in ({"choices": [{"index": 0, "delta": {"content": "one"}}]},
                              {"choices": [{"index": 0, "delta": {"content": "two"}, "finish_reason": "stop"}]},
                              {"usage": {"completion_tokens": 2}, "choices": []}):
                    h.wfile.write(b"data: " + bulk_json.dumps(chunk) + b"\n\n")
                    h.wfile.flush()
                    time.sleep(0.005)
                if done:
                    h.wfile.write(b"data: [DONE]\n\n")

            with server(handler) as url:
                client = Client(url, timeout=1)
                row = trace_run.request(client, 0, item(), 0, time.perf_counter())
            self.assertEqual(row["complete"], done)
            self.assertEqual(slo.passes(row, slo.thresholds(1000, 1000, 1000)), done)

    def test_comparison_refuses_drift_and_unverified_hashes(self):
        row = {"index": 0, "arrival_s": 0.0, "complete": True, "error": None, "completion": "finished",
               "tokens": 2, "ttft_ms": 1, "tpot_ms": 1, "e2e_ms": 4, "token_sha256": "a" * 64}
        config = {"slo": slo.thresholds(100), "client_sha256": "b" * 64}
        before = {"schema": "tensorfold.trace.v1", "identity": {k: "fixture" for k in slo.IDENTITY_FIELDS},
                  "input_sha256": "a" * 64, "arrivals_s": [0.0], "rows": [row], "config": config,
                  "workload_sha256": slo.workload_key("a" * 64, [0.0], config),
                  "summary": slo.summarize([row], 1, config["slo"])}
        before["identity"]["ranks"] = 1
        self.assertTrue(comparison.compare(before, copy.deepcopy(before), True)["all_tokens_equal"])
        after = copy.deepcopy(before)
        after["identity"]["precision"] = "different"
        with self.assertRaises(ValueError):
            comparison.compare(before, after)
        after = copy.deepcopy(before)
        after["summary"]["request_goodput_per_s"] = 10000
        with self.assertRaises(ValueError):
            comparison.compare(before, after)
        after = copy.deepcopy(before)
        after["rows"][0].pop("token_sha256")
        with self.assertRaises(ValueError):
            comparison.compare(before, after, True)

    def test_cancelled_or_malformed_success_stream_is_not_slo_success(self):
        for ending in ("deadline", "error", "content_filter", {"unexpected": "object"}):
            def handler(h):
                h.send_response(200)
                h.send_header("Content-Type", "text/event-stream")
                h.end_headers()
                chunk = {"choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": ending}],
                         "usage": {"completion_tokens": 1}}
                h.wfile.write(b"data: " + bulk_json.dumps(chunk) + b"\n\ndata: [DONE]\n\n")

            with server(handler) as url:
                row = trace_run.request(Client(url, timeout=1), 0, item(), 0, time.perf_counter())
            self.assertFalse(slo.passes(row, slo.thresholds(1000)))

    def test_duplicate_choice_indices_cannot_qualify(self):
        def handler(h):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            choice = {"index": 0, "delta": {"content": "piece"}, "finish_reason": "stop"}
            chunk = {"choices": [choice, choice], "usage": {"completion_tokens": 2}}
            h.wfile.write(b"data: " + bulk_json.dumps(chunk) + b"\n\ndata: [DONE]\n\n")

        with server(handler) as url:
            row = trace_run.request(Client(url, timeout=1), 0, item(), 0, time.perf_counter())
        self.assertFalse(slo.passes(row, slo.thresholds(1000)))


if __name__ == "__main__":
    unittest.main()
