"""Paired trace runner tests use local HTTP fixtures and small dummy artifacts."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_paired
import bench_trace_compare


@contextmanager
def endpoint(arm, observations, *, failure=False, on_request=lambda: None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            observations.append((arm, self.path, request, self.headers.get("Authorization")))
            on_request()
            if failure:
                self.send_response(503)
                self.end_headers()
                self.wfile.write(b'{"error":"fixture-only failure text"}')
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            events = [
                {"choices": [{"delta": {"content": "fixed output"}, "finish_reason": "stop"}],
                 "tensorfold": {"token_sha256": "a" * 64}},
                {"usage": {"prompt_tokens": 4, "completion_tokens": 1,
                           "prompt_tokens_details": {"cached_tokens": 0}}},
            ]
            for event in events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            thread.join()


class PairedBenchmarkTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "manifest.json"
        self.output = self.root / "run"
        self.requests = []
        self.body = {"model": "fixture", "messages": [{"role": "user", "content": "hello"}],
                     "temperature": 0, "seed": 0}
        request = {"custom_id": "r0", "method": "POST", "url": "/v1/chat/completions", "body": self.body}
        self.manifest = {
            "schema": bench_paired.MANIFEST_SCHEMA,
            "workload": self.file("requests.jsonl", (json.dumps(request) + "\n").encode()),
            "identity": {"checkpoint": [self.file("weights.bin", b"weight shard")],
                         "tokenizer": self.file("tokens.json", b"tokenizer"),
                         "template": self.file("template.jinja", b"template"),
                         "precision": "fixture quant", "hardware": "fixture mac", "ranks": 1},
            "baseline": {"url": "http://127.0.0.1:1271",
                         "binary": self.file("baseline", b"baseline executable"), "flags": ["serve"]},
            "candidate": {"url": "http://127.0.0.1:1272",
                          "binary": self.file("candidate", b"candidate executable"), "flags": ["serve"]},
            "replay": {"pairs": 2, "arrivals_s": [0], "max_inflight": 1, "timeout_s": 2,
                       "max_response_bytes": 4096, "slo": {"ttft_ms": 1000, "tpot_ms": None, "e2e_ms": None}},
        }

    def file(self, name, data):
        (self.root / name).write_bytes(data)
        return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}

    def run_cli(self, *extra):
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return bench_paired.main([str(self.path), str(self.output), *extra])

    def receipt(self, name):
        return json.loads((self.output / name).read_bytes())

    def test_balanced_replay_and_compatible_receipts(self):
        with endpoint("baseline", self.requests) as baseline, endpoint("candidate", self.requests) as candidate:
            self.manifest["baseline"]["url"], self.manifest["candidate"]["url"] = baseline, candidate
            with patch.dict("os.environ", {"TF_PAIRED_FIXTURE_KEY": "private-fixture-credential"}):
                self.assertEqual(self.run_cli("--api-key-env", "TF_PAIRED_FIXTURE_KEY"), 0)
                self.assertEqual(self.run_cli("--api-key-env", "TF_PAIRED_FIXTURE_KEY"), 2)
        self.assertEqual([arm for arm, *_ in self.requests], ["baseline", "candidate", "candidate", "baseline"])
        wanted = self.body | {"stream": True, "stream_options": {"include_usage": True}}
        self.assertTrue(all(path == "/v1/chat/completions" and body == wanted
                            and header == "Bearer private-fixture-credential"
                            for _, path, body, header in self.requests))
        report = self.receipt("paired.json")
        self.assertEqual(report["runner_sha256"], hashlib.sha256(Path(bench_paired.__file__).read_bytes()).hexdigest())
        self.assertNotEqual(report["arms"]["baseline"]["binary_sha256"], report["arms"]["candidate"]["binary_sha256"])
        self.assertEqual({run["state"] for run in report["runs"]}, {"complete"})
        for run in report["runs"]:
            receipt = self.receipt(run["receipt"])
            bench_trace_compare.verify(receipt)
            self.assertEqual(run["receipt_sha256"], bench_paired.digest(receipt))
            self.assertEqual(receipt["workload_sha256"], report["workload_sha256"])
            self.assertEqual(receipt["rows"][0]["token_sha256"], "a" * 64)
            self.assertEqual(receipt["rows"][0]["cache_state"], "cold")
        for file in self.output.iterdir():
            self.assertNotIn("private-fixture-credential", file.read_text())

    def test_failed_arms_retain_rows_and_finish_all_pairs(self):
        with endpoint("baseline", self.requests) as baseline, endpoint(
            "candidate", self.requests, failure=True
        ) as candidate:
            self.manifest["baseline"]["url"], self.manifest["candidate"]["url"] = baseline, candidate
            self.assertEqual(self.run_cli(), 1)
        runs = self.receipt("paired.json")["runs"]
        self.assertEqual([run["state"] for run in runs], ["complete", "failed", "failed", "complete"])
        for run in runs[1:3]:
            receipt = self.receipt(run["receipt"])
            bench_trace_compare.verify(receipt)
            self.assertEqual(receipt["rows"][0]["error"], "http_503")
            self.assertNotIn("fixture-only failure text", json.dumps(receipt))

    def test_mismatch_rejected_before_first_request(self):
        with endpoint("baseline", self.requests) as baseline:
            self.manifest["baseline"]["url"] = baseline
            for section, key in (("workload", "sha256"), ("candidate", "binary"), ("replay", "pairs"),
                                 ("candidate", "url")):
                with self.subTest(section=section, key=key):
                    original = self.manifest[section][key]
                    replacements = {"sha256": "0" * 64, "binary": {"path": "candidate", "sha256": "0" * 64},
                                    "pairs": 3, "url": "http://192.0.2.1:9000"}
                    self.manifest[section][key] = replacements[key]
                    self.assertEqual(self.run_cli(), 2)
                    self.assertFalse(self.output.exists())
                    self.manifest[section][key] = original
        self.assertEqual(self.requests, [])

    def test_mid_run_artifact_change_retains_observation_but_fails(self):
        def mutate():
            (self.root / "baseline").write_bytes(b"replaced executable")

        with endpoint("baseline", self.requests, on_request=mutate) as baseline:
            self.manifest["baseline"]["url"] = baseline
            self.assertEqual(self.run_cli(), 1)
        report = self.receipt("paired.json")
        self.assertEqual({run["state"] for run in report["runs"]}, {"failed"})
        rejected = self.receipt("01-baseline.json")
        self.assertEqual(rejected["rows"][0]["token_sha256"], "a" * 64)
        with self.assertRaisesRegex(ValueError, "unknown trace schema"):
            bench_trace_compare.verify(rejected)
        self.assertEqual(len(self.requests), 1)


if __name__ == "__main__":
    unittest.main()
