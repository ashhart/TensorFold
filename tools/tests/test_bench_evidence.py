"""Model-free regression tests for observed cache state and benchmark exactness evidence."""
import contextlib
import io
import http.server
import json
from pathlib import Path
import sys
import threading
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_cache
import bench_concurrent
import bench_openai
from bench_evidence import Evidence, token_equal


def usage(cached=0):
    return {"prompt_tokens": 8, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": cached}}


def observed(counts, runtime=None, complete=True):
    evidence = Evidence()
    evidence.add({"text": "A public fixture reply."})
    return evidence.finish(counts, runtime or {}, complete)


def response(counts=None, done=True, chunks=None, runtime=None):
    chunks = chunks if chunks is not None else [{"choices": [{"text": t}]} for t in ["H", "ell", "o", " world"]]
    chunks.append({"choices": [], "usage": counts,
                   "tensorfold": runtime or {"token_sha": "a" * 12, "token_sha256": "a" * 64}})
    return io.BytesIO(b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks)
                      + (b"data: [DONE]\n\n" if done else b""))


class UsageTests(unittest.TestCase):
    def test_cold_and_reuse_require_affirmative_evidence(self):
        self.assertEqual(Evidence().finish(usage(0), {}, True)["cache_state"], "cold")
        self.assertEqual(Evidence().finish(usage(7), {}, True)["cache_state"], "reused")
        for value in [None, {}, {"prompt_tokens": 8}, [], "invalid"]:
            with self.subTest(value=value):
                self.assertEqual(Evidence().finish(value, {}, True)["cache_state"], "unverified")

    def test_invalid_counts_cannot_be_coerced_to_cold(self):
        for field, values in [("prompt_tokens", [None, -1, True, "8", 8.0]),
                              ("cached_tokens", [None, -1, False, "0", 0.0, 9])]:
            for value in values:
                counts = usage()
                target = counts if field == "prompt_tokens" else counts["prompt_tokens_details"]
                target[field] = value
                self.assertEqual(Evidence().finish(counts, {}, True)["cache_state"], "unverified")
        self.assertEqual(Evidence().finish(usage(), {}, False)["cache_state"], "unverified")

    def test_missing_and_malformed_hashes_never_pass_exactness(self):
        row = observed(usage())
        self.assertIsNone(token_equal(row, row))
        for value in [None, True, "not-a-hash", "a" * 11]:
            self.assertIsNone(observed(usage(), {"token_sha": value})["token_sha"])
        a = observed(usage(), {"token_sha": "a" * 12, "token_sha256": "a" * 64})
        b = observed(usage(), {"token_sha": "b" * 12, "token_sha256": "b" * 64})
        self.assertTrue(token_equal(a, a))
        self.assertFalse(token_equal(a, b))
        self.assertIsNone(token_equal(a, {**a, "complete": False}))
        self.assertIsNone(token_equal(a, {**a, "error": "failure"}))

    def test_short_prefix_cannot_qualify_token_equality(self):
        legacy = observed(usage(), {"token_sha": "a" * 12})
        self.assertIsNone(token_equal(legacy, legacy))
        a = observed(usage(), {"token_sha": "a" * 12, "token_sha256": "a" * 64})
        b = observed(usage(), {"token_sha": "a" * 12, "token_sha256": "a" * 12 + "b" * 52})
        self.assertFalse(token_equal(a, b))
        bad = observed(usage(), {"token_sha": "b" * 12, "token_sha256": "a" * 64})
        self.assertIsNone(token_equal(a, bad))
        self.assertIsNone(bad["token_sha"])
        self.assertIsNone(bad["token_sha256"])
        conflict64 = observed(usage(), {"token_sha": "a" * 12 + "b" * 52, "token_sha256": "a" * 12 + "c" * 52})
        self.assertIsNone(conflict64["token_sha"])
        self.assertIsNone(conflict64["token_sha256"])
        self.assertIsNone(token_equal(a, conflict64))
        for value in [None, "a" * 63, "A" * 64, "z" * 64, True]:
            row = observed(usage(), {"token_sha256": value})
            self.assertIsNone(token_equal(row, row))

    def test_unicode_hashes_ignore_chunks_and_distinguish_reasoning(self):
        a, b, c = Evidence(), Evidence(), Evidence()
        a.add({"delta": {"content": "café 🚀", "reasoning_content": "reason"}})
        for piece in ["ca", "fé ", "🚀"]:
            b.add({"delta": {"content": piece}})
        b.add({"delta": {"reasoning_content": "reason"}})
        c.add({"delta": {"content": "reason", "reasoning_content": "café 🚀"}})
        self.assertEqual(a.finish(usage(), {}, True)["output_sha256"], b.finish(usage(), {}, True)["output_sha256"])
        self.assertNotEqual(a.finish(usage(), {}, True)["output_sha256"], c.finish(usage(), {}, True)["output_sha256"])
        self.assertIsNone(a.finish(usage(), {}, False)["output_sha256"])


class ClientTests(unittest.TestCase):
    item = {"name": "public-fixture", "kind": "completion", "prompt": "A public fixture."}

    def stream(self, module, **kwargs):
        with patch.object(module.urllib.request, "urlopen", return_value=response(**kwargs)):
            return module.stream("http://127.0.0.1:8080", "fixture", self.item, 4, 0, 1234)

    def test_both_clients_retain_actual_prompt_cache_and_output(self):
        for module in [bench_openai, bench_concurrent]:
            with self.subTest(module=module.__name__):
                row = self.stream(module, counts=usage(7))
                self.assertEqual(row["prompt_tokens"], 8)
                self.assertEqual(row["cached_tokens"], 7)
                self.assertEqual(row["cache_state"], "reused")
                self.assertEqual(row["token_sha"], "a" * 12)
                self.assertEqual(len(row["output_sha256"]), 64)

    def test_openai_stream_retains_distinct_native_prefill_evidence(self):
        runtime = {"token_sha": "a" * 12, "token_sha256": "a" * 64, "prefill_seconds": 1.25,
                   "time_to_first_token": 1.5, "prefill_widths": [6, 2]}
        row = self.stream(bench_openai, counts=usage(), runtime=runtime)
        self.assertEqual(row["prefill_seconds"], 1.25)
        self.assertEqual(row["time_to_first_token"], 1.5)
        self.assertEqual(row["prefill_widths"], [6, 2])
        self.assertNotEqual(row["ttft_s"], row["time_to_first_token"])

    def test_malformed_native_runtime_cannot_crash_or_supply_prefill_evidence(self):
        row = self.stream(bench_openai, counts=usage(), runtime="not-an-object")
        self.assertTrue(row["complete"])
        self.assertEqual(row["cache_state"], "cold")
        self.assertIsNone(row["token_sha"])
        self.assertIsNone(row["token_sha256"])
        for field in ["prefill_seconds", "time_to_first_token", "prefill_widths"]:
            self.assertIsNone(row[field])

    def test_missing_usage_and_empty_replies_are_unmeasured(self):
        for module in [bench_openai, bench_concurrent]:
            row = self.stream(module, counts=None, chunks=[])
            self.assertIsNone(row["prompt_tokens"])
            self.assertIsNone(row["cached_tokens"])
            self.assertIsNone(row["tokens"])
            self.assertIsNone(row["ttft_s"])
            self.assertIsNone(row["decode_tps"])
            self.assertEqual(row["cache_state"], "unverified")

    def test_truncated_stream_cannot_supply_rate_or_exactness(self):
        for module in [bench_openai, bench_concurrent]:
            row = self.stream(module, counts=usage(), done=False)
            self.assertFalse(row["complete"])
            self.assertIsNone(row["decode_tps"])
            self.assertIsNone(row["token_sha"])
            self.assertEqual(row["cache_state"], "unverified")

    def test_stream_errors_are_not_successful_empty_generations(self):
        row = self.stream(bench_concurrent, chunks=[{"error": {"message": "private.example"}}])
        self.assertEqual(row["error"], "RuntimeError")
        self.assertNotIn("private.example", json.dumps(row))
        self.assertFalse(row["complete"])

    def test_connection_error_details_cannot_leak_into_receipt(self):
        with patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=OSError("private.example")):
            row = bench_concurrent.stream("http://127.0.0.1:8080", "fixture", self.item, 4, 0, 1)
        self.assertEqual(row["error"], "OSError")
        self.assertNotIn("private.example", json.dumps(bench_cache.receipt(row, "first")))

    def test_concurrent_requests_retain_evidence_in_request_order(self):
        with patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=lambda *a, **k: response(usage(0))):
            rows = bench_concurrent.together("http://127.0.0.1:8080", "fixture", [(self.item, 1)] * 3, 4, 0)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(row["cache_state"] == "cold" for row in rows))
        self.assertTrue(all(token_equal(rows[0], row) for row in rows))

    def test_concurrent_cli_preserves_unverified_exactness_and_per_request_evidence(self):
        argv = ["bench_concurrent.py", "http://127.0.0.1:8080", "fixture", "--levels", "1", "--reps", "1",
                "--temperatures", "0", "--alone", "--serial"]
        with patch.object(sys, "argv", argv):
            with patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=lambda *a, **k: response(usage(), runtime={"other": 1})):
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    bench_concurrent.main()
        cells = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertTrue(all(cell["alone"]["equal"] == 0 and cell["alone"]["failed"] == 1 for cell in cells))
        self.assertTrue(all(cell["serial"]["equal"] == 0 and cell["serial"]["failed"] == 1 for cell in cells))

    def test_serial_evidence_counts_distinct_references_at_each_level(self):
        def reply(request, **kwargs):
            if request.data is None:
                return io.BytesIO(b'{"data":[]}')
            body = json.loads(request.data)
            second = body["seed"] == 1235
            plain = body.get("draft") is False
            digest = "b" if second and plain else "a"
            counters = {"accepted": int(second and not plain), "drafted": int(second and not plain)}
            chunks = [{"choices": [{"text": "reply"}], "speculative": counters}]
            return response(usage(3 if second and plain else 0), chunks=chunks, runtime={"token_sha256": digest * 64})

        argv = ["bench_concurrent.py", "http://localhost", "fixture", "--levels", "2,1", "--reps", "1",
                "--temperatures", "1,0", "--seed", "1234", "--serial"]
        with patch.object(sys, "argv", argv), patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=reply):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                bench_concurrent.main()
        cells = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len(cells), 8)
        for cell in cells:
            with self.subTest(prompt=cell["prompt"], streams=cell["streams"], temperature=cell["temperature"]):
                if cell["temperature"] and cell["streams"] == 2:
                    self.assertEqual(cell["cache_pairs"]["alone_vs_serial"], {"cold/cold": 1, "cold/reused": 1})
                    self.assertEqual(cell["serial"], {"equal": 1, "unequal": 1, "failed": 0,
                                                      "accepted": 1, "plain_drafted": 0})
                else:
                    self.assertEqual(cell["cache_pairs"]["alone_vs_serial"], {"cold/cold": 1})
                    self.assertEqual(cell["serial"], {"equal": 1, "unequal": 0, "failed": 0,
                                                      "accepted": 0, "plain_drafted": 0,
                                                      "vacuous": "the drafted runs accepted no draft"})

    def comparison_report(self, replies, *flags, reps=1):
        # One prompt, a discovery request and a warm-up before the references and measured streams.
        responses = [io.BytesIO(b'{"data":[]}'), response(usage()), *replies]
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            argv = ["bench_concurrent.py", "http://fixture.test", "fixture", "--levels", "2", "--reps", str(reps),
                    "--temperatures", "0", "--output", str(output), *flags]
            with (patch.object(sys, "argv", argv), patch.object(bench_concurrent, "PROMPTS", [self.item]),
                  patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=responses) as send,
                  contextlib.redirect_stdout(io.StringIO()) as out):
                bench_concurrent.main()
            self.assertEqual(send.call_count, len(responses))
            cell, = json.loads(output.read_text())["cells"]
        self.assertEqual(json.loads(out.getvalue()).get("cache_pairs"), cell.get("cache_pairs"))
        return cell

    def test_cache_pairs_keep_solo_reuse_separate_from_equal_tokens(self):
        replies = [response(usage(7)), response(usage(False))] + [response(usage()) for _ in range(4)]
        cell = self.comparison_report(replies, "--alone", "--serial", reps=2)
        self.assertEqual(cell["alone"]["equal"], 4)
        self.assertEqual(cell["serial"]["equal"], 1)
        self.assertEqual(cell["cache_pairs"], {"concurrent_vs_alone": {"cold/reused": 4},
                                               "alone_vs_serial": {"reused/unverified": 1}})
        for rep in cell["reps"]:
            for pair in rep["comparisons"]:
                for arm, cached, state in [("concurrent", 0, "cold"), ("alone", 7, "reused"),
                                           ("serial", None, "unverified")]:
                    row = pair[arm]
                    self.assertEqual((row["prompt_tokens"], row["cached_tokens"], row["cache_state"]),
                                     (8, cached, state))

    def test_truncated_solo_is_unverified_and_unrequested_serial_stays_absent(self):
        cell = self.comparison_report([response(usage(), done=False), response(usage()), response(usage())], "--alone")
        self.assertEqual(cell["cache_pairs"], {"concurrent_vs_alone": {"cold/unverified": 2}})
        self.assertEqual(cell["alone"]["failed"], 2)
        for pair in cell["reps"][0]["comparisons"]:
            self.assertEqual(pair["alone"]["cache_state"], "unverified")
            self.assertTrue(all(value is None for value in pair["serial"].values()))

    def test_no_cache_comparisons_without_references(self):
        cell = self.comparison_report([response(usage()), response(usage())])
        self.assertNotIn("cache_pairs", cell)
        self.assertNotIn("comparisons", cell["reps"][0])

    def test_concurrent_report_retains_full_pairs_and_real_http_intervals(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "report.json"
            argv = ["bench_concurrent.py", "http://127.0.0.1:8080", "fixture", "--levels", "2", "--reps", "1",
                    "--temperatures", "0", "--alone", "--serial", "--output", str(output)]
            with patch.object(sys, "argv", argv):
                with patch.object(bench_concurrent.urllib.request, "urlopen",
                                  side_effect=lambda *a, **k: response(usage())):
                    with contextlib.redirect_stdout(io.StringIO()):
                        bench_concurrent.main()
            report = json.loads(output.read_text())
        for cell in report["cells"]:
            rep = cell["reps"][0]
            self.assertEqual(cell["cache_pairs"], {"concurrent_vs_alone": {"cold/cold": 2},
                                                    "alone_vs_serial": {"cold/cold": 1}})
            self.assertEqual(len(rep["comparisons"]), 2)
            self.assertEqual(len(rep["client_intervals"]), 2)
            for pair in rep["comparisons"]:
                for key in ["concurrent", "alone", "serial"]:
                    self.assertEqual(pair[key]["token_sha256"], "a" * 64)
                    self.assertEqual(pair[key]["tokens"], 4)
                    self.assertEqual(len(pair[key]["output_sha256"]), 64)
            for interval in rep["client_intervals"]:
                self.assertLessEqual(interval["start"], interval["end"])

    def test_cli_missing_usage_and_empty_output_do_not_fabricate_timing(self):
        for module in [bench_concurrent, bench_openai]:
            argv = [module.__name__, "http://127.0.0.1:8080", "fixture", "--reps", "1", "--temperatures", "0"]
            if module is bench_concurrent:
                argv.extend(["--levels", "1"])
            with patch.object(sys, "argv", argv):
                with patch.object(module.urllib.request, "urlopen", side_effect=lambda *a, **k: response(None, chunks=[])):
                    with contextlib.redirect_stdout(io.StringIO()) as out:
                        module.main()
            cells = [json.loads(line) for line in out.getvalue().splitlines()]
            key = "ttft_s_max" if module is bench_concurrent else "ttft_s_median"
            self.assertTrue(all(cell[key] is None for cell in cells))


class QualificationTests(unittest.TestCase):
    def row(self, phase="first", cached=0):
        return bench_cache.receipt(observed(usage(cached)), phase)

    def test_claims_fail_closed_on_missing_evidence_and_wrong_token_count(self):
        row = self.row()
        self.assertTrue(bench_cache.qualify([row], 8, True))
        self.assertFalse(bench_cache.qualify([row], 9, True))
        self.assertFalse(bench_cache.qualify([{**row, "cache_state": "unverified"}], 8, True))
        self.assertFalse(bench_cache.qualify([self.row(cached=1)], 8, True))
        self.assertFalse(bench_cache.qualify([row, self.row("repeated")], require_reuse=True))
        self.assertTrue(bench_cache.qualify([row, self.row("repeated", 7)], require_reuse=True))
        self.assertFalse(bench_cache.qualify([{**row, "equal_first_output": False}]))
        self.assertFalse(bench_cache.qualify([{**row, "tokens": 0}]))

    def test_receipt_excludes_all_unlisted_input_and_output_fields(self):
        row = {**Evidence().finish(usage(), {}, True), "prompt": "private", "model": "private", "base": "private",
               "text": "private", "runtime": {"private": "private"}}
        self.assertNotIn("private", json.dumps(bench_cache.receipt(row, "first")))

    def test_cli_runs_first_repeated_and_concurrent_with_no_warmup(self):
        with patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=lambda *a, **k: response(usage(0))) as http:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = bench_cache.main(["http://127.0.0.1:8080", "private-alias", "--require-cold", "--repeats", "1"])
        report = json.loads(out.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(http.call_count, 4)
        self.assertEqual([r["phase"] for r in report["rows"]], ["first", "repeated", "concurrent", "concurrent"])
        self.assertNotIn("private-alias", out.getvalue())

    def test_cli_rejects_missing_cache_evidence_for_cold_claim(self):
        with patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=lambda *a, **k: response(None)):
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = bench_cache.main(["http://127.0.0.1:8080", "fixture", "--require-cold", "--repeats", "1"])
        self.assertEqual(code, 1)
        self.assertFalse(json.loads(out.getvalue())["qualified"])


class HTTPTests(unittest.TestCase):
    def test_real_http_first_repeated_and_concurrent_cache_evidence(self):
        seen = []
        lock = threading.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    cached = 0 if not seen else 8
                    seen.append(body)
                wire = response(usage(cached)).getvalue()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(wire)))
                self.end_headers()
                self.wfile.write(wire)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = bench_cache.main(["http://127.0.0.1:" + str(server.server_port), "fixture",
                                         "--repeats", "1", "--streams", "3", "--expected-prompt-tokens", "8",
                                         "--require-cold", "--require-reuse"])
            report = json.loads(out.getvalue())
            self.assertEqual(code, 0)
            self.assertEqual(len(seen), 5)
            self.assertTrue(all(body == seen[0] for body in seen))
            self.assertEqual(report["rows"][0]["cache_state"], "cold")
            self.assertTrue(all(row["cache_state"] == "reused" for row in report["rows"][1:]))
            self.assertTrue(all(row["equal_first_tokens"] for row in report["rows"][1:]))
            self.assertNotIn("127.0.0.1", out.getvalue())
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
