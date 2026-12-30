"""Regression tests for tools/bench_trace_compare.py strict types and overflow guards."""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_trace_compare as btc
import bench_trace_run as trace_run
import bench_trace_slo as slo


def make_receipt(*, arrival_s=0.0, elapsed_s=1.0, row_extra=None):
    row = {
        "index": 0,
        "arrival_s": arrival_s,
        "complete": True,
        "error": None,
        "completion": "finished",
        "tokens": 4,
        "token_sha256": "c" * 64,
        "ttft_ms": 10.0,
        "tpot_ms": 2.0,
        "e2e_ms": 20.0,
        "dispatch_lag_ms": 0.5,
    }
    if row_extra:
        row.update(row_extra)
    config = {"slo": slo.thresholds(e2e=100), "client_sha256": "b" * 64}
    summary = slo.summarize([row], elapsed_s, config["slo"], False)
    return {
        "schema": "tensorfold.trace.v1",
        "identity": {**{k: "fixture" for k in slo.IDENTITY_FIELDS[:-1]}, "ranks": 1},
        "input_sha256": "a" * 64,
        "arrivals_s": [arrival_s],
        "rows": [row],
        "config": config,
        "workload_sha256": slo.workload_key("a" * 64, [arrival_s], config),
        "summary": summary,
    }


class BenchTraceCompareGuardTests(unittest.TestCase):
    def test_valid_receipts_and_str_path_read(self):
        receipt = make_receipt()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.json"
            path.write_text(json.dumps(receipt), encoding="utf-8")
            loaded = btc.read(str(path))
        self.assertEqual(loaded["workload_sha256"], receipt["workload_sha256"])
        result = btc.compare(loaded, copy.deepcopy(loaded), require_tokens=True)
        self.assertTrue(result["all_tokens_equal"])
        self.assertEqual(result["metrics"]["slo_fraction"]["ratio"], 1.0)

    def test_matching_receipts_refuse_first_output_or_completion_before_dispatch(self):
        for metric in ("ttft_ms", "e2e_ms"):
            with self.subTest(metric=metric):
                receipt = make_receipt(row_extra={metric: math.nextafter(0.5, 0.0)})
                self.assertEqual(receipt["summary"]["slo_passed"], 1)
                with self.assertRaisesRegex(ValueError, "precedes dispatch"):
                    btc.compare(receipt, receipt, require_tokens=True)

    def test_writer_allows_early_dispatch_and_tied_events(self):
        client, response = mock.Mock(key=None, stopped=None), mock.Mock()
        response.getheader.return_value = "text/event-stream"
        lines = [b'data: {"choices":[{"text":"x","finish_reason":"stop"}],"usage":{"completion_tokens":1}}',
                 b"data: [DONE]"]
        client.post.side_effect = lambda path, body, consume: consume(response, lines)
        item = {"url": "/v1/completions", "body": {"prompt": "x"}}
        for clocks, expected in (([4.875, 4.90625, 4.9375, 5.0], (0.0, 62.5, 0.0)),
                                 ([5.0625] * 4, (62.5, 62.5, 62.5))):
            with self.subTest(clocks=clocks), mock.patch.object(trace_run.time, "perf_counter", side_effect=clocks):
                row = trace_run.request(client, 0, item, arrival=1.0, started=4.0)
                self.assertEqual(tuple(row[k] for k in ("dispatch_lag_ms", "ttft_ms", "e2e_ms")), expected)
                btc.verify(make_receipt(arrival_s=1.0, elapsed_s=2.0, row_extra=row))

    def test_interrupted_receipt_keeps_undispatched_rows_without_timings(self):
        receipt = make_receipt()
        receipt["rows"] = [trace_run.failed(0, 0.0, "not_dispatched")]
        receipt["summary"] = slo.summarize(receipt["rows"], 1.0, receipt["config"]["slo"], interrupted=True)
        btc.verify(receipt)
        with self.assertRaisesRegex(ValueError, "interrupted run"):
            btc.compare(receipt, receipt)

    def test_matching_hash_with_conflicting_counts_is_unverified(self):
        baseline = make_receipt()
        candidate = make_receipt(row_extra={"tokens": 40})
        result = btc.compare(baseline, candidate)
        self.assertEqual(result["metrics"]["token_goodput_per_s"]["ratio"], 10.0)
        self.assertEqual(result["token_equality"], {"equal": 0, "different": 0, "unverified": 1})
        self.assertFalse(result["all_tokens_equal"])

        candidate["rows"][0]["token_sha256"] = "d" * 64
        self.assertEqual(btc.compare(baseline, candidate)["token_equality"]["different"], 1)

    def test_strict_cli_refuses_conflicting_counts_before_writing(self):
        with tempfile.TemporaryDirectory() as folder:
            base, head, out = (Path(folder) / name for name in ("base.json", "head.json", "out.json"))
            base.write_text(json.dumps(make_receipt()), encoding="utf-8")
            head.write_text(json.dumps(make_receipt(row_extra={"tokens": 40})), encoding="utf-8")
            args = [str(base), str(head), "--require-token-equality", "--output", str(out)]
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(btc.main(args), 2)
            self.assertFalse(out.exists())

            head.write_text(json.dumps(make_receipt(elapsed_s=0.5)), encoding="utf-8")
            self.assertEqual(btc.main(args), 0)
            self.assertTrue(json.loads(out.read_text(encoding="utf-8"))["all_tokens_equal"])

    def test_pinned_workload_detects_a_failed_row_omitted_from_both_receipts(self):
        planned = make_receipt()
        planned["arrivals_s"].append(0.5)
        planned["rows"].append({"index": 1, "arrival_s": 0.5, "complete": False, "error": "client_overload"})
        planned["workload_sha256"] = slo.workload_key(planned["input_sha256"], planned["arrivals_s"], planned["config"])
        planned["summary"] = slo.summarize(planned["rows"], 1, planned["config"]["slo"])
        expected = planned["workload_sha256"]
        shortened = make_receipt()

        self.assertTrue(btc.compare(shortened, copy.deepcopy(shortened), require_tokens=True)["all_tokens_equal"])
        with self.assertRaisesRegex(ValueError, "expected workload"):
            btc.compare(shortened, copy.deepcopy(shortened), require_tokens=True, expected_workload_sha256=expected)
        result = btc.compare(planned, copy.deepcopy(planned), expected_workload_sha256=expected)
        self.assertEqual(result["expected_workload_sha256"], expected)
        self.assertEqual(result["token_equality"]["unverified"], 1)
        with self.assertRaisesRegex(ValueError, "token-equality gate"):
            btc.compare(planned, copy.deepcopy(planned), require_tokens=True, expected_workload_sha256=expected)

    def test_token_equality_requires_successful_completion_and_explicit_error_state(self):
        for field, value in (("completion", "unfinished"), ("completion", None), ("error", None)):
            with self.subTest(field=field, value=value):
                baseline = make_receipt()
                candidate = make_receipt()
                if value is None:
                    del candidate["rows"][0][field]
                else:
                    candidate["rows"][0][field] = value
                candidate["summary"] = slo.summarize(candidate["rows"], 1, candidate["config"]["slo"])
                self.assertEqual(btc.compare(baseline, candidate)["token_equality"]["unverified"], 1)
                with self.assertRaisesRegex(ValueError, "token-equality gate"):
                    btc.compare(baseline, candidate, require_tokens=True)

    def test_reply_gate_checks_rendered_output_tools_and_finish_reason(self):
        row = {"output_sha256": "d" * 64, "tool_calls": 1, "tool_sha256": "e" * 64,
               "finish_reasons": ["tool_calls"]}
        baseline = make_receipt(row_extra=row)
        result = btc.compare(baseline, copy.deepcopy(baseline), require_reply=True)
        self.assertEqual(result["reply_equality"], {"equal": 1, "different": 0, "unverified": 0})
        for change, outcome in (({"output_sha256": "f" * 64}, "different"),
                                ({"tool_sha256": "f" * 64}, "different"),
                                ({"finish_reasons": ["stop"]}, "different"),
                                ({"output_sha256": None}, "unverified"),
                                ({"tool_calls": 0, "tool_sha256": None}, "unverified"),
                                ({"tool_sha256": None}, "unverified"),
                                ({"finish_reasons": [None]}, "unverified"),
                                ({"tool_calls": True}, "unverified")):
            with self.subTest(change=change):
                candidate = make_receipt(row_extra={**row, **change})
                result = btc.compare(baseline, candidate, require_tokens=True)
                self.assertTrue(result["all_tokens_equal"])
                self.assertEqual(result["reply_equality"][outcome], 1)
                with self.assertRaisesRegex(ValueError, "reply-equality gate"):
                    btc.compare(baseline, candidate, require_reply=True)
        with self.assertRaisesRegex(ValueError, "reply-equality gate"):
            btc.compare(make_receipt(), make_receipt(), require_reply=True)

    def test_cli_reply_gate_and_workload_pin_precede_output_publication(self):
        row = {"output_sha256": "d" * 64, "tool_calls": 0, "tool_sha256": None,
               "finish_reasons": ["stop"]}
        receipt = make_receipt(row_extra=row)
        with tempfile.TemporaryDirectory() as folder:
            base, head, out = (Path(folder) / name for name in ("base.json", "head.json", "out.json"))
            base.write_text(json.dumps(receipt), encoding="utf-8")
            head.write_text(json.dumps(make_receipt()), encoding="utf-8")
            args = [str(base), str(head), "--require-reply-equality", "--output", str(out),
                    "--expected-workload-sha256"]
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(btc.main(args + [receipt["workload_sha256"]]), 2)
                self.assertFalse(out.exists())
                head.write_text(json.dumps(receipt), encoding="utf-8")
                self.assertEqual(btc.main(args + ["f" * 64]), 2)
            self.assertFalse(out.exists())
            self.assertEqual(btc.main(args + [receipt["workload_sha256"]]), 0)
            self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["reply_equality"]["equal"], 1)

    def test_verify_rejects_huge_integer_latency_without_overflow_error(self):
        receipt = make_receipt()
        receipt["rows"][0]["dispatch_lag_ms"] = 10 ** 400
        with self.assertRaises(ValueError):
            btc.verify(receipt)
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder) / "a.json"
            b = Path(folder) / "b.json"
            a.write_text(json.dumps(receipt), encoding="utf-8")
            b.write_text(json.dumps(make_receipt()), encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                code = btc.main([str(a), str(b)])
        self.assertEqual(code, 2)

    def test_verify_rejects_boolean_arrival_and_boolean_summary_metrics(self):
        bad_arrival = make_receipt()
        bad_arrival["rows"][0]["arrival_s"] = False
        with self.assertRaises(ValueError):
            btc.verify(bad_arrival)

        for field, bad_value in (
            ("offered", True),
            ("completed_with_evidence", True),
            ("failed_or_unverified", False),
            ("overloaded", False),
            ("slo_passed", True),
            ("slo_fraction", True),
            ("request_goodput_per_s", True),
        ):
            bad_summary = make_receipt()
            bad_summary["summary"][field] = bad_value
            with self.subTest(field=field), self.assertRaises(ValueError):
                btc.verify(bad_summary)

        bad_nested = make_receipt()
        bad_nested["summary"]["latencies"]["ttft_ms"]["count"] = True
        with self.assertRaises(ValueError):
            btc.verify(bad_nested)

    def test_compare_rejects_nonfinite_ratio_overflow(self):
        baseline = make_receipt(elapsed_s=1e300)
        candidate = make_receipt(elapsed_s=1e-20)
        with self.assertRaisesRegex(ValueError, "non-finite metric ratio"):
            btc.compare(baseline, candidate)


if __name__ == "__main__":
    unittest.main()
