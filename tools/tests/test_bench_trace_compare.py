"""Regression tests for tools/bench_trace_compare.py strict types and overflow guards."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_trace_compare as btc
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
        "arrivals_s": [0.0],
        "rows": [row],
        "config": config,
        "workload_sha256": slo.workload_key("a" * 64, [0.0], config),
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
