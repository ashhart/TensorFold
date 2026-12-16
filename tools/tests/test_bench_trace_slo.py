"""Unit tests for tools/bench_trace_slo.py elapsed-time and non-finite TTFT validation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_trace_compare as compare
import bench_trace_slo as slo


def good_row(**extra):
    base = {
        "index": 0,
        "arrival_s": 0.0,
        "complete": True,
        "error": None,
        "completion": "finished",
        "tokens": 4,
        "ttft_ms": 10.0,
        "tpot_ms": 2.0,
        "e2e_ms": 20.0,
    }
    return {**base, **extra}


class BenchTraceSloValidationTests(unittest.TestCase):
    def test_summarize_rejects_bool_and_none_elapsed(self):
        limits = slo.thresholds(e2e=100)
        for bad_elapsed in (True, False, None, "1.0", float("nan"), float("inf")):
            with self.subTest(elapsed=bad_elapsed), self.assertRaises(ValueError):
                slo.summarize([good_row()], bad_elapsed, limits)

    def test_compare_verify_rejects_boolean_elapsed_s(self):
        row = good_row()
        config = {"slo": slo.thresholds(e2e=100), "client_sha256": "b" * 64}
        summary = slo.summarize([row], 1.0, config["slo"])
        summary["elapsed_s"] = True
        receipt = {
            "schema": "tensorfold.trace.v1",
            "identity": {**{k: "fixture" for k in slo.IDENTITY_FIELDS[:-1]}, "ranks": 1},
            "input_sha256": "a" * 64,
            "arrivals_s": [0.0],
            "rows": [row],
            "config": config,
            "workload_sha256": slo.workload_key("a" * 64, [0.0], config),
            "summary": summary,
        }
        with self.assertRaises(ValueError):
            compare.verify(receipt)

    def test_eligible_and_passes_reject_nonfinite_ttft(self):
        limits = slo.thresholds(e2e=100)
        for bad_ttft in (float("inf"), float("nan")):
            with self.subTest(ttft_ms=bad_ttft):
                row = good_row(ttft_ms=bad_ttft)
                self.assertFalse(slo.eligible(row))
                self.assertFalse(slo.passes(row, limits))
                summary = slo.summarize([row], 1.0, limits)
                self.assertEqual(summary["completed_with_evidence"], 0)
                self.assertEqual(summary["slo_passed"], 0)


if __name__ == "__main__":
    unittest.main()
