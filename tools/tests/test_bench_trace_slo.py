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

    def test_large_integers_do_not_overflow_schedule_thresholds_or_summarize(self):
        huge = 10 ** 400
        limits = slo.thresholds(e2e=100)
        with self.assertRaises(ValueError):
            slo.schedule(2, "fixed", rate=huge)
        with self.assertRaises(ValueError):
            slo.schedule(2, "explicit", explicit=[0, huge])
        with self.assertRaises(ValueError):
            slo.thresholds(ttft=huge)
        self.assertFalse(slo.eligible(good_row(ttft_ms=huge)))
        self.assertFalse(slo.passes(good_row(e2e_ms=huge), limits))
        with self.assertRaises(ValueError):
            slo.summarize([good_row()], huge, limits)
        summary = slo.summarize([good_row(tpot_ms=huge)], 1.0, limits)
        self.assertEqual(summary["completed_with_evidence"], 1)
        self.assertEqual(summary["latencies"]["tpot_ms"]["count"], 0)
        self.assertIsNone(summary["latencies"]["tpot_ms"]["max"])

    def test_summarize_excludes_negative_latencies_and_guards_shapes_and_overflow(self):
        limits = slo.thresholds(e2e=100)
        neg_row = good_row(tpot_ms=-2.0, e2e_ms=-1.0, dispatch_lag_ms=-5.0)
        summary = slo.summarize([neg_row, None, "bad"], 1.0, limits)
        self.assertEqual(summary["offered"], 3)
        self.assertEqual(summary["completed_with_evidence"], 1)
        self.assertEqual(summary["slo_passed"], 0)
        for metric in ("tpot_ms", "e2e_ms", "dispatch_lag_ms"):
            with self.subTest(metric=metric):
                self.assertEqual(summary["latencies"][metric]["count"], 0)
                self.assertIsNone(summary["latencies"][metric]["p50"])
                self.assertIsNone(summary["latencies"][metric]["max"])
        self.assertFalse(slo.eligible(None))
        self.assertFalse(slo.passes("bad", limits))
        for bad_limits in (None, {"ttft_ms": True}, {"ttft_ms": -1}, {"ttft_ms": float("nan")}, {"ttft_ms": 10 ** 400}):
            with self.subTest(bad_limits=bad_limits), self.assertRaises(ValueError):
                slo.passes(good_row(), bad_limits)
        with self.assertRaises(ValueError):
            slo.summarize([good_row()], 1.0, limits, interrupted=1)
        with self.assertRaises(ValueError):
            slo.summarize("not-a-list", 1.0, limits)
        with self.assertRaises(ValueError):
            slo.summarize([good_row(tokens=10 ** 400)], 1.0, limits)
        with self.assertRaises(ValueError):
            slo.summarize([good_row(tokens=100)], 1e-320, limits)


if __name__ == "__main__":
    unittest.main()
