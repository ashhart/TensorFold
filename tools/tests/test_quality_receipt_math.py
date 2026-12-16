"""Focused overflow, NaN, and bounds tests for tools/quality_receipt/qr_math.py."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "quality_receipt"))
import qr_math


class QualityReceiptMathGuardTests(unittest.TestCase):
    def test_rest_and_kl_reject_nan_bool_positive_and_overflow_logprobs(self):
        for bad in (float("nan"), float("inf"), float("-inf"), 800.0, 0.1, True, 10**400):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    qr_math.rest([bad])
                with self.assertRaises(ValueError):
                    qr_math.kl({"a": bad}, {"a": -0.5}, ["a"])
                with self.assertRaises(ValueError):
                    qr_math.kl({"a": -0.5}, {"a": bad}, ["a"])

    def test_kl_accepts_single_use_key_iterator_and_preserves_exact_values(self):
        p = {"a": math.log(0.6), "b": math.log(0.3)}
        q = {"a": math.log(0.5), "b": math.log(0.4)}
        expected = qr_math.kl(p, q, ["a", "b"])
        got = qr_math.kl(p, q, (k for k in ("a", "b")))
        self.assertAlmostEqual(got, expected, places=12)

    def test_percentile_validates_rank_emptiness_and_nan_while_allowing_inf_kl(self):
        for bad_q in (0, -1, 100.1, float("nan"), float("inf"), True, False):
            with self.subTest(q=bad_q), self.assertRaises(ValueError):
                qr_math.percentile([1.0, 2.0], bad_q)
        with self.assertRaises(ValueError):
            qr_math.percentile([], 99)
        for bad_vals in ([1.0, float("nan")], [True, 1.0], [10**400]):
            with self.subTest(values=bad_vals), self.assertRaises(ValueError):
                qr_math.percentile(bad_vals, 99)
        self.assertEqual(qr_math.percentile([0.1, math.inf], 99), math.inf)
        self.assertEqual(qr_math.percentile([1.0, 2.0, 3.0], 100), 3.0)

    def test_summary_handles_large_finite_fsum_overflow_and_rejects_nan(self):
        got = qr_math.summary([1e308, 1e308], [True, False], [1e308, 1e308])
        self.assertAlmostEqual(got["kl_mean"], 1e308)
        self.assertAlmostEqual(got["nll_delta_mean"], 1e308)
        self.assertEqual(got["top1_agreement"], 0.5)
        with self.assertRaises(ValueError):
            qr_math.summary([float("nan")], [True], [0.0])

    def test_decision_returns_none_for_empty_expect_string(self):
        self.assertIsNone(qr_math.decision(["get", "_forecast"], "", ["rival"]))
        self.assertEqual(qr_math.decision(["<call>", "get", "_fore", "cast"], "get_forecast", ["get_current"]), 2)


if __name__ == "__main__":
    unittest.main()
