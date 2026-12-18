"""Regression tests for JSON depth, numeric/span, URL, and atomic write guards in tools/bench_concurrent.py."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_concurrent


class BenchConcurrentGuardsTests(unittest.TestCase):
    def test_distinct_guards_depth_non_finite_duplicate_keys_and_blank_fields(self):
        deep = "[" * 140 + "]" * 140
        dup = '[{"name": "a", "name": "b", "kind": "chat", "prompt": "hi"}]'
        nan_doc = '[{"name": "a", "kind": "chat", "prompt": "hi", "x": NaN}]'
        inf_doc = '[{"name": "a", "kind": "chat", "prompt": "hi", "x": 1e309}]'
        blank_name = '[{"name": "   ", "kind": "chat", "prompt": "hi"}]'
        blank_prompt = '[{"name": "a", "kind": "chat", "prompt": "   "}]'
        for raw in (deep, dup, nan_doc, inf_doc, blank_name, blank_prompt):
            with self.subTest(head=raw[:32]), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "prompts.json"
                path.write_text(raw, encoding="utf-8")
                with self.assertRaises(ValueError):
                    bench_concurrent.distinct(str(path))

        bracket_prompt = [{"name": "a", "kind": "chat", "prompt": "[" * 200}]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prompts.json"
            path.write_text(json.dumps(bracket_prompt), encoding="utf-8")
            loaded = bench_concurrent.distinct(str(path))
        self.assertEqual(len(loaded[0]["prompt"]), 200)

    def test_median_overlapped_and_aggregates_reject_bools_non_finite_and_overflows(self):
        self.assertIsNone(bench_concurrent.median([True, False, float("nan"), float("inf"), 10**400]))
        self.assertEqual(bench_concurrent.median([1.0, True, float("nan"), 3.0]), 2.0)

        bad_spans = [
            {"first": True, "last": 2.0},
            {"first": float("nan"), "last": 2.0},
            {"first": 5.0, "last": 1.0},
        ]
        self.assertIsNone(bench_concurrent.overlapped(bad_spans))
        self.assertTrue(bench_concurrent.overlapped([{"first": 1.0, "last": 4.0}, {"first": 2.0, "last": 5.0}]))

        malformed = [
            {
                "complete": True, "tokens": True, "sent": 0.0, "completed": 2.0,
                "first": 1.0, "last": 2.0, "decode_tps": 10.0, "pieces": [(1.0, 4)],
            },
            {
                "complete": True, "tokens": 4, "sent": 0.0, "completed": 2.0,
                "first": float("nan"), "last": 2.0, "decode_tps": float("inf"), "pieces": [(1.0, 4)],
            },
        ]
        agg = bench_concurrent.aggregates(malformed)
        self.assertEqual(agg["measured_decode_requests"], 0)
        self.assertEqual(agg["aggregate_tps"], 0.0)
        self.assertIsNone(agg["steady_overlap_s"])

    def test_aggregates_guards_oversized_counts_overflowing_sums_and_keeps_valid_control(self):
        oversized = [{
            "complete": True, "tokens": 10**400, "sent": 0.0, "completed": 2.5,
            "first": 1.0, "last": 2.0, "decode_tps": 1.0, "pieces": [(1.0, 4), (2.0, 4)],
        }]
        agg_over = bench_concurrent.aggregates(oversized)
        self.assertEqual(agg_over["measured_decode_requests"], 0)
        self.assertEqual(agg_over["aggregate_tps"], 0.0)
        self.assertFalse(agg_over["timing_valid"])
        self.assertIsNone(agg_over["steady_overlap_s"])

        overflow_sum = [
            {
                "complete": True, "tokens": 10**308, "sent": 0.0, "completed": 2.5,
                "first": 1.0, "last": 2.0, "decode_tps": 1.0, "pieces": [(1.0, 4), (2.0, 4)],
            },
            {
                "complete": True, "tokens": 10**308, "sent": 0.0, "completed": 2.5,
                "first": 1.0, "last": 2.0, "decode_tps": 1.0, "pieces": [(1.0, 4), (2.0, 4)],
            },
        ]
        agg_sum = bench_concurrent.aggregates(overflow_sum)
        self.assertEqual(agg_sum["measured_decode_requests"], 2)
        self.assertEqual(agg_sum["aggregate_tps"], 0.0)
        self.assertNotIn("steady_tps", agg_sum)
        self.assertIsNone(agg_sum["steady_overlap_s"])

        valid = [
            {
                "complete": True, "tokens": 11, "sent": 0.0, "completed": 2.0,
                "first": 1.0, "last": 2.0, "decode_tps": 10.0, "pieces": [(1.0, 5), (2.0, 5)],
            },
            {
                "complete": True, "tokens": 11, "sent": 0.0, "completed": 2.0,
                "first": 1.0, "last": 2.0, "decode_tps": 10.0, "pieces": [(1.0, 5), (2.0, 5)],
            },
        ]
        agg_ok = bench_concurrent.aggregates(valid)
        self.assertEqual(agg_ok["measured_decode_requests"], 2)
        self.assertAlmostEqual(agg_ok["aggregate_tps"], 20.0)
        self.assertAlmostEqual(agg_ok["steady_tps"], 22.0)
        self.assertAlmostEqual(agg_ok["steady_overlap_s"], 1.0)

    def test_cli_validates_url_model_and_atomic_write_preserves_existing_report(self):
        with mock.patch.object(bench_concurrent.bench_thinking, "discover") as discover_mock:
            for argv in (
                ["file:///etc/hosts", "m"],
                ["ftp://127.0.0.1:8080", "m"],
                ["http://127.0.0.1:8080?x=1", "m"],
                ["http://127.0.0.1:8080\r\nX-Bad: 1", "m"],
                ["http://127.0.0.1:8080", "   "],
            ):
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    bench_concurrent.main(argv)
                self.assertEqual(caught.exception.code, 2)
            discover_mock.assert_not_called()

        with mock.patch.object(bench_concurrent.urllib.request, "urlopen") as open_mock:
            res = bench_concurrent.stream("file:///etc/hosts", "m", bench_concurrent.PROMPTS[0], 8, 0.0, 1)
        self.assertEqual(res["error"], "ValueError")
        open_mock.assert_not_called()

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "report.json"
            original = '{"cells": []}\n'
            target.write_text(original, encoding="utf-8")
            with self.assertRaises(ValueError):
                bench_concurrent._write_json_atomic(target, {"bad": float("nan")})
            self.assertEqual(target.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(tmp).glob(".bench-concurrent-*")), [])


if __name__ == "__main__":
    unittest.main()
