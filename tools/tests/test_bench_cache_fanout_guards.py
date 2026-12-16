"""Regression tests for numeric overflow, shape/type, non-mutation, and CLI guards in bench_cache_fanout.py."""
import contextlib
import io
import math
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_cache_fanout


class BenchCacheFanoutGuardsTests(unittest.TestCase):
    def test_ask_guards_index_result_shape_ids_text_and_preserves_caller_dict(self):
        barrier = threading.Barrier(1)
        original = {"text": str(bench_cache_fanout.value(17)), "ids": [1, 2, 3], "first": 0.25}
        with mock.patch.object(bench_cache_fanout.c, "exchange", return_value=original):
            out = bench_cache_fanout.ask((None, Path("a.sock")), 17, barrier)
        self.assertTrue(out["correct"])
        self.assertIn("text", original)

        for label, index, bad_raw in (
            ("bool_index", True, {"text": "1", "ids": [1]}),
            ("neg_index", -1, {"text": "1", "ids": [1]}),
            ("non_dict", 17, ["bad"]),
            ("missing_text", 17, {"ids": [1]}),
            ("non_str_text", 17, {"text": 42, "ids": [1]}),
            ("bool_ids", 17, {"text": "1", "ids": [True]}),
            ("overflow_ids", 17, {"text": "1", "ids": [1 << 32]}),
        ):
            with self.subTest(case=label), mock.patch.object(
                bench_cache_fanout.c, "exchange", return_value=bad_raw
            ), self.assertRaises(ValueError):
                bench_cache_fanout.ask((None, Path("a.sock")), index, barrier)

    def test_bench_group_guards_first_overflow_bool_counts_and_usage_shapes(self):
        def valid_row(index, **overrides):
            row = {
                "event": "reply",
                "index": index,
                "correct": True,
                "seconds": 0.5,
                "first": 0.1,
                "usage": {"prompt_tokens": 128, "prompt_tokens_details": {"cached_tokens": 64}},
            }
            row.update(overrides)
            return row

        for label, bad_overrides in (
            ("bool_first", {"first": True}),
            ("nan_first", {"first": float("nan")}),
            ("neg_first", {"first": -0.1}),
            ("huge_first", {"first": 10**400}),
            ("non_bool_correct", {"correct": 5}),
            ("missing_usage", {"usage": None}),
            ("bool_prompt_tokens", {"usage": {"prompt_tokens": True, "prompt_tokens_details": {"cached_tokens": 0}}}),
            ("missing_details", {"usage": {"prompt_tokens": 10}}),
            ("bool_cached_tokens", {"usage": {"prompt_tokens": 10, "prompt_tokens_details": {"cached_tokens": False}}}),
        ):
            with self.subTest(case=label), mock.patch.object(
                bench_cache_fanout, "ask", side_effect=lambda _s, i, _b, ov=bad_overrides: valid_row(i, **ov)
            ), mock.patch.object(bench_cache_fanout.bench, "record"), self.assertRaises(ValueError):
                bench_cache_fanout.bench_group({"a": (None, Path("a.sock"))}, "a", "0-a", False)

        recorded = []
        with mock.patch.object(
            bench_cache_fanout, "ask", side_effect=lambda _s, i, _b: valid_row(i, first=1e308)
        ), mock.patch.object(bench_cache_fanout.bench, "record", side_effect=lambda **kw: recorded.append(kw)):
            bench_cache_fanout.bench_group({"a": (None, Path("a.sock"))}, "a", "0-a", False)
        group_rows = [r for r in recorded if r.get("event") == "group"]
        self.assertEqual(len(group_rows), 1)
        self.assertTrue(math.isfinite(group_rows[0]["median_first"]))
        self.assertEqual(group_rows[0]["median_first"], 1e308)
        self.assertEqual(group_rows[0]["correct"], 4)

    def test_cli_validates_variants_and_paths_before_creating_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exe = root / "server"
            exe.write_bytes(b"stub\n")
            model = root / "model"
            model.mkdir()
            logs = root / "logs"

            for argv in (
                [str(exe), str(model), str(logs), "--variants", "   ", "ok"],
                [str(exe), str(model), str(logs), "--variants", "ok", "bad\x00v"],
                [str(root / "missing-exe"), str(model), str(logs)],
                [str(exe), str(root / "missing-model"), str(logs)],
                [str(exe), str(model), str(logs), "--rounds", "0"],
            ):
                with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    bench_cache_fanout.main(argv)
                self.assertEqual(caught.exception.code, 2)
                self.assertFalse(logs.exists())


if __name__ == "__main__":
    unittest.main()
