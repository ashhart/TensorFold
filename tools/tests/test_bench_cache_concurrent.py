"""Concurrent cold fallbacks and first-to-second output chunk gaps remain observable in cache receipts."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_cache


def run(cached=7999, gap=0.25, **overrides):
    return {"prompt_tokens": 8000, "cached_tokens": cached, "cache_state": "reused" if cached else "cold",
            "tokens": 4, "complete": True, "error": None, "output_sha256": "a" * 64,
            "token_sha256": "b" * 64, "sent": 10, "completed": 200,
            "pieces": [(11, "one"), (11 + gap, "two"), (199, "tail")], **overrides}


class ConcurrentMetricsTests(unittest.TestCase):
    def test_eleven_hits_and_one_cold_fallback_report_the_observed_stall(self):
        rows = [run(gap=159) for _ in range(11)] + [run(cached=0)]
        got = bench_cache.concurrent_metrics(rows)
        self.assertEqual(got["cached_tokens"], 11 * 7999)
        self.assertEqual(got["cold_fallbacks"], 1)
        self.assertEqual(got["cache_verified_requests"], 12)
        self.assertEqual(got["chunk1_to_chunk2_requests"], 12)
        self.assertEqual(got["max_chunk1_to_chunk2_gap_s"], 159)

    def test_single_chunk_or_absent_timing_is_unknown_and_zero_gap_is_measured(self):
        for pieces in ([], [(11, "one")], None, [(12, "one"), (11, "two")], [(11, "one"), (float("nan"), "two")]):
            with self.subTest(pieces=pieces):
                got = bench_cache.concurrent_metrics([run(pieces=pieces)])
                self.assertIsNone(got["max_chunk1_to_chunk2_gap_s"])
                self.assertEqual(got["chunk1_to_chunk2_requests"], 0)
        self.assertEqual(bench_cache.concurrent_metrics([run(gap=0)])["max_chunk1_to_chunk2_gap_s"], 0)

    def test_unverified_or_failed_cache_usage_is_not_counted_as_a_hit_or_fallback(self):
        for changes in ({"cached_tokens": None}, {"cached_tokens": True}, {"cached_tokens": -1},
                        {"cached_tokens": 8001}, {"cache_state": "unverified"}, {"complete": False},
                        {"error": "failed"}, {"prompt_tokens": None}):
            with self.subTest(changes=changes):
                got = bench_cache.concurrent_metrics([run(), run(**changes)])
                self.assertEqual(got["cache_verified_requests"], 1)
                self.assertIsNone(got["cached_tokens"])
                self.assertIsNone(got["cold_fallbacks"])
        self.assertIsNone(bench_cache.concurrent_metrics([])["cold_fallbacks"])

    def test_cli_keeps_rows_flags_qualification_and_output_with_additive_metrics(self):
        runs = [run(), run(cached=0, gap=133)]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "cache.json"
            stdout = io.StringIO()
            with patch.object(bench_cache.bench, "stream", side_effect=[run(cached=0), run()]), \
                    patch.object(bench_cache.bench, "together", return_value=runs), \
                    contextlib.redirect_stdout(stdout):
                code = bench_cache.main(["https://example.org", "fixture", "--repeats", "1", "--streams", "2",
                                         "--expected-prompt-tokens", "8000", "--require-cold", "--require-reuse",
                                         "--output", str(output)])
            report = json.loads(output.read_text())
            self.assertEqual(report, json.loads(stdout.getvalue()))
        self.assertEqual(code, 0)
        self.assertEqual(report["schema_version"], 1)
        self.assertTrue(report["qualified"])
        self.assertEqual([r["phase"] for r in report["rows"]], ["first", "repeated", "concurrent", "concurrent"])
        self.assertEqual([r["cached_tokens"] for r in report["rows"][-2:]], [7999, 0])
        self.assertEqual(report["concurrent"]["max_chunk1_to_chunk2_gap_s"], 133)
        self.assertEqual(report["concurrent"]["cold_fallbacks"], 1)


if __name__ == "__main__":
    unittest.main()
