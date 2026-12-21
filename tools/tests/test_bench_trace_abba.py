"""ABBA validation against paired exactness, repeated-arm drift, and feature fallback."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_trace_abba as abba
from test_bench_trace_compare import make_receipt


def receipt(*, elapsed=1.0, e2e=20, cached=0, token_hash="c" * 64):
    return make_receipt(elapsed_s=elapsed, row_extra={
        "e2e_ms": e2e,
        "token_sha256": token_hash,
        "output_sha256": "d" * 64,
        "tool_calls": 0,
        "tool_sha256": None,
        "finish_reasons": ["stop"],
        "prompt_tokens": 8192,
        "cached_tokens": cached,
    })


class BenchTraceAbbaTests(unittest.TestCase):
    def test_report_keeps_goodput_separate_from_total_throughput(self):
        traces = [receipt(), receipt(elapsed=0.5, e2e=200), receipt(elapsed=0.75), receipt(elapsed=2.0)]
        report = abba.summarize(traces, traces[0]["workload_sha256"])
        self.assertEqual(report["exact_requests_per_comparison"], [1, 1, 1])
        throughput = report["metrics"]["completed_tokens_per_s"]
        self.assertEqual(throughput["baseline_spread"], 2.0)
        self.assertTrue(throughput["candidate_range_above_baseline"])
        self.assertEqual(report["metrics"]["token_goodput_per_s"]["candidate"], [0.0, 4 / 0.75])

    def test_each_ab_pair_can_match_while_the_repeated_baseline_differs(self):
        other_hash = "a" * 64
        traces = [receipt(), receipt(), receipt(token_hash=other_hash), receipt(token_hash=other_hash)]
        with self.assertRaisesRegex(ValueError, "token-equality gate"):
            abba.summarize(traces, traces[0]["workload_sha256"])

    def test_drift_in_pinned_workload_or_rendered_reply_refuses(self):
        traces = [receipt() for _ in abba.ARMS]
        with self.assertRaisesRegex(ValueError, "expected workload"):
            abba.summarize(traces, "f" * 64)
        traces[-1]["rows"][0]["output_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "reply-equality gate"):
            abba.summarize(traces, traces[0]["workload_sha256"])

    def test_both_candidates_must_reach_cache_and_engine_marker(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = [root / f"{arm}.json" for arm in abba.ARMS]
            out, key = root / "abba.json", root / "expected.json"
            logs = [root / "b1.log", root / "b2.log"]
            for path, cached in zip(files, (0, 4096, 0, 0), strict=True):
                path.write_text(json.dumps(receipt(cached=cached)), encoding="utf-8")
            key.write_text(json.dumps(receipt()["workload_sha256"]), encoding="utf-8")
            logs[0].write_text("engine accepted batch\n", encoding="utf-8")
            logs[1].write_text("scalar fallback\n", encoding="utf-8")
            args = [str(key), *map(str, files), "--candidate-cache-at-least", "4096",
                    "--candidate-logs", *map(str, logs), "--require-candidate-marker", "engine accepted batch",
                    "--output", str(out)]
            with redirect_stderr(io.StringIO()) as error:
                self.assertEqual(abba.main(args), 2)
            self.assertIn("candidate_second did not reach", error.getvalue())
            self.assertFalse(out.exists())

            files[2].write_text(json.dumps(receipt(cached=4096)), encoding="utf-8")
            with redirect_stderr(io.StringIO()) as error:
                self.assertEqual(abba.main(args), 2)
            self.assertIn("required runtime marker is absent", error.getvalue())
            self.assertFalse(out.exists())

            logs[1].write_text("engine accepted batch\n", encoding="utf-8")
            self.assertEqual(abba.main(args), 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(report["candidate_cache_at_least"], 4096)
            self.assertEqual([v["matching_lines"] for v in report["candidate_marker"]["per_log"]], [1, 1])


if __name__ == "__main__":
    unittest.main()
