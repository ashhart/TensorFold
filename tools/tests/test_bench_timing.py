"""Regression tests for tools/bench_timing.py overflow and input-shape validation."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_timing as timing


def valid_run(**extra):
    base = {
        "complete": True,
        "error": None,
        "sent": 1.0,
        "completed": 3.0,
        "tokens": 10,
        "pieces": [(1.5, 4), (2.0, 4), (2.5, 2)],
    }
    return {**base, **extra}


class BenchTimingGuardTests(unittest.TestCase):
    def test_valid_interval_workload_and_request(self):
        run = valid_run()
        self.assertEqual(timing.interval(run), (1.0, 3.0))
        wl = timing.workload([run])
        self.assertTrue(wl["timing_valid"])
        self.assertAlmostEqual(wl["makespan_s"], 2.0)
        self.assertAlmostEqual(wl["end_to_end_tps"], 5.0)
        req = timing.request(run)
        self.assertAlmostEqual(req["elapsed_s"], 2.0)
        self.assertEqual(req["chunk_offsets_s"], [0.5, 1.0, 1.5])
        self.assertEqual(req["chunk_gaps_ms"], {"count": 2, "p50": 500.0, "p95": 500.0, "max": 500.0})

    def test_workload_guards_token_overflow_tiny_elapsed_and_bad_shapes(self):
        huge_tokens = timing.workload([valid_run(tokens=10 ** 400)])
        self.assertFalse(huge_tokens["timing_valid"])
        self.assertIsNone(huge_tokens["end_to_end_tps"])

        tiny_elapsed = timing.workload([valid_run(sent=0.0, completed=1e-320, tokens=100)])
        self.assertFalse(tiny_elapsed["timing_valid"])
        self.assertIsNone(tiny_elapsed["end_to_end_tps"])

        bad_entries = timing.workload([None, "bad", 42])
        self.assertEqual(bad_entries["requested_requests"], 3)
        self.assertEqual(bad_entries["timed_requests"], 0)
        self.assertFalse(bad_entries["timing_valid"])

        for bad_runs in (None, 123, "abc", {"a": 1}):
            with self.subTest(runs=bad_runs), self.assertRaises(ValueError):
                timing.workload(bad_runs)

    def test_request_guards_malformed_inputs_and_gap_overflow(self):
        for bad_run in (None, "bad", [1, 2]):
            with self.subTest(run=bad_run):
                self.assertIsNone(timing.interval(bad_run))
                self.assertEqual(
                    timing.request(bad_run),
                    {"elapsed_s": None, "chunk_offsets_s": None, "chunk_gaps_ms": None},
                )

        for bad_pieces in (123, True, "", "ab", {}):
            with self.subTest(pieces=bad_pieces):
                got = timing.request(valid_run(pieces=bad_pieces))
                self.assertAlmostEqual(got["elapsed_s"], 2.0)
                self.assertIsNone(got["chunk_offsets_s"])
                self.assertIsNone(got["chunk_gaps_ms"])

        wide = timing.request(valid_run(sent=0.0, completed=1e308, pieces=[(0.0, 1), (1e308, 1)]))
        self.assertEqual(wide["chunk_offsets_s"], [0.0, 1e308])
        self.assertIsNone(wide["chunk_gaps_ms"])

        wide_int = timing.request(valid_run(sent=0, completed=10 ** 308, pieces=[(0, 1), (10 ** 308, 1)]))
        self.assertEqual(wide_int["chunk_offsets_s"], [0, 10 ** 308])
        self.assertIsNone(wide_int["chunk_gaps_ms"])


if __name__ == "__main__":
    unittest.main()
