"""Regression guards for bench_timing error, oversized-token, and piece-payload checks."""
import sys
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_timing as timing


def _sample_run(**extra):
    base = {
        "complete": True,
        "error": None,
        "sent": 1.0,
        "completed": 3.0,
        "tokens": 10,
        "pieces": [(1.5, 4), (2.0, "ok"), (2.5, 2)],
    }
    return {**base, **extra}


class BenchTimingHardeningTests(unittest.TestCase):
    def test_interval_rejects_falsy_non_none_error_values(self):
        for bad_err in ("", False, 0, [], {}):
            with self.subTest(error=bad_err):
                run = _sample_run(error=bad_err)
                self.assertIsNone(timing.interval(run))
                self.assertFalse(timing.workload([run])["timing_valid"])
                self.assertEqual(
                    timing.request(run),
                    {"elapsed_s": None, "chunk_offsets_s": None, "chunk_gaps_ms": None},
                )

        omitted = _sample_run()
        omitted.pop("error")
        self.assertEqual(timing.interval(omitted), (1.0, 3.0))

    def test_workload_rejects_oversized_int_tokens_even_with_large_elapsed(self):
        oversized = _sample_run(sent=0, completed=10**300, tokens=10**400)
        got = timing.workload([oversized])
        self.assertFalse(got["timing_valid"])
        self.assertEqual(got["timed_requests"], 0)
        self.assertIsNone(got["makespan_s"])
        self.assertIsNone(got["end_to_end_tps"])

        pair_overflow = [
            _sample_run(sent=0.0, completed=1.0, tokens=10**308),
            _sample_run(sent=0.0, completed=1.0, tokens=10**308),
        ]
        got_pair = timing.workload(pair_overflow)
        self.assertFalse(got_pair["timing_valid"])
        self.assertEqual(got_pair["timed_requests"], 2)
        self.assertIsNone(got_pair["end_to_end_tps"])

    def test_request_validates_piece_payloads_and_preserves_valid_str_and_int_pieces(self):
        valid = timing.request(_sample_run(pieces=[(1.2, "a"), (1.8, 3), (2.4, "")]))
        self.assertEqual(valid["elapsed_s"], 2.0)
        self.assertEqual(len(valid["chunk_offsets_s"]), 3)
        self.assertEqual(valid["chunk_gaps_ms"]["count"], 2)

        for bad_payload in (None, True, False, -1, 1.5, float("nan"), 10**400, {}, []):
            with self.subTest(payload=bad_payload):
                got = timing.request(_sample_run(pieces=[(1.5, bad_payload), (2.0, 2)]))
                self.assertEqual(got["elapsed_s"], 2.0)
                self.assertIsNone(got["chunk_offsets_s"])
                self.assertIsNone(got["chunk_gaps_ms"])


if __name__ == "__main__":
    unittest.main()
