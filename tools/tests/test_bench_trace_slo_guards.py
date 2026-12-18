"""Regression guards for bench_trace_slo limits, identity, seed, token overflow, and workload_key."""
import sys
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_trace_slo as slo


def _good_row(**extra):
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
        "dispatch_lag_ms": 0.5,
    }
    return {**base, **extra}


def _good_identity(**extra):
    base = {**{k: "fixture" for k in slo.IDENTITY_FIELDS[:-1]}, "ranks": 1}
    return {**base, **extra}


class BenchTraceSloHardeningTests(unittest.TestCase):
    def test_passes_and_summarize_reject_empty_all_none_and_unknown_limits(self):
        row = _good_row()
        for bad_limits in (
            {},
            {"ttft_ms": None, "tpot_ms": None, "e2e_ms": None},
            {"typo_ms": 100.0},
            {"ttft_ms": 50.0, "extra_ms": 10.0},
        ):
            with self.subTest(limits=bad_limits):
                with self.assertRaises(ValueError):
                    slo.passes(row, bad_limits)
                with self.assertRaises(ValueError):
                    slo.summarize([row], 1.0, bad_limits)

    def test_identity_rejects_control_chars_and_surrogates_and_schedule_checks_seed(self):
        for bad_text in ("ok\x00bad", "line\nbreak", "bad\ud800surrogate", "del\x7fchar"):
            with self.subTest(checkpoint=bad_text), self.assertRaises(ValueError):
                slo.identity(_good_identity(checkpoint=bad_text))

        for bad_seed in (True, False, 1.5, float("nan"), None, "0", []):
            with self.subTest(seed=bad_seed), self.assertRaises(ValueError):
                slo.schedule(3, "poisson", rate=2.0, seed=bad_seed)

        with self.assertRaises(ValueError):
            slo.schedule(100_000, "fixed", rate=1e-10)

    def test_summarize_rejects_oversized_tokens_when_interrupted_or_large_elapsed(self):
        limits = slo.thresholds(e2e=100)
        with self.assertRaisesRegex(ValueError, "overflow"):
            slo.summarize([_good_row(tokens=10**400)], 1.0, limits, interrupted=True)
        with self.assertRaisesRegex(ValueError, "overflow"):
            slo.summarize([_good_row(tokens=10**400)], 10**300, limits, interrupted=False)

    def test_workload_key_validates_inputs_and_rejects_deep_or_cyclic_config_before_digest(self):
        sha = "a" * 64
        for bad_sha in ("not-a-sha", "A" * 64, 123, None):
            with self.subTest(sha=bad_sha), self.assertRaises(ValueError):
                slo.workload_key(bad_sha, [0.0], {})

        for bad_offsets in ([], "bad", [0.0, -1.0], [1.0, 0.0], [True]):
            with self.subTest(offsets=bad_offsets), self.assertRaises(ValueError):
                slo.workload_key(sha, bad_offsets, {})

        with self.assertRaises(ValueError):
            slo.workload_key(sha, [0.0], "not-a-dict")

        deep = 0
        for _ in range(70):
            deep = [deep]
        with (
            mock.patch.object(slo, "digest", side_effect=AssertionError("digest must not run on deep config")),
            self.assertRaisesRegex(ValueError, "nesting"),
        ):
            slo.workload_key(sha, [0.0], {"nested": deep})

        cyc = {}
        cyc["self"] = cyc
        with (
            mock.patch.object(slo, "digest", side_effect=AssertionError("digest must not run on cyclic config")),
            self.assertRaisesRegex(ValueError, "cyclic"),
        ):
            slo.workload_key(sha, [0.0], cyc)

        brackets = "[" * 200 + '"]' * 200
        key = slo.workload_key(sha, [0.0], {"note": brackets})
        self.assertEqual(len(key), 64)


if __name__ == "__main__":
    unittest.main()
