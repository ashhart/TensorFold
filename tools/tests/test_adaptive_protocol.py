"""Regression tests for tools/adaptive_protocol.py type and overflow guards."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adaptive_protocol as protocol


def make_report(slot="A1", started_ns=1000, ended_ns=2000, step=1.0):
    features = sorted(protocol.FEATURES) if slot.startswith("B") else []
    config = {
        "backend": "metal",
        "checkpoint": "a" * 40,
        "drafter": "embedded",
        "ram_gib": 64,
        "lanes": 2,
        "context": 16000,
        "cache_gib": 8,
        "tokens": 16,
        "reps": 2,
        "device_sha256": "b" * 64,
        "model_sha256": "c" * 64,
        "launch_sha256": "d" * 64,
        "client_sha256": "e" * 64,
    }
    rows = []
    clock = step
    for rep in range(config["reps"]):
        for name, mode in protocol.SCHEDULE:
            temp, seed = protocol.settings(name, rep)
            prompt_tokens = 8192 if name.startswith("edit") else 64
            cached = 4096 if (mode == "draft" and name in ("edit1", "edit2")) else 0
            if (name, mode) == ("prose", "pair"):
                sent, first, last, comp = clock, clock + step, clock + 3 * step, clock + 4 * step
                pair_start = sent
                pair_end = comp
            elif (name, mode) == ("code", "pair"):
                sent, first, last, comp = pair_start, pair_start + step, pair_start + 3 * step, pair_end
                clock = comp + step
            else:
                sent, first, last, comp = clock, clock + step, clock + 2 * step, clock + 2.5 * step
                clock = comp + step
            drafted = 5 if mode != "plain" else 0
            accepted = 3 if mode != "plain" else 0
            adaptive = None
            if features:
                adaptive = {
                    **dict.fromkeys(protocol.SWITCHES, True),
                    "voted_tokens": 2 if drafted else 0,
                    "voted_accepted": 1 if drafted else 0,
                    "adjusted_estimates": 2 if drafted else 0,
                }
            row = {
                "name": name,
                "mode": mode,
                "rep": rep,
                "temperature": temp,
                "seed": seed,
                "ids_sha256": "1" * 64,
                "rendered": prompt_tokens,
                "body_sha256": "2" * 64,
                "times_s": {"sent": sent, "first": first, "last": last, "completed": comp},
                "adaptive": adaptive,
                "error": False,
                "finish": "length",
                "tokens": config["tokens"],
                "cached_tokens": cached,
                "prompt_tokens": prompt_tokens,
                "complete": True,
                "token_sha256": "3" * 64,
                "output_sha256": "4" * 64,
                "ttft_s": first - sent,
                "decode_tps": (config["tokens"] - 1) / (last - first),
                "drafted": drafted,
                "accepted": accepted,
                "rounds": 8,
            }
            if mode == "pair":
                row["overlap"] = True
                row["aggregate_tps"] = 2 * config["tokens"] / (pair_end - pair_start)
            rows.append(row)
    return {
        "protocol": protocol.VERSION,
        "config": config,
        "slot": slot,
        "features": features,
        "binary_sha256": "f" * 64,
        "started_ns": started_ns,
        "ended_ns": ended_ns,
        "rows": rows,
    }


class AdaptiveProtocolGuardTests(unittest.TestCase):
    def test_positive_and_digest_guard_overflow_and_nonfinite(self):
        self.assertFalse(protocol.positive(10 ** 400))
        self.assertFalse(protocol.positive(True))
        self.assertFalse(protocol.positive(float("nan")))
        self.assertTrue(protocol.positive(1.5))
        with self.assertRaises(ValueError):
            protocol.digest({"bad": float("nan")})

    def test_validate_rejects_huge_ints_booleans_and_float_timestamps(self):
        base = make_report()
        protocol.validate(base)

        bad_huge = deepcopy(base)
        bad_huge["rows"][0]["ttft_s"] = 10 ** 400
        with self.assertRaises(ValueError):
            protocol.validate(bad_huge)

        bad_rep = deepcopy(base)
        bad_rep["rows"][0]["rep"] = False
        with self.assertRaises(ValueError):
            protocol.validate(bad_rep)

        bad_temp = deepcopy(base)
        bad_temp["rows"][0]["temperature"] = False
        with self.assertRaises(ValueError):
            protocol.validate(bad_temp)

        bad_ts = deepcopy(base)
        bad_ts["started_ns"] = 1000.5
        with self.assertRaises(ValueError):
            protocol.validate(bad_ts)

        for malformed in (None, [], {"protocol": protocol.VERSION, "slot": "A1", "config": None}):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                protocol.validate(malformed)

    def test_compare_rejects_malformed_inputs_and_nonfinite_pct_overflow(self):
        for bad in (None, [], [None, None, None, None]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                protocol.compare(bad)

        reports = [
            make_report("A1", 1000, 2000),
            make_report("B1", 3000, 4000),
            make_report("B2", 5000, 6000),
            make_report("A2", 7000, 8000),
        ]
        result = protocol.compare(reports)
        self.assertTrue(result["paired_tokens_equal"])

        overflow_reports = [
            make_report("A1", 1000, 2000, step=1e-200),
            make_report("B1", 3000, 4000, step=1e120),
            make_report("B2", 5000, 6000, step=1e120),
            make_report("A2", 7000, 8000, step=1e-200),
        ]
        with self.assertRaisesRegex(ValueError, "non-finite comparison metric"):
            protocol.compare(overflow_reports)


if __name__ == "__main__":
    unittest.main()
