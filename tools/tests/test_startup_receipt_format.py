"""Regression tests for tools/startup_receipt_format.py validation guards."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import startup_receipt_format as fmt


def make_record(event="ready"):
    rows = []
    for name in fmt.PHASES:
        at = 100 if name == "server_ready" else 10
        pending = name in ("first_completion", "metal_source_build", "metal_pipeline_build")
        rows.append({
            "phase": name,
            "start_ns": None if pending else 0,
            "end_ns": None if pending else at,
            "total_ns": 0 if pending else at,
            "calls": 0 if pending else 1,
        })
    rec = {
        "startup": {
            "schema": 1, "event": event, "deployment": "qwen27-metal",
            "clock": "awake_monotonic", "origin": "native_main_entry",
            "units": "ns", "inclusive": True, "at_ns": 100, "phases": rows,
        },
        "port": 12345,
        "token_sha256": None,
        "resources": {
            "physical_footprint_bytes": 10,
            "lifetime_peak_physical_footprint_bytes": 20,
            "disk_io_bytes_read": 30,
        },
    }
    if event == "first_completion":
        rec["startup"]["at_ns"] = 200
        rows[-1].update(start_ns=120, end_ns=200, total_ns=80, calls=1)
        rec["port"], rec["token_sha256"] = None, "a" * 64
    return rec


def to_line(rec):
    return fmt.PREFIX + json.dumps(rec).encode() + b"\n"


class StartupReceiptFormatGuardTests(unittest.TestCase):
    def test_completion_hash_allows_null_error_and_rejects_bad_shapes(self):
        reply = {
            "error": None,
            "choices": [{"finish_reason": "stop"}],
            "usage": {"completion_tokens": 5},
            "tensorfold": {"token_sha256": "a" * 64},
        }
        self.assertEqual(fmt.completion_hash(json.dumps(reply)), "a" * 64)

        bad_extra_choice = dict(reply, choices=[{"finish_reason": "stop"}, {"finish_reason": "error"}])
        with self.assertRaises(fmt.InvalidReceipt):
            fmt.completion_hash(json.dumps(bad_extra_choice))

        with self.assertRaises(fmt.InvalidReceipt):
            fmt.completion_hash('{"error": null, "choices": [{"finish_reason": "stop"}], "score": NaN}')

        deep = "[" * 2000 + "]" * 2000
        with self.assertRaises(fmt.InvalidReceipt):
            fmt.completion_hash(deep)

    def test_parse_line_rejects_nonfinite_deep_json_and_uncalled_phase_activity(self):
        with self.assertRaises(fmt.InvalidReceipt):
            fmt.parse_line("startup-receipt {}")

        deep = fmt.PREFIX + (b"[" * 2000) + (b"]" * 2000)
        with self.assertRaises(fmt.InvalidReceipt):
            fmt.parse_line(deep)

        nan_rec = make_record()
        nan_rec["extra"] = float("nan")
        with self.assertRaises(fmt.InvalidReceipt):
            fmt.parse_line(fmt.PREFIX + json.dumps(nan_rec, allow_nan=True).encode())

        started_zero_calls = make_record()
        started_zero_calls["startup"]["phases"][-2]["start_ns"] = 5
        with self.assertRaises(fmt.InvalidReceipt):
            fmt.parse_line(to_line(started_zero_calls))

        ready_with_completion_calls = make_record("ready")
        ready_with_completion_calls["startup"]["phases"][-1].update(calls=1, total_ns=5)
        with self.assertRaisesRegex(fmt.InvalidReceipt, "^Ready contains a completion$"):
            fmt.parse_line(to_line(ready_with_completion_calls))

    def test_paired_requires_ready_event_and_valid_digest(self):
        done = make_record("first_completion")
        with self.assertRaisesRegex(fmt.InvalidReceipt, "ready event"):
            fmt.paired(done, done, "a" * 64)

        ready = make_record("ready")
        bad_done = make_record("first_completion")
        bad_done["token_sha256"] = "not-a-sha"
        with self.assertRaises(fmt.InvalidReceipt):
            fmt.paired(ready, bad_done, "not-a-sha")

        with self.assertRaises(fmt.InvalidReceipt):
            fmt.paired({}, done, "a" * 64)


if __name__ == "__main__":
    unittest.main()
