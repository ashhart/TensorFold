"""Host measurement tests; fake native lines never qualify CUDA or model memory."""
import json
from pathlib import Path
import sys
import signal
from unittest import mock
import tempfile
import unittest

import memory_receipts as receipt


def fixture(rank=1):
    rows = []
    for i, phase in enumerate(["load_begin", "load_end", "cleanup_begin", "cleanup_end"]):
        rows.append({
            "schema": 1,
            "pid": 123,
            "rank": rank,
            "phase": phase,
            "reset": phase in {"load_begin", "cleanup_begin"},
            "monotonic_ns": i,
            "scope": "process_owned_cuda_buffers",
            "usage": {"device": 0, "host": 0, "peak": 20, "host_peak": 10},
        })
    return rows


def lines(rows):
    return "\n".join("TF_MEMORY " + json.dumps(row) for row in rows)


class Receipts(unittest.TestCase):
    def test_both_ranks_require_complete_lifecycle(self):
        for rank in [0, 1]:
            rows = fixture(rank)
            self.assertEqual(receipt.native_receipts(lines(rows), rank)["status"], "recorded")
            rows[2]["reset"] = False  # Existing non-Qwen cleanup receipts keep this boundary unreset.
            self.assertEqual(receipt.native_receipts(lines(rows), rank)["status"], "recorded")
            rows[2]["reset"] = True
            self.assertEqual(receipt.native_receipts(lines(rows[:-1]), rank)["status"], "unmeasured")
            rows[0]["reset"] = False
            self.assertEqual(receipt.native_receipts(lines(rows), rank)["status"], "unmeasured")

    def test_detailed_allocation_phases_are_ordered_inside_load_lifecycle(self):
        rows = fixture()
        details = [
            "embedding_begin", "embedding_allocated",
            "kernel_init_begin", "kernels_initialized",
            "weight_load_begin", "weights_loaded",
            "warmup_begin", "warmup_complete",
            "int8_init_begin", "int8_initialized",
            "vision_load_begin", "vision_loaded",
            "drafter_load_begin", "drafter_loaded",
            "host_kv_alloc_begin", "host_kv_allocated",
            "serving_admission_begin", "serving_admitted",
        ]
        for index, phase in enumerate(details, start=1):
            row = dict(rows[0], phase=phase, reset=phase.endswith("_begin") or phase == "host_kv_allocated", monotonic_ns=index)
            rows.insert(index, row)
        for index, row in enumerate(rows):
            row["monotonic_ns"] = index
        complete = receipt.native_receipts(lines(rows), 1)
        self.assertEqual(complete["status"], "recorded")
        self.assertIsNotNone(complete["startup_peak"])
        rows[1]["reset"] = False
        invalid_reset = receipt.native_receipts(lines(rows), 1)
        self.assertEqual(invalid_reset["status"], "unmeasured")
        self.assertIsNone(invalid_reset["startup_peak"])
        rows[1]["reset"] = True
        rows[2], rows[3] = rows[3], rows[2]
        for index, row in enumerate(rows):
            row["monotonic_ns"] = index
        out_of_order = receipt.native_receipts(lines(rows), 1)
        self.assertEqual(out_of_order["status"], "unmeasured")
        self.assertIsNone(out_of_order["startup_peak"])

    def test_missing_allocation_end_invalidates_startup_peak(self):
        rows = fixture()
        details = [
            "embedding_begin", "embedding_allocated",
            "kernel_init_begin", "kernels_initialized",
            "weight_load_begin", "weights_loaded",
        ]
        for index, phase in enumerate(details, start=1):
            rows.insert(index, dict(rows[0], phase=phase, reset=phase.endswith("_begin"), monotonic_ns=index))
        rows = [row for row in rows if row["phase"] != "weights_loaded"]
        for index, row in enumerate(rows):
            row["monotonic_ns"] = index

        got = receipt.native_receipts(lines(rows), 1)
        self.assertEqual(got["status"], "unmeasured")
        self.assertIsNone(got["startup_peak"])

    def test_on_demand_trainer_receipt_is_after_load_and_before_cleanup(self):
        rows = fixture()
        rows.insert(2, dict(rows[1], phase="trainer_init_begin", reset=True, monotonic_ns=2))
        rows.insert(3, dict(rows[1], phase="trainer_initialized", reset=False, monotonic_ns=3))
        rows.insert(4, dict(rows[1], phase="trainer_init_begin", reset=True, monotonic_ns=4))
        rows.insert(5, dict(rows[1], phase="trainer_initialized", reset=False, monotonic_ns=5))
        for index, row in enumerate(rows):
            row["monotonic_ns"] = index
        self.assertEqual(receipt.native_receipts(lines(rows), 1)["status"], "recorded")
        rows[2], rows[3] = rows[3], rows[2]
        for index, row in enumerate(rows):
            row["monotonic_ns"] = index
        self.assertEqual(receipt.native_receipts(lines(rows), 1)["status"], "unmeasured")

    def test_invalid_identity_clock_peak_and_missing_fields(self):
        self.assertEqual(receipt.native_receipts(lines(fixture()), 1, 999)["status"], "unmeasured")
        for key, value in [("rank", 0), ("monotonic_ns", None), ("scope", "physical")]:
            rows = fixture()
            rows[1][key] = value
            self.assertEqual(receipt.native_receipts(lines(rows), 1)["status"], "unmeasured")
        rows = fixture()
        rows[1]["usage"]["host_peak"] = -1
        self.assertEqual(receipt.native_receipts(lines(rows), 1)["status"], "unmeasured")
        self.assertEqual(receipt.native_receipts("TF_MEMORY {}", 1)["status"], "unmeasured")

    def test_resets_are_retained_as_separate_intervals(self):
        rows = fixture()
        rows[0]["usage"].update(device=2, host=3, peak=2, host_peak=3)
        rows[1]["usage"].update(device=4, host=5, peak=18, host_peak=16)
        rows.insert(2, dict(rows[1], phase="reset", reset=True))
        got = receipt.native_receipts(lines(rows), 1)
        self.assertEqual(got["status"], "recorded")
        self.assertEqual(got["rows"][2]["phase"], "reset")
        self.assertEqual(got["startup_peak"]["device_bytes"], 18)
        self.assertEqual(got["startup_peak"]["host_bytes"], 16)

    @unittest.skipUnless(sys.platform == "linux", "Linux capture validation")
    def test_invalid_interval_never_launches(self):
        with tempfile.TemporaryDirectory() as tmp:
            for interval in [0, -1, float("nan"), float("inf")]:
                output = Path(tmp) / "must-not-exist"
                with self.assertRaises(ValueError):
                    receipt.capture(["must-not-run"], 0, 2048, output, interval)
                self.assertFalse(output.exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux procfs/wait4 capture")
    def test_actual_child_memory_exit_and_missing_native_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "fresh"
            rc = receipt.capture([sys.executable, "-c", "x=bytearray(8000000); print(len(x))"], 1, 2048, output, .005)
            got = json.loads((output / "receipt.json").read_text())
            self.assertEqual(rc, 0)
            self.assertGreater(got["resident_peak"]["bytes"], 0)
            self.assertEqual(got["native"]["status"], "unmeasured")
            self.assertEqual(got["physical_footprint"]["status"], "unsupported")
            self.assertIsNone(got["physical_footprint"]["bytes"])
            self.assertLess(got["process_start_ns"], got["process_exit_ns"])
            with self.assertRaises(FileExistsError):
                receipt.capture(["unused"], 1, 2048, output, .1)

    @unittest.skipUnless(sys.platform == "linux", "Linux wait4 capture")
    def test_forwarding_is_disarmed_before_child_can_be_reaped(self):
        wait4 = receipt.os.wait4
        def reap(pid, flags):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
            return wait4(pid, flags)
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(receipt.os, "wait4", side_effect=reap):
                with mock.patch.object(receipt.os, "kill") as kill:
                    self.assertEqual(receipt.capture([sys.executable, "-c", "pass"], 0, 2048, Path(tmp) / "exit", .01), 0)
                    kill.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "Linux wait4 capture")
    def test_failed_child_cannot_record_qualified_native_result(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "failed"
            code = ("import os,json; rows=" + repr(fixture()) +
                    "; [row.update(pid=os.getpid()) for row in rows]; "
                    "[print('TF_MEMORY '+json.dumps(row)) for row in rows]; raise SystemExit(7)")
            self.assertEqual(receipt.capture([sys.executable, "-c", code], 1, 2048, output, .01), 7)
            report = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt.native_receipts((output / "process.log").read_text(), 1, report["pid"])["status"], "recorded")
            self.assertEqual(report["native"]["status"], "unmeasured")
            self.assertIsNone(report["native"]["startup_peak"])


if __name__ == "__main__":
    unittest.main()
