import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_transport_overlap as bench


class TransportOverlapTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        self.plan = {
            "schema": bench.SCHEMA, "mode": "1to0", "bytes": 4096, "messages": 8, "fixture_sha256": "b" * 64,
            "ranks": [{"label": name, "kind": "rc", "mtu": 4, "compute_units": 16, "output_sha256": output * 64}
                      for name, output in (("node-a", "c"), ("node-b", "d"))],
        }
        self.capture = {"plan_sha256": "a" * 64}
        for run, arm in enumerate(bench.ARMS):
            rows = []
            for index, expected in enumerate(self.plan["ranks"]):
                row = {"rank": index, "label": expected["label"]}
                offset = 1000 + index * 10_000 + run * 100
                if arm != "compute_only":
                    start = offset + (0 if arm == "transport_only" else 8)
                    end = start + ((30, 20)[index] if arm == "transport_only" else (36, 31)[index])
                    row["link"] = self.log(arm, index, start, end)
                if arm != "transport_only":
                    row["compute"] = {
                        "clock": "CLOCK_MONOTONIC", "fixture_sha256": self.plan["fixture_sha256"], "units": 16,
                        "output_sha256": expected["output_sha256"], "start_ns": offset,
                        "end_ns": offset + ((40, 45)[index] if arm == "compute_only" else (56, 50)[index]),
                    }
                rows.append(row)
            self.capture[arm] = {"run_id": arm, "ranks": rows}

    def log(self, arm, rank, start, end, *, received=None, footer="DONE", mtu=4, count=8):
        if received is None:
            received = 32768 if rank == 0 else 0
        path = self.directory / f"{arm}-{rank}.log"
        data = (f"PID 1\nCONNECTED kind=rc mtu={mtu} in_order=true ex_slots=4 raw_slots=4\nPOSTED\n"
                f"R bandwidth rank={rank} mode=1to0 bytes=4096 messages={count} received={received} "
                f"seconds=0.000 GB_s=1.000 Gb_s=8.00 start_ns={start} end_ns={end}\n{footer}\n").encode()
        path.write_bytes(data)
        return {"path": path.name, "sha256": hashlib.sha256(data).hexdigest()}

    def compare(self):
        return bench.qualify(self.plan, self.capture, "a" * 64, self.directory)

    def test_uses_slowest_rank_and_charges_compute_slowdown(self):
        result = self.compare()
        self.assertEqual(result["received_payload_bytes"], 32768)
        self.assertEqual(result["transfer_only_ns"], 30)
        self.assertEqual(result["compute_only_ns"], 45)
        self.assertEqual(result["compute_with_transfer_ns"], 56)
        self.assertEqual(result["compute_slowdown_ns"], 11)
        self.assertEqual(result["max_rank_combined_span_ns"], 56)
        self.assertEqual(result["modeled_net_saved_ns"], 19)
        self.assertEqual([r["overlap_ns"] for r in result["observations"]["concurrent"]], [36, 31])

    def test_output_mismatch_or_compute_workload_drift_fails(self):
        compute = self.capture["concurrent"]["ranks"][0]["compute"]
        for key, value in (("output_sha256", "0" * 64), ("units", True), ("clock", "wall")):
            with self.subTest(key=key):
                previous = compute[key]
                compute[key] = value
                with self.assertRaisesRegex(ValueError, "compute"):
                    self.compare()
                compute[key] = previous

    def test_no_simultaneous_local_work_fails_even_if_both_hosts_ran(self):
        compute = self.capture["concurrent"]["ranks"][1]["compute"]
        compute.update(start_ns=20000, end_ns=20010)
        with self.assertRaisesRegex(ValueError, "do not overlap"):
            self.compare()

    def test_wrong_link_evidence_fails(self):
        for kwargs, reason in (({"received": 32767}, "byte count"),
                               ({"count": 7}, "message"),
                               ({"mtu": 5}, "MTU"),
                               ({"footer": "R error phase=bandwidth\nDONE"}, "complete cleanly")):
            with self.subTest(control=kwargs):
                self.capture["concurrent"]["ranks"][0]["link"] = self.log("concurrent", 0, 1008, 1044, **kwargs)
                with self.assertRaisesRegex(ValueError, reason):
                    self.compare()

    def test_missing_or_swapped_ranks_fail(self):
        rows = self.capture["transport_only"]["ranks"]
        rows.reverse()
        with self.assertRaisesRegex(ValueError, "rank order"):
            self.compare()
        rows.pop()
        with self.assertRaisesRegex(ValueError, "both rank observations"):
            self.compare()

    def test_reused_compute_completion_is_rejected(self):
        standalone = self.capture["compute_only"]["ranks"][0]
        standalone["compute"] = self.capture["concurrent"]["ranks"][0]["compute"].copy()
        with self.assertRaisesRegex(ValueError, "arms overlap"):
            self.compare()

    def test_stale_or_altered_link_logs_fail(self):
        old = self.capture["transport_only"]["ranks"][0]["link"]
        row = self.capture["concurrent"]["ranks"][0]
        row["link"] = old
        with self.assertRaisesRegex(ValueError, "reused"):
            self.compare()
        row["link"] = {"sha256": "0" * 64, "path": old["path"]}
        with self.assertRaisesRegex(ValueError, "hash differs"):
            self.compare()

    def test_capture_must_bind_expected_plan(self):
        self.capture["plan_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "does not bind"):
            self.compare()
