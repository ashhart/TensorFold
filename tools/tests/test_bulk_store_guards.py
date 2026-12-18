"""Regression guards for bulk_store bounds, resume verification, and append validation."""
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import bulk_json
from bulk_store import Ledger, Plan


def _item(index=0):
    return {
        "custom_id": f"req-{index}",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "fixture", "messages": [{"role": "user", "content": "hi"}]},
    }


class BulkStoreGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "input.jsonl"
        self.output = self.root / "output.jsonl"
        self.source.write_bytes(bulk_json.dumps(_item(0)) + b"\n" + bulk_json.dumps(_item(1)) + b"\n")

    def _plan(self):
        plan = Plan(self.source, self.root)
        self.addCleanup(plan.close)
        return plan

    def _ledger(self, plan, **kwargs):
        ledger = Ledger(self.output, plan, "http://127.0.0.1:8080", kwargs.pop("key", None),
                        kwargs.pop("max_bytes", 2048), **kwargs)
        self.addCleanup(ledger.close)
        return ledger

    def test_plan_cleans_temp_dir_on_connect_error_and_validates_row_index(self):
        before = set(self.root.iterdir())
        with (
            mock.patch.object(sqlite3, "connect", side_effect=sqlite3.OperationalError("boom")),
            self.assertRaises(sqlite3.OperationalError),
        ):
            Plan(self.source, self.root)
        self.assertEqual(set(self.root.iterdir()), before)

        plan = self._plan()
        for bad_index in (False, True, -1, 1.0, "0", None):
            with self.subTest(index=bad_index), self.assertRaises(ValueError):
                plan.row(bad_index)

    def test_ledger_init_rejects_invalid_bounds_and_metadata_before_creating_output(self):
        plan = self._plan()
        for bad_max in (0, -1, -5000, False, True, 1024.5, "1024", None):
            with self.subTest(max_bytes=bad_max), self.assertRaises(ValueError):
                Ledger(self.output, plan, "http://127.0.0.1:8080", None, bad_max)
            self.assertFalse(self.output.exists())

        for bad_base in ("", "   ", None, 123):
            with self.subTest(base=bad_base), self.assertRaises(ValueError):
                Ledger(self.output, plan, bad_base, None, 2048)
            self.assertFalse(self.output.exists())

        for bad_key in (123, True, []):
            with self.subTest(key=bad_key), self.assertRaises(ValueError):
                Ledger(self.output, plan, "http://127.0.0.1:8080", bad_key, 2048)
            self.assertFalse(self.output.exists())

        for kw in ({"resume": 1}, {"repair_tail": "yes"}):
            with self.subTest(kw=kw), self.assertRaises(ValueError):
                Ledger(self.output, plan, "http://127.0.0.1:8080", None, 2048, **kw)
            self.assertFalse(self.output.exists())

    def test_ledger_append_rejects_bool_index_bad_elapsed_and_invalid_outcomes(self):
        plan = self._plan()
        ledger = self._ledger(plan)
        ok_resp = {"status_code": 200, "body": {"ok": True}, "request_id": None}
        err_obj = {"code": "TimeoutError", "message": "timed out"}

        with self.assertRaises(ValueError):
            ledger.append(False, ok_resp, None, 0.1)
        for bad_elapsed in (True, False, -0.1, float("nan"), float("inf"), 10**400, "0.1", None):
            with self.subTest(elapsed=bad_elapsed), self.assertRaises(ValueError):
                ledger.append(0, ok_resp, None, bad_elapsed)
        for bad_pair in ((None, None), (ok_resp, err_obj), ("not-a-dict", None)):
            with self.subTest(pair=bad_pair), self.assertRaises(ValueError):
                ledger.append(0, bad_pair[0], bad_pair[1], 0.1)
        for bad_status in (True, 0, 99, 600, "200", None):
            with self.subTest(status=bad_status), self.assertRaises(ValueError):
                ledger.append(0, {"status_code": bad_status, "body": {}, "request_id": None}, None, 0.1)

        self.assertEqual(ledger.count, 0)
        self.assertEqual(self.output.read_bytes(), b"")
        ledger.append(0, ok_resp, None, 0.1)
        with self.assertRaises(ValueError):
            ledger.append(True, ok_resp, None, 0.1)
        self.assertEqual(ledger.count, 1)

    def test_ledger_verify_rejects_recursion_bad_id_overflow_elapsed_and_inconsistent_failure(self):
        plan = self._plan()
        ledger = self._ledger(plan)
        ledger.append(0, {"status_code": 500, "body": {"err": 1}, "request_id": None}, None, 0.2)
        ledger.close()
        original = json.loads(self.output.read_text())

        def write_signed(record):
            copy = {k: v for k, v in record.items() if k != "_sha256"}
            copy["_sha256"] = bulk_json.digest(copy)
            self.output.write_bytes(bulk_json.dumps(copy) + b"\n")

        self.output.write_bytes(b"[" * 10000 + b"]" * 10000 + b"\n")
        with self.assertRaises(ValueError):
            self._ledger(plan, resume=True)

        bad_id = dict(original, id="batch_req_forged_99")
        write_signed(bad_id)
        with self.assertRaises(ValueError):
            self._ledger(plan, resume=True)

        bad_elapsed = dict(original, elapsed_s=10**400)
        write_signed(bad_elapsed)
        with self.assertRaises(ValueError):
            self._ledger(plan, resume=True)

        inconsistent_http = dict(original, _failed=False)
        write_signed(inconsistent_http)
        with self.assertRaises(ValueError):
            self._ledger(plan, resume=True)

        inconsistent_err = dict(original, response=None, error={"code": "E"}, _failed=False)
        write_signed(inconsistent_err)
        with self.assertRaises(ValueError):
            self._ledger(plan, resume=True)


if __name__ == "__main__":
    unittest.main()
