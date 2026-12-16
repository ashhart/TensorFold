"""Regression guards for living_weights_v2 Ledger JSON depth, types, and query filtering."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
from living_weights_v2.ledger import Ledger, LedgerError
from living_weights_v2.schema import Fact


def _fact() -> Fact:
    return Fact(
        subject="Ada",
        relation="city",
        answer="Leeds",
        text="Ada lives in Leeds.",
        evidence="profile",
        questions=("Where does Ada live?",),
        near_misses=("Where does Bob live?",),
    )


@unittest.skipUnless(os.name == "posix", "ledger privacy modes require POSIX")
class LivingWeightsV2LedgerGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "journal" / "ledger.sqlite3"
        self.ledger = Ledger(self.path)
        self.addCleanup(self.ledger.close)

    def test_finish_rejects_bool_entry_id_non_dict_nan_and_deep_receipts(self):
        entry_id = self.ledger.begin("m1", "manifest-1", _fact())
        self.assertEqual(entry_id, 1)

        with self.assertRaisesRegex(LedgerError, "positive integer"):
            self.ledger.finish(True, "committed", {})
        with self.assertRaisesRegex(LedgerError, "dict"):
            self.ledger.finish(entry_id, "committed", "not-a-dict")
        with self.assertRaisesRegex(LedgerError, "invalid receipt"):
            self.ledger.finish(entry_id, "committed", {"score": float("nan")})

        deep = {}
        cur = deep
        for _ in range(130):
            nxt = {}
            cur["a"] = nxt
            cur = nxt
        with self.assertRaisesRegex(LedgerError, "depth"):
            self.ledger.finish(entry_id, "committed", deep)

        very_deep: dict = {}
        cur = very_deep
        for _ in range(sys.getrecursionlimit() + 500):
            nxt: dict = {}
            cur["a"] = nxt
            cur = nxt
        try:
            with self.assertRaisesRegex(LedgerError, "depth"):
                self.ledger.finish(entry_id, "committed", very_deep)
        finally:
            cur = very_deep
            while "a" in cur:
                nxt = cur.pop("a")
                cur = nxt

        cyclic: dict = {}
        cyclic["self"] = cyclic
        try:
            with self.assertRaisesRegex(LedgerError, "depth"):
                self.ledger.finish(entry_id, "committed", cyclic)
        finally:
            cyclic.clear()

        self.ledger.finish(entry_id, "committed", {"note": "[" * 200 + '"]' * 200})
        rows = self.ledger.history("m1")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["receipt"]["note"], "[" * 200 + '"]' * 200)

    def test_begin_rejects_blank_model_or_manifest_and_history_handles_empty_model_filter(self):
        with self.assertRaisesRegex(LedgerError, "model"):
            self.ledger.begin("   ", "manifest-1", _fact())
        with self.assertRaisesRegex(LedgerError, "manifest_digest"):
            self.ledger.begin("m1", "", _fact())

        entry_id = self.ledger.begin("m1", "manifest-1", _fact())
        self.ledger.finish(entry_id, "committed", {"ok": True})
        self.assertEqual(self.ledger.history(""), [])
        self.assertEqual(len(self.ledger.history(None)), 1)
        with self.assertRaisesRegex(LedgerError, "string"):
            self.ledger.history(123)

    def test_retained_and_history_reject_corrupt_deep_non_finite_and_string_list_db_rows(self):
        entry_id = self.ledger.begin("m1", "manifest-1", _fact())
        self.ledger.finish(entry_id, "committed", {"ok": True})

        bad_facts = {
            "string_questions": json.dumps({
                "subject": "Ada", "relation": "city", "answer": "Leeds",
                "text": "t", "evidence": "e", "questions": "abc", "near_misses": ["x"],
            }),
            "deep_fact": '{"subject":"Ada","x":' + "[" * 130 + "0" + "]" * 130 + "}",
            "nan_fact": '{"subject":"Ada","relation":"city","answer":"Leeds","text":"t","evidence":"e","questions":["q"],"near_misses":["n"],"x":NaN}',
            "ovf_fact": '{"subject":"Ada","relation":"city","answer":"Leeds","text":"t","evidence":"e","questions":["q"],"near_misses":["n"],"x":1e309}',
        }
        for name, raw in bad_facts.items():
            with self.subTest(case=name):
                self.ledger.db.execute("UPDATE entries SET fact_json=? WHERE id=?", (raw, entry_id))
                self.ledger.db.commit()
                with self.assertRaises(LedgerError):
                    self.ledger.retained("m1")

        for name, raw in (
            ("deep_receipt", '{"x":' + "[" * 130 + "0" + "]" * 130 + "}"),
            ("nan_receipt", '{"x":NaN}'),
            ("ovf_receipt", '{"x":1e309}'),
            ("list_receipt", "[1,2]"),
        ):
            with self.subTest(case=name):
                self.ledger.db.execute("UPDATE entries SET receipt_json=? WHERE id=?", (raw, entry_id))
                self.ledger.db.commit()
                with self.assertRaises(LedgerError):
                    self.ledger.history("m1")


if __name__ == "__main__":
    unittest.main()
