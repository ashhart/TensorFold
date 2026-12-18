"""Regression tests for JSON depth, float overflow, bucket typing, and encoding guards in draft_vocab_responses."""
import copy
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import draft_vocab_responses as dvr

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class DraftVocabResponsesGuardsTests(unittest.TestCase):
    def test_loads_rejects_deep_json_and_overflowing_floats_and_allows_brackets_in_strings(self):
        # Brackets inside quoted JSON strings must not trigger the depth guard.
        quoted = json.dumps({"note": "[" * 300 + "]" * 300})
        self.assertEqual(len(dvr.loads(quoted)["note"]), 600)

        for raw in ("[" * 129 + "]" * 129, '{"a":' * 129 + "1" + "}" * 129, '{"n": 1e309}', '{"n": -1e309}'):
            with self.subTest(raw=raw[:32]), self.assertRaises(ValueError):
                dvr.loads(raw)

        # Deep JSON in a manifest file must exit 2 via parser.error rather than crashing with RecursionError.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_manifest = root / "manifest.json"
            bad_manifest.write_text("[" * 2000 + "]" * 2000)
            receipts = root / "receipts.jsonl"
            receipts.write_text("")
            with mock.patch.object(sys, "stderr", new=io.StringIO()), self.assertRaises(SystemExit) as caught:
                dvr.main([str(bad_manifest), str(receipts), str(root / "out.json"), "--size", "1"])
            self.assertEqual(caught.exception.code, 2)

    def test_plan_rejects_unhashable_buckets_as_value_error(self):
        manifest = copy.deepcopy(dvr.read_manifest(FIXTURES / "proposal-vocab-manifest.json"))
        for bad_buckets in ([[]], [{"a": 1}]):
            manifest["buckets"] = bad_buckets
            with self.subTest(buckets=bad_buckets), self.assertRaises(ValueError):
                dvr.plan(manifest)

    def test_ids_sha_rejects_booleans_and_out_of_range_integers(self):
        for bad_ids in ([True], [False], [-1], [1 << 32], "123"):
            with self.subTest(ids=bad_ids), self.assertRaises(ValueError):
                dvr.ids_sha(bad_ids)

    def test_canonical_and_encoded_and_write_artifact_reject_non_finite_values(self):
        for bad in ({"x": float("nan")}, {"x": float("inf")}, {"x": float("-inf")}):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    dvr.canonical(bad)
                with self.assertRaises(ValueError):
                    dvr.encoded(bad)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "artifact.json"
            with self.assertRaises(ValueError):
                dvr.write_artifact(out, {"x": float("nan")})
            self.assertFalse(out.exists())
            self.assertEqual(list(root.glob(".proposal-vocab-*")), [])


if __name__ == "__main__":
    unittest.main()
