"""Regression tests for tools/clef_e2e.py input, JSON, HTTP, and compare guards."""
import argparse
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import clef_e2e


class _FakeResp:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class ClefE2EGuardsTests(unittest.TestCase):
    def test_probabilities_rejects_booleans_and_large_integers(self):
        self.assertEqual(clef_e2e.probabilities("ok", [0.25, 0.75]), [0.25, 0.75])
        for bad in ([True, False], [False, True], [10**400], [0, 10**400]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                clef_e2e.probabilities("test", bad)

    def test_cmd_native_rejects_non_http_url_traversal_and_bad_responses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            records = root / "records"
            out = root / "out"
            records.mkdir()
            (records / "index.json").write_text(json.dumps({"records": [{"name": "rec_00"}]}))
            (records / "rec_00.json").write_text(json.dumps({"questions": {}}))

            args = argparse.Namespace(url="file:///etc/hosts", records=str(records), out=str(out))
            with mock.patch.object(clef_e2e.urllib.request, "urlopen") as open_mock:
                with self.assertRaises(SystemExit):
                    clef_e2e.cmd_native(args)
                open_mock.assert_not_called()

            for payload in (
                b'{"usage": {"input_tokens": 5}, "x": NaN}',
                b"[" * 140 + b"]" * 140,
                b'{"usage": {"input_tokens": true}}',
                b'{"answers": {}}',
            ):
                args = argparse.Namespace(url="http://127.0.0.1:8080", records=str(records), out=str(out))
                with (
                    self.subTest(payload=payload[:32]),
                    mock.patch.object(clef_e2e.urllib.request, "urlopen", return_value=_FakeResp(payload)),
                    self.assertRaises(SystemExit),
                ):
                    clef_e2e.cmd_native(args)
                self.assertFalse((out / "rec_00.json").exists())

            (records / "index.json").write_text(json.dumps({"records": [{"name": "../escape"}]}))
            args = argparse.Namespace(url="http://127.0.0.1:8080", records=str(records), out=str(out))
            with mock.patch.object(clef_e2e.urllib.request, "urlopen") as open_mock:
                with self.assertRaises(SystemExit):
                    clef_e2e.cmd_native(args)
                open_mock.assert_not_called()

    def _build_compare_fixture(self, root: Path):
        model = root / "model"
        records = root / "records"
        reference = root / "ref"
        native = root / "nat"
        for d in (model, records, reference, native):
            d.mkdir()
        (model / "joint_schema_model.py").write_text(
            "def systemone_answer(q, probs):\n"
            "    best = max(probs, key=lambda k: probs[k])\n"
            "    return {'type': q['type'], 'answer': best}\n"
        )
        index = []
        for b, (lo, _hi) in enumerate(clef_e2e.BUCKETS):
            for j in range(10):
                name = f"rec_{len(index):02d}"
                tokens = lo + j
                index.append({"name": name, "bucket": b, "target": tokens, "tokens": tokens})
                rec = {"model": "clef-flash", "questions": {"q0": {"type": "noul"}}}
                ans = {"type": "noul", "answer": "yes"}
                raw = {"q0": {"options": ["yes", "no"], "probs": [0.9, 0.1]}}
                ref_doc = {
                    "raw": raw,
                    "answer": {"model": "clef-flash", "answers": {"q0": ans}, "usage": {"input_tokens": tokens}},
                }
                nat_doc = {
                    "model": "clef-flash",
                    "answers": {"q0": ans},
                    "usage": {"input_tokens": tokens},
                    "raw": raw,
                }
                (records / f"{name}.json").write_text(json.dumps(rec))
                (reference / f"{name}.json").write_text(json.dumps(ref_doc))
                (native / f"{name}.json").write_text(json.dumps(nat_doc))
        (records / "index.json").write_text(json.dumps({"records": index}))
        return argparse.Namespace(
            records=str(records),
            reference=str(reference),
            native=str(native),
            model=str(model),
            report=None,
        )

    def test_cmd_compare_rejects_bool_bucket_list_raw_and_deep_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = self._build_compare_fixture(root)
            fake_rows = mock.Mock()
            fake_rows.lengths.return_value = [[lo + j for j in range(10)] for lo, _ in clef_e2e.BUCKETS]

            with mock.patch.object(clef_e2e, "rows_tool", return_value=fake_rows):
                with mock.patch.object(sys, "stdout", new=io.StringIO()):
                    self.assertEqual(clef_e2e.cmd_compare(args), 0)

                nat0 = root / "nat" / "rec_00.json"
                orig_nat0 = nat0.read_text()

                # List matching question IDs must be rejected instead of crashing with TypeError.
                bad_list = json.loads(orig_nat0)
                bad_list["raw"] = ["q0"]
                nat0.write_text(json.dumps(bad_list))
                with mock.patch.object(sys, "stdout", new=io.StringIO()), self.assertRaises(SystemExit):
                    clef_e2e.cmd_compare(args)

                # Mismatched options/probs length must fail before systemone_answer silently zips them.
                bad_len = json.loads(orig_nat0)
                bad_len["raw"]["q0"]["options"] = ["yes", "no", "extra"]
                nat0.write_text(json.dumps(bad_len))
                with mock.patch.object(sys, "stdout", new=io.StringIO()), self.assertRaises(SystemExit):
                    clef_e2e.cmd_compare(args)

                # Deeply nested JSON must fail deterministically across Python versions.
                nat0.write_text("[" * 140 + "]" * 140)
                with mock.patch.object(sys, "stdout", new=io.StringIO()), self.assertRaises(SystemExit):
                    clef_e2e.cmd_compare(args)

                nat0.write_text(orig_nat0)
                idx_path = root / "records" / "index.json"
                bad_idx = json.loads(idx_path.read_text())
                bad_idx["records"][0]["bucket"] = False
                idx_path.write_text(json.dumps(bad_idx))
                with mock.patch.object(sys, "stdout", new=io.StringIO()), self.assertRaises(SystemExit):
                    clef_e2e.cmd_compare(args)

    def test_cmd_records_loads_the_tokenizer_not_the_processor(self):
        # records only encodes text: a host without the checkpoint's processor stack (torchvision) must still build the pack.
        jsm = types.SimpleNamespace(
            encode_record=lambda tok, req: types.SimpleNamespace(input_ids=[0] * len(req["state"])))
        rows = types.SimpleNamespace(
            lengths=lambda: [[10]],
            WORDS=["alpha", "beta"],
            state_text=lambda rng, words: "x" * 50)
        tokenizer = types.SimpleNamespace(
            from_pretrained=lambda model: "the tokenizer")
        transformers = types.SimpleNamespace(AutoTokenizer=tokenizer)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "records"
            args = argparse.Namespace(model=str(Path(tmp) / "model"), out=str(out))
            with mock.patch.dict(sys.modules, {"transformers": transformers}), \
                 mock.patch.object(clef_e2e, "load", return_value=jsm), \
                 mock.patch.object(clef_e2e, "rows_tool", return_value=rows), \
                 mock.patch.object(sys, "stdout", new=io.StringIO()):
                clef_e2e.cmd_records(args)
            index = json.loads((out / "index.json").read_text())
            self.assertEqual(len(index["records"]), 1)
            self.assertEqual(index["records"][0]["tokens"], 10)
            req = json.loads((out / "rec_00.json").read_text())
            self.assertEqual(req["state"], "x" * 10)


if __name__ == "__main__":
    unittest.main()
