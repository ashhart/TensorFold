"""Regression guards for serial_compare JSON depth, duplicate keys, uint32 bounds, and flags."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS / "looped_serial"))
import serial_compare

HEX_A = "a" * 64


def _valid_record(**extra):
    rec = {"prompt": 0, "prompt_tokens": 4, "tokens": [1, 2], "logit_sha256": [HEX_A, HEX_A]}
    rec.update(extra)
    return rec


class SerialCompareGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _write(self, name, line):
        path = self.root / name
        path.write_text(line + "\n", encoding="utf-8")
        return str(path)

    def test_load_rejects_deep_non_finite_and_duplicate_key_json_while_allowing_bracket_strings(self):
        good = self._write("good.jsonl", json.dumps(_valid_record(note="[" * 200 + '"]' * 200)))
        self.assertEqual(len(serial_compare.load(good)), 1)

        deep_line = json.dumps(_valid_record())[:-1] + ',"deep":' + "[" * 130 + "0" + "]" * 130 + "}"
        deep = self._write("deep.jsonl", deep_line)
        with self.assertRaisesRegex(ValueError, "depth"):
            serial_compare.load(deep)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(serial_compare.main([deep, good]), serial_compare.INVALID)

        for label, bad_num in (("nan", "NaN"), ("inf", "Infinity"), ("ovf", "1e309")):
            with self.subTest(label=label):
                line = json.dumps(_valid_record())[:-1] + f',"extra":{bad_num}}}'
                path = self._write(f"{label}.jsonl", line)
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    serial_compare.load(path)
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(serial_compare.main([path, good]), serial_compare.INVALID)

        dup_line = (
            '{"prompt":0,"prompt_tokens":4,"tokens":[1,2],'
            f'"logit_sha256":["{HEX_A}","{HEX_A}"],"tokens":[9,9]}}'
        )
        dup = self._write("dup.jsonl", dup_line)
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            serial_compare.load(dup)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(serial_compare.main([dup, good]), serial_compare.INVALID)

    def test_problems_rejects_out_of_range_uint32_counts_and_main_rejects_duplicate_flags(self):
        self.assertFalse(serial_compare.count(2**32))
        self.assertFalse(serial_compare.count(10**400))

        bad_tok = self._write("bad_tok.jsonl", json.dumps(_valid_record(tokens=[1, 2**32])))
        good = self._write("good2.jsonl", json.dumps(_valid_record()))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(serial_compare.main([bad_tok, good]), serial_compare.INVALID)

        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(
                serial_compare.main([good, good, "--expect-mismatch", "--expect-mismatch"]),
                serial_compare.INVALID,
            )


if __name__ == "__main__":
    unittest.main()
