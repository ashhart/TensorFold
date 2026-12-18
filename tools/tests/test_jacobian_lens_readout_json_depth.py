#!/usr/bin/env python3
"""Stdlib-only JSON nesting depth guard tests for tools/jacobian_lens_readout.py."""
import importlib.util, json, struct, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "jacobian_lens_readout.py"
SPEC = importlib.util.spec_from_file_location("jacobian_lens_readout", TOOL)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


def _nested_obj(depth):
    return '{"pad":' + "[" * (depth - 1) + "]" * (depth - 1) + "}"


class TestJacobianLensReadoutJsonDepth(unittest.TestCase):
    def test_depth_128_accepted_and_129_refused(self):
        ok_text = _nested_obj(128)
        self.assertEqual(MOD.json_depth(ok_text), 128)
        parsed = MOD.load_json_text(ok_text, "BadRecordingSummary", "0.json")
        self.assertIn("pad", parsed)

        bad_text = _nested_obj(129)
        self.assertEqual(MOD.json_depth(bad_text), 129)
        for category in ("BadRecordingSummary", "BadModelConfig", "BadShardIndex", "BadSafetensors"):
            with self.assertRaises(MOD.ReadoutError) as ctx:
                MOD.load_json_text(bad_text, category, "input.json")
            self.assertEqual(ctx.exception.category, category)
            self.assertIn("JSON nesting depth 129 exceeds 128", str(ctx.exception))

    def test_brackets_and_escapes_inside_strings_ignored(self):
        inner_brackets = "[" * 256 + "{" * 256 + "}" * 256 + "]" * 256
        payload = {
            "a": inner_brackets,
            "b": '"' + "[" * 200 + '\\"',
            "c": "trailing\\",
            "d": 'combo\\"' + "{" * 200,
        }
        text = json.dumps(payload)
        self.assertEqual(MOD.json_depth(text), 1)
        obj = MOD.load_json_text(text, "BadModelConfig", "config.json")
        self.assertEqual(obj, payload)

    def test_unterminated_strings_and_trailing_backslash_fail_closed(self):
        for raw in ('{"a": "unterminated', '{"a": "' + "[" * 200 + "\\"):
            self.assertEqual(MOD.json_depth(raw), 1)
            with self.assertRaises(MOD.ReadoutError) as ctx:
                MOD.load_json_text(raw, "BadModelConfig", "broken.json")
            self.assertEqual(ctx.exception.category, "BadModelConfig")
            self.assertIn("invalid JSON", str(ctx.exception))

    def test_extreme_depth_200000_refused_without_recursion_error(self):
        deep = _nested_obj(200000)
        with self.assertRaises(MOD.ReadoutError) as ctx:
            MOD.load_json_text(deep, "BadRecordingSummary", "deep.json")
        self.assertEqual(ctx.exception.category, "BadRecordingSummary")
        self.assertIn("JSON nesting depth 200000 exceeds 128", str(ctx.exception))

    def test_safetensors_header_depth_202_refused(self):
        header = ('{"__metadata__":' + "[" * 201 + "]" * 201 + "}").encode("utf-8")
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "deep.safetensors"
            bad_path.write_bytes(struct.pack("<Q", len(header)) + header)
            with self.assertRaises(MOD.ReadoutError) as ctx:
                MOD.SafetensorFile(bad_path)
            self.assertEqual(ctx.exception.category, "BadSafetensors")
            self.assertIn("JSON nesting depth 202 exceeds 128", str(ctx.exception))

            ok_hdr = json.dumps({"__metadata__": {"note": "[" * 250 + "\\"}}).encode("utf-8")
            ok_path = Path(tmp) / "ok.safetensors"
            ok_path.write_bytes(struct.pack("<Q", len(ok_hdr)) + ok_hdr)
            sf = MOD.SafetensorFile(ok_path)
            try:
                self.assertEqual(sf.metadata["note"], "[" * 250 + "\\")
            finally:
                sf.close()

    def test_read_json_file_enforces_depth_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            ok_file = Path(tmp) / "ok.json"
            ok_file.write_text(_nested_obj(128), encoding="utf-8")
            self.assertIn("pad", MOD.read_json_file(ok_file, "BadShardIndex"))

            bad_file = Path(tmp) / "bad.json"
            bad_file.write_text(_nested_obj(129), encoding="utf-8")
            with self.assertRaises(MOD.ReadoutError) as ctx:
                MOD.read_json_file(bad_file, "BadShardIndex")
            self.assertEqual(ctx.exception.category, "BadShardIndex")
            self.assertIn("JSON nesting depth 129 exceeds 128", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
