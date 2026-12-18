"""Regression tests for JSON depth, float overflow, legacy family, and chip guards in evidence_capabilities."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence_capabilities as ec


class EvidenceCapabilitiesGuardsTests(unittest.TestCase):
    def _read_text(self, text: str):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "caps.json"
            path.write_text(text, encoding="utf-8")
            return ec.read_facts(path)

    def test_rejects_deep_json_deterministically_and_ignores_brackets_in_strings(self):
        # Brackets inside string values must not count toward nesting depth.
        safe = json.dumps({
            "schema": 1,
            "families": {},
            "backends": ["metal"],
            "chip": "Apple M4",
            "note": "[" * 250 + "]" * 250,
        })
        self.assertIn((None, "metal", "backend"), self._read_text(safe))

        deep_extra = '{"schema":1,"families":{},"backends":[],"extra":' + ("[" * 129) + ("]" * 129) + "}"
        with self.assertRaises(ec.CapabilitiesError):
            self._read_text(deep_extra)

    def test_rejects_overflowing_json_floats(self):
        for literal in ("1e309", "-1e309"):
            payload = '{"schema":1,"families":{},"backends":[],"extra":' + literal + "}"
            with self.subTest(literal=literal), self.assertRaises(ec.CapabilitiesError):
                self._read_text(payload)

    def test_legacy_rejects_falsy_family_fallback_and_conflicting_name(self):
        for entry in (
            {"family": "", "name": "qwen", "capabilities": [{"name": "decode"}]},
            {"family": [], "name": "qwen", "capabilities": [{"name": "decode"}]},
            {"family": False, "name": "qwen", "capabilities": [{"name": "decode"}]},
            {"family": "qwen", "name": "lfm3", "capabilities": [{"name": "decode"}]},
        ):
            with self.subTest(entry=entry), self.assertRaises(ec.CapabilitiesError):
                self._read_text(json.dumps([entry]))

        valid_both = [{"family": "qwen", "name": "qwen", "capabilities": [{"name": "decode"}]}]
        self.assertEqual(self._read_text(json.dumps(valid_both)), [("qwen", None, "decode")])
        valid_name = [{"name": "qwen", "capabilities": [{"name": "decode"}]}]
        self.assertEqual(self._read_text(json.dumps(valid_name)), [("qwen", None, "decode")])

    def test_rejects_trailing_space_chip_and_non_path_input(self):
        trailing = json.dumps({"schema": 1, "families": {}, "backends": [], "chip": "Apple M4   "})
        with self.assertRaises(ec.CapabilitiesError):
            self._read_text(trailing)

        for bad_path in (None, 123):
            with self.subTest(bad_path=bad_path), self.assertRaises(ec.CapabilitiesError):
                ec.read_facts(bad_path)


if __name__ == "__main__":
    unittest.main()
