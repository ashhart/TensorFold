"""Regression tests for JSON depth, URL, non-finite key, and type guards in bench_thinking.py."""
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_thinking


class BenchThinkingGuardsTests(unittest.TestCase):
    def test_discover_enforces_url_depth_finite_floats_unique_keys_and_allows_bracket_strings(self):
        unknown = {"thinking_switch": None, "thinking_applicable": None}
        with mock.patch.object(bench_thinking.urllib.request, "urlopen", side_effect=AssertionError("no request")):
            for bad_base in (
                "file:///etc/passwd",
                "http://[::1",
                "http://acct@127.0.0.1:8080",
                "http://127.0.0.1:8080?x=1",
                "http://127.0.0.1:8080\n",
                "",
            ):
                with self.subTest(base=bad_base):
                    self.assertEqual(bench_thinking.discover(bad_base, "fixture"), unknown)
            self.assertEqual(bench_thinking.discover("http://127.0.0.1:8080", ""), unknown)

        deep_129 = (('{"a":' * 129) + "1" + ("}" * 129)).encode("utf-8")
        overflow_doc = b'{"data": [{"id": "fixture", "capabilities": {"thinking_switch": true}, "x": 1e309}]}'
        dup_doc = b'{"data": [{"id": "fixture", "capabilities": {"thinking_switch": true, "thinking_switch": false}}]}'
        bad_utf8 = b"\xff\xfe"
        for label, payload in (
            ("deep_129", deep_129),
            ("overflow_float", overflow_doc),
            ("dup_key", dup_doc),
            ("bad_utf8", bad_utf8),
        ):
            with (
                self.subTest(case=label),
                mock.patch.object(bench_thinking.urllib.request, "urlopen", return_value=io.BytesIO(payload)),
            ):
                self.assertEqual(bench_thinking.discover("http://127.0.0.1:8080", "fixture"), unknown)

        nested_125 = json.loads(('{"a":' * 125) + "1" + ("}" * 125))
        ok_doc = json.dumps({
            "data": [{
                "id": "fixture",
                "capabilities": {"thinking_switch": True, "thinking_applicable": True},
                "meta": nested_125,
                "note": ('\\"[' * 100) + '\\\\"' + ("[" * 200),
            }]
        }).encode("utf-8")
        with mock.patch.object(bench_thinking.urllib.request, "urlopen", return_value=io.BytesIO(ok_doc)):
            self.assertEqual(
                bench_thinking.discover("http://127.0.0.1:8080", "fixture"),
                {"thinking_switch": True, "thinking_applicable": True},
            )

    def test_load_comparison_enforces_depth_finite_floats_unique_keys_and_allows_bracket_strings(self):
        deep_129 = ('{"a":' * 129) + "1" + ("}" * 129)
        deep_ok = json.loads(('{"a":' * 125) + "1" + ("}" * 125))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for label, payload in (
                ("deep_129", deep_129),
                ("overflow_float", '[{"prompt": "gpu-chat", "temperature": 1e309, "thinking": "off"}]'),
                ("dup_key", '[{"prompt": "gpu-chat", "thinking": "off", "thinking": "on"}]'),
            ):
                bad = root / f"{label}.json"
                bad.write_text(payload, encoding="utf-8")
                with self.subTest(case=label), self.assertRaises(ValueError):
                    bench_thinking.load_comparison(str(bad))

            with self.assertRaises(ValueError):
                bench_thinking.load_comparison("")

            good = root / "good.json"
            good.write_text(json.dumps({
                "cells": [{
                    "prompt": "gpu-chat",
                    "temperature": 0,
                    "streams": 1,
                    "thinking": "off",
                    "meta": deep_ok,
                    "note": ('\\"[' * 100) + '\\\\"' + ("[" * 200),
                }]
            }), encoding="utf-8")
            rows = bench_thinking.load_comparison(str(good))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["thinking"], "off")

    def test_nonfinite_keys_never_match_and_type_guards_reject_malformed_inputs(self):
        for bad_val in (float("nan"), float("inf"), float("-inf")):
            row = {"prompt": "gpu-chat-no-think", "temperature": bad_val, "streams": 1, "thinking": "off"}
            prev = [{"prompt": "gpu-chat", "temperature": bad_val, "streams": 1, "thinking": "different"}]
            with self.subTest(val=bad_val):
                self.assertNotIn("thinking_comparable", bench_thinking.comparison(row, prev))

        with self.assertRaises(ValueError):
            bench_thinking.configure("not-a-list", True)
        with self.assertRaises(ValueError):
            bench_thinking.configure(["not-a-dict"], True)
        with self.assertRaises(ValueError):
            bench_thinking.configure([{"kind": "chat"}], "bad-cap")
        with self.assertRaises(ValueError):
            bench_thinking.mode("not-a-dict")
        with self.assertRaises(ValueError):
            bench_thinking.request_off(None)
        with self.assertRaises(ValueError):
            bench_thinking.receipt([])
        with self.assertRaises(ValueError):
            bench_thinking.comparison("not-a-dict", [])
        with self.assertRaises(ValueError):
            bench_thinking.comparison({}, ["not-a-dict"])


if __name__ == "__main__":
    unittest.main()
