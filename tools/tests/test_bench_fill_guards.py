"""Regression guards for bench_fill JSON depth, overflow, URL, and atomic write checks."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_fill as fill


class _FakeResp:
    def __init__(self, body: bytes):
        self._buf = io.BytesIO(body)

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class BenchFillGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_numeric_and_gap_helpers_guard_overflow_booleans_and_malformed_pieces(self):
        self.assertIsNone(fill.seconds(10**400))
        self.assertIsNone(fill.seconds(True))
        self.assertFalse(fill._finite_number(10**400))
        self.assertIsNone(fill._elapsed(-1e308, 1e308))
        self.assertIsNone(fill._elapsed(10**400, 10**400 + 1))

        for bad_pieces in (
            "not-a-list",
            [(-1e308, 1), (1e308, 1)],
            [(10**400, 1), (10**400 + 1, 1)],
            [(True, 1), (False, 1)],
            [(0.0, 1), (float("nan"), 1)],
            [()],
        ):
            with self.subTest(bad_pieces=bad_pieces):
                self.assertEqual(fill.largest_gaps(bad_pieces), (None, None))

        out = fill.row(
            {"sent": -1e308, "pieces": [(1e308, 1)]},
            {"sent": 0.0, "completed": 10**400, "ttft_s": -1.0, "prefill_seconds": 10**400},
        )
        self.assertIsNone(out["reply_s"])
        self.assertIsNone(out["long_ttft_s"])
        self.assertIsNone(out["long_native_prefill_wall_s"])
        self.assertIsNone(out["both_done_s"])

        self.assertEqual(fill.native_mix([], True), {"reply_first": "invalid", "long_first": "invalid"})
        self.assertEqual(fill.native_mix("bad", 2048), {"reply_first": "invalid", "long_first": "invalid"})

        with self.assertRaisesRegex(ValueError, "lead_s"):
            fill.together(mock.Mock(), None, ({}, 1), ({}, 1), True)
        with self.assertRaisesRegex(ValueError, "lead_s"):
            fill.together(mock.Mock(), None, ({}, 1), ({}, 1), 10**400)

    def test_read_trace_enforces_depth_finite_floats_unique_keys_and_allows_bracket_strings(self):
        with self.assertRaisesRegex(ValueError, "offset"):
            fill.read_trace(self.root / "x.jsonl", True)
        with self.assertRaisesRegex(ValueError, "offset"):
            fill.read_trace(self.root / "x.jsonl", -1)

        deep = self.root / "deep.jsonl"
        deep.write_text('{"x":' + "[" * 130 + "0" + "]" * 130 + "}\n", encoding="utf-8")
        self.assertIsNone(fill.read_trace(deep, 0))

        for label, line in (
            ("nan", '{"x": NaN}\n'),
            ("inf", '{"x": Infinity}\n'),
            ("ovf", '{"x": 1e309}\n'),
            ("dup", '{"k": 1, "k": 2}\n'),
        ):
            with self.subTest(label=label):
                bad = self.root / f"{label}.jsonl"
                bad.write_text(line, encoding="utf-8")
                self.assertIsNone(fill.read_trace(bad, 0))

        ok = self.root / "ok.jsonl"
        brackets = "[" * 200 + '"]' * 200
        ok.write_text(json.dumps({"note": brackets}) + "\n", encoding="utf-8")
        self.assertEqual(fill.read_trace(ok, 0), [{"note": brackets}])

    def test_main_validates_url_tokenize_reply_depth_and_writes_output_atomically(self):
        corpus = self.root / "corpus.txt"
        corpus.write_text("hello world", encoding="utf-8")
        for bad_base in (
            "file:///etc/hosts",
            "http://[::1",
            "http://user:pass@127.0.0.1:8080",
            "http://127.0.0.1:0",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:8080?x=1",
        ):
            with (
                self.subTest(bad_base=bad_base),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                fill.main([bad_base, "m", "--corpus", str(corpus)])
            self.assertEqual(raised.exception.code, 2)

        deep_tok = ('{"tokens":[1,2],"x":' + "[" * 130 + "0" + "]" * 130 + "}").encode("utf-8")
        for label, raw in (
            ("deep", deep_tok),
            ("bool_ids", b'{"tokens":[true,false]}'),
            ("neg_id", b'{"tokens":[-1,2]}'),
            ("non_dict", b"[1,2]"),
        ):
            with (
                self.subTest(label=label),
                mock.patch.object(fill.urllib.request, "urlopen", return_value=_FakeResp(raw)),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                fill.main(["http://127.0.0.1:8080", "m", "--corpus", str(corpus), "--long", "2", "--reply", "2"])
            self.assertEqual(raised.exception.code, 1)

        out_path = self.root / "nested" / "fill.json"
        rec = {
            "sent": 0.0, "completed": 1.0, "pieces": [(0.2, 1), (0.8, 1)], "ttft_s": 0.2,
            "token_sha": "a" * 12, "token_sha256": "a" * 64, "cached_tokens": 0,
            "complete": True, "error": None, "tokens": 2,
            "prefill_seconds": 0.1, "time_to_first_token": 0.2, "prefill_widths": [2],
        }
        tok_ok = json.dumps({"tokens": [1, 2], "note": "[" * 200 + '"]' * 200}).encode("utf-8")
        with (
            mock.patch.object(fill.urllib.request, "urlopen", return_value=_FakeResp(tok_ok)),
            mock.patch.object(fill, "request", return_value=rec),
            mock.patch.object(fill, "together", return_value=(rec, rec)),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            fill.main([
                "http://127.0.0.1:8080/", "m", "--corpus", str(corpus),
                "--long", "2", "--reply", "2", "--lead", "0", "--output", str(out_path),
            ])
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertTrue(saved["cold"])
        self.assertTrue(saved["exact"])
        self.assertEqual(list(out_path.parent.glob(".*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
