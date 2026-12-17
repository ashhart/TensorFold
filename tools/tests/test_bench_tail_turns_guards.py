"""Regression tests for JSON depth, overflow, cycle, URL, and atomic-write guards in bench_tail_turns.py."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_tail_turns as btt


def _row(state="reused", sha="a" * 64, output="c" * 64, ttft=0.1):
    return {
        "complete": True,
        "tokens": 4,
        "cache_state": state,
        "token_sha": sha[:12],
        "token_sha256": sha,
        "output_sha256": output,
        "tool_sha256": None,
        "error": None,
        "ttft_s": ttft,
    }


def _fixture_sha(messages=1, user_words=2, tail_words=2, turns=1, seed=1234):
    _, state = btt.conversation(messages, user_words, seed)
    sent = []
    for _ in range(turns + 1):
        text, state = btt.words(tail_words, state)
        sent.append(text)
    return hashlib.sha256(json.dumps([messages, user_words, seed, sent]).encode()).hexdigest()


class BenchTailTurnsGuardsTests(unittest.TestCase):
    def test_compare_file_enforces_depth_finite_floats_unique_keys_and_allows_bracket_strings(self):
        fsha = _fixture_sha(messages=1, user_words=2, tail_words=2, turns=1, seed=1234)
        deep_129 = ('{"a":' * 129) + "1" + ("}" * 129)
        deep_ok = json.loads(('{"a":' * 126) + "1" + ("}" * 126))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for label, content in (
                ("deep_129", deep_129),
                ("nan", '{"fixture_sha256": "' + fsha + '", "x": NaN}'),
                ("overflow_float", '{"fixture_sha256": "' + fsha + '", "x": 1e309}'),
                ("dup_key", '{"fixture_sha256": "x", "fixture_sha256": "' + fsha + '"}'),
            ):
                bad = root / f"{label}.json"
                bad.write_text(content, encoding="utf-8")
                with (
                    self.subTest(case=label),
                    mock.patch.object(btt.bench, "stream") as stream_mock,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    btt.main([
                        "http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2",
                        "--tail-words", "2", "--turns", "1", "--tokens", "4", "--compare-file", str(bad),
                    ])
                self.assertEqual(caught.exception.code, 2)
                stream_mock.assert_not_called()

            good = root / "good.json"
            good.write_text(json.dumps({
                "fixture_sha256": fsha,
                "rows": [_row("cold"), _row("reused")],
                "meta": deep_ok,
                "note": ('\\"[' * 100) + '\\\\"' + ("[" * 200),
            }), encoding="utf-8")
            stdout = io.StringIO()
            with (
                mock.patch.object(btt.bench, "stream", side_effect=[_row("cold"), _row("reused")]),
                mock.patch.object(btt, "receipt", side_effect=lambda r, _role: r),
                contextlib.redirect_stdout(stdout),
            ):
                code = btt.main([
                    "http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2",
                    "--tail-words", "2", "--turns", "1", "--tokens", "4", "--compare-file", str(good),
                ])
            self.assertEqual(code, 0)
            rep = json.loads(stdout.getvalue())
            self.assertTrue(rep["qualified"])
            self.assertTrue(rep["equal_reference"])

    def test_finite_nonneg_median_overflow_sanitize_cycles_and_fixture_types(self):
        self.assertFalse(btt._finite_nonneg(10**400))
        self.assertFalse(btt._finite_nonneg(-(10**400)))
        self.assertFalse(btt._finite_nonneg(True))
        self.assertEqual(btt._safe_median([1e308, 1e308]), 1e308)
        self.assertIsNone(btt._safe_median([10**400, float("nan"), -1.0]))

        deep = {}
        cur = deep
        for _ in range(1500):
            nxt = {}
            cur["a"] = nxt
            cur = nxt
        cur["v"] = float("nan")
        sanitized = btt._sanitize_json(deep)
        walk = sanitized
        for _ in range(1500):
            walk = walk["a"]
        self.assertIsNone(walk["v"])

        cyc = []
        cyc.append(cyc)
        with self.assertRaises(ValueError):
            btt._sanitize_json(cyc)

        for args in ((True, 2, 1), (0, 2, 1), (1, False, 1), (1, 2, True)):
            with self.subTest(conv=args), self.assertRaises(ValueError):
                btt.conversation(*args)
        for args in ((True, 1), (-1, 1), (1, False)):
            with self.subTest(words=args), self.assertRaises(ValueError):
                btt.words(*args)

    def test_cli_url_model_and_atomic_output_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cmp_path = root / "cmp.json"
            cmp_path.write_text("{}", encoding="utf-8")
            out_dir = root / "dir"
            out_dir.mkdir()

            for argv in (
                ["file:///etc/passwd", "demo", "--messages", "1", "--user-words", "2", "--tail-words", "2", "--turns", "1", "--tokens", "4"],
                ["http://[::1", "demo", "--messages", "1", "--user-words", "2", "--tail-words", "2", "--turns", "1", "--tokens", "4"],
                ["http://acct@127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2", "--tail-words", "2", "--turns", "1", "--tokens", "4"],
                ["http://127.0.0.1:8080", "   ", "--messages", "1", "--user-words", "2", "--tail-words", "2", "--turns", "1", "--tokens", "4"],
                ["http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2", "--tail-words", "2", "--turns", "1", "--tokens", "4", "--output", str(out_dir)],
                ["http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2", "--tail-words", "2", "--turns", "1", "--tokens", "4", "--output", str(root / "missing" / "out.json")],
                ["http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2", "--tail-words", "2", "--turns", "1", "--tokens", "4", "--compare-file", str(cmp_path), "--output", str(cmp_path)],
            ):
                with (
                    self.subTest(argv=argv),
                    mock.patch.object(btt.bench, "stream") as stream_mock,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    btt.main(argv)
                self.assertEqual(caught.exception.code, 2)
                stream_mock.assert_not_called()

            out_file = root / "report.json"
            out_file.write_text("existing-tail-report\n", encoding="utf-8")
            runs = [_row("cold", ttft=0.1), _row("reused", ttft=1e308), _row("reused", ttft=1e308)]
            stdout = io.StringIO()
            with (
                mock.patch.object(btt.bench, "stream", side_effect=runs),
                mock.patch.object(btt, "receipt", side_effect=lambda r, _role: r),
                contextlib.redirect_stdout(stdout),
            ):
                code = btt.main([
                    "http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2",
                    "--tail-words", "2", "--turns", "2", "--tokens", "4", "--output", str(out_file),
                ])
            self.assertEqual(code, 0)
            written = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(written["tail_ttft_median_s"], 1e308)

            out_file.write_text("keep-me\n", encoding="utf-8")
            cyc_row = _row("reused")
            cyc_row["loop"] = cyc_row
            with (
                mock.patch.object(btt.bench, "stream", side_effect=[_row("cold"), cyc_row]),
                mock.patch.object(btt, "receipt", side_effect=lambda r, _role: r),
                self.assertRaises(ValueError),
            ):
                btt.main([
                    "http://127.0.0.1:8080", "demo", "--messages", "1", "--user-words", "2",
                    "--tail-words", "2", "--turns", "1", "--tokens", "4", "--output", str(out_file),
                ])
            self.assertEqual(out_file.read_text(encoding="utf-8"), "keep-me\n")


if __name__ == "__main__":
    unittest.main()
