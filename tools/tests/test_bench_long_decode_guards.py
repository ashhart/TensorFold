"""Regression tests for JSON depth, overflow median, URL, and atomic-write guards in bench_long_decode.py."""
import contextlib
import io
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_long_decode as bld


def _good_row(sha="a" * 64, output="c" * 64, cached=100, t=0.0, tps=120.0):
    return {
        "complete": True,
        "tokens": 4,
        "cache_state": "reused",
        "cached_tokens": cached,
        "token_sha": sha[:12],
        "token_sha256": sha,
        "output_sha256": output,
        "tool_sha256": None,
        "error": None,
        "temperature": t,
        "decode_tps": tps,
    }


class BenchLongDecodeGuardsTests(unittest.TestCase):
    def test_compare_file_enforces_iterative_depth_finite_floats_and_unique_keys(self):
        _, fixture_sha = bld.fixture(2, 1234)
        deep_129 = ('{"a":' * 129) + "1" + ("}" * 129)
        deep_ok = json.loads(('{"a":' * 126) + "1" + ("}" * 126))
        bracket_doc = {
            "fixture_sha256": fixture_sha,
            "requested_reply_tokens": 4,
            "rows": [_good_row()],
            "meta": deep_ok,
            "note": ('\\"[' * 100) + '\\\\"' + ("[" * 200),
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for label, content in (
                ("deep_129", deep_129),
                ("nan_const", '{"fixture_sha256": "' + fixture_sha + '", "x": NaN}'),
                ("overflow_float", '{"fixture_sha256": "' + fixture_sha + '", "x": 1e309}'),
                ("dup_key", '{"fixture_sha256": "a", "fixture_sha256": "' + fixture_sha + '"}'),
            ):
                bad = root / f"{label}.json"
                bad.write_text(content, encoding="utf-8")
                with (
                    self.subTest(case=label),
                    mock.patch.object(bld.bench, "stream") as stream_mock,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    bld.main([
                        "http://127.0.0.1:8080", "demo", "--context-words", "2",
                        "--tokens", "4", "--reps", "1", "--compare-file", str(bad),
                    ])
                self.assertEqual(caught.exception.code, 2)
                stream_mock.assert_not_called()

            good = root / "good.json"
            good.write_text(json.dumps(bracket_doc), encoding="utf-8")
            runs = [
                {"complete": True, "error": None},
                _good_row(tps=125.0),
            ]
            stdout = io.StringIO()
            with (
                mock.patch.object(bld.bench, "stream", side_effect=runs),
                mock.patch.object(bld, "receipt", side_effect=lambda r, _phase: r),
                contextlib.redirect_stdout(stdout),
            ):
                code = bld.main([
                    "http://127.0.0.1:8080", "demo", "--context-words", "2",
                    "--tokens", "4", "--reps", "1", "--compare-file", str(good),
                ])
            self.assertEqual(code, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertTrue(parsed["qualified"])
            self.assertTrue(parsed["equal_reference"])

    def test_median_tps_avoids_pair_sum_overflow_and_fixture_guards_types(self):
        rows = [_good_row(tps=1e308), _good_row(tps=1e308)]
        med = bld.median_tps(rows, 0.0)
        self.assertIsNotNone(med)
        self.assertTrue(math.isfinite(med))
        self.assertEqual(med, 1e308)

        for bad_count, bad_seed in ((True, 1), (0, 1), (-1, 1), (2, True), (2, "1")):
            with self.subTest(count=bad_count, seed=bad_seed), self.assertRaises(ValueError):
                bld.fixture(bad_count, bad_seed)
        for bad_count, bad_state in ((True, 1), (-1, 1), (1, False)):
            with self.subTest(words_count=bad_count, state=bad_state), self.assertRaises(ValueError):
                bld.words(bad_count, bad_state)

    def test_cli_url_model_temp_and_atomic_output_guards(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cmp_path = root / "cmp.json"
            cmp_path.write_text("{}", encoding="utf-8")
            out_dir = root / "dir"
            out_dir.mkdir()

            bad_argvs = (
                ["file:///etc/passwd", "demo", "--context-words", "2", "--tokens", "4", "--reps", "1"],
                ["http://[::1", "demo", "--context-words", "2", "--tokens", "4", "--reps", "1"],
                ["http://acct@127.0.0.1:8080", "demo", "--context-words", "2", "--tokens", "4", "--reps", "1"],
                ["http://127.0.0.1:8080?x=1", "demo", "--context-words", "2", "--tokens", "4", "--reps", "1"],
                ["http://127.0.0.1:8080", "   ", "--context-words", "2", "--tokens", "4", "--reps", "1"],
                ["http://127.0.0.1:8080", "demo", "--context-words", "2", "--tokens", "4", "--reps", "1", "--temperatures", "-0.1"],
                ["http://127.0.0.1:8080", "demo", "--context-words", "2", "--tokens", "4", "--reps", "1", "--output", str(out_dir)],
                ["http://127.0.0.1:8080", "demo", "--context-words", "2", "--tokens", "4", "--reps", "1", "--output", str(root / "missing" / "out.json")],
                ["http://127.0.0.1:8080", "demo", "--context-words", "2", "--tokens", "4", "--reps", "1", "--compare-file", str(cmp_path), "--output", str(cmp_path)],
            )
            for argv in bad_argvs:
                with (
                    self.subTest(argv=argv),
                    mock.patch.object(bld.bench, "stream") as stream_mock,
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    bld.main(argv)
                self.assertEqual(caught.exception.code, 2)
                stream_mock.assert_not_called()

            out_file = root / "report.json"
            out_file.write_text("existing-report\n", encoding="utf-8")
            bad_runs = [{"complete": True, "error": None}, {**_good_row(), "ttft_s": float("nan")}]
            with (
                mock.patch.object(bld.bench, "stream", side_effect=bad_runs),
                mock.patch.object(bld, "receipt", side_effect=lambda r, _phase: r),
                self.assertRaises(ValueError),
            ):
                bld.main([
                    "http://127.0.0.1:8080", "demo", "--context-words", "2",
                    "--tokens", "4", "--reps", "1", "--output", str(out_file),
                ])
            self.assertEqual(out_file.read_text(encoding="utf-8"), "existing-report\n")

            good_runs = [{"complete": True, "error": None}, _good_row(tps=1e308), _good_row(tps=1e308)]
            stdout = io.StringIO()
            with (
                mock.patch.object(bld.bench, "stream", side_effect=good_runs),
                mock.patch.object(bld, "receipt", side_effect=lambda r, _phase: r),
                contextlib.redirect_stdout(stdout),
            ):
                code = bld.main([
                    "http://127.0.0.1:8080", "demo", "--context-words", "2",
                    "--tokens", "4", "--reps", "2", "--output", str(out_file),
                ])
            self.assertEqual(code, 0)
            written = json.loads(out_file.read_text(encoding="utf-8"))
            self.assertEqual(written["decode_tps_median"]["0.0"], 1e308)


if __name__ == "__main__":
    unittest.main()
