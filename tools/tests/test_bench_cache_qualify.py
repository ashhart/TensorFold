"""Focused qualification, receipt and CLI guard tests for tools/bench_cache.py."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_cache


def _row(phase="first", cache_state="cold", **overrides):
    base = {
        "phase": phase,
        "prompt_tokens": 8,
        "cached_tokens": 0 if cache_state == "cold" else 7,
        "tokens": 4,
        "cache_state": cache_state,
        "complete": True,
        "token_sha": "a" * 12,
        "token_sha256": "a" * 64,
        "output_sha256": "b" * 64,
        "error": None,
    }
    return {**base, **overrides}


class BenchCacheGuardTests(unittest.TestCase):
    def test_require_reuse_does_not_pass_vacuously_without_repeated_rows(self):
        first = _row("first", "cold")
        concurrent = _row("concurrent", "reused")
        self.assertFalse(bench_cache.qualify([first], require_reuse=True))
        self.assertFalse(bench_cache.qualify([first, concurrent], require_reuse=True))
        self.assertTrue(bench_cache.qualify([first, _row("repeated", "reused")], require_reuse=True))

    def test_qualify_rejects_malformed_shapes_and_non_integer_or_bool_fields(self):
        valid = _row()
        for bad_rows in (
            None,
            {},
            "first",
            [None],
            [{**valid, "tokens": True}],
            [{**valid, "tokens": -3}],
            [{**valid, "tokens": 1.5}],
            [{**valid, "tokens": "4"}],
            [{**valid, "complete": "yes"}],
            [{**valid, "complete": 1}],
            [{**valid, "output_sha256": "not-a-sha"}],
            [{**valid, "output_sha256": True}],
            [{**valid, "error": ""}],
            [{**valid, "error": False}],
        ):
            with self.subTest(bad_rows=bad_rows):
                self.assertFalse(bench_cache.qualify(bad_rows))

        missing_cache = dict(valid)
        missing_cache.pop("cache_state")
        self.assertFalse(bench_cache.qualify([missing_cache], require_cold=True))
        missing_phase = dict(valid)
        missing_phase.pop("phase")
        self.assertFalse(bench_cache.qualify([missing_phase], require_reuse=True))

    def test_expected_prompt_tokens_rejects_bool_and_float_coercion(self):
        self.assertFalse(bench_cache.qualify([_row(prompt_tokens=True)], expected=1))
        self.assertFalse(bench_cache.qualify([_row(prompt_tokens=8.0)], expected=8))
        self.assertFalse(bench_cache.qualify([_row(prompt_tokens=1)], expected=True))
        self.assertFalse(bench_cache.qualify([_row(prompt_tokens=8)], expected=0))
        self.assertTrue(bench_cache.qualify([_row(prompt_tokens=8)], expected=8))

    def test_receipt_requires_valid_output_digests_for_equal_first_output(self):
        ref = _row(output_sha256="not-a-sha")
        got = bench_cache.receipt(_row(output_sha256="not-a-sha"), "repeated", ref)
        self.assertIsNone(got["equal_first_output"])
        ok_ref = _row()
        ok_got = bench_cache.receipt(_row(), "repeated", ok_ref)
        self.assertTrue(ok_got["equal_first_output"])

    def test_cli_prompt_file_deep_nesting_exits_with_parser_error(self):
        with tempfile.TemporaryDirectory() as directory:
            prompt_file = Path(directory) / "deep.json"
            prompt_file.write_text("[" * 1500 + "]" * 1500, encoding="utf-8")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                with self.assertRaises(SystemExit) as raised:
                    bench_cache.main(["http://127.0.0.1:1", "fixture", "--prompt-file", str(prompt_file)])
            self.assertEqual(raised.exception.code, 2)
            self.assertIn("prompt file", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
