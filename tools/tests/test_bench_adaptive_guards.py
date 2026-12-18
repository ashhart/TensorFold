"""Regression tests for bench_adaptive receipt validation and strict compare JSON loading."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_adaptive as bench


def sample_run(**overrides):
    base = {
        "prompt": "prose",
        "tokens": 16,
        "cached_tokens": 0,
        "prompt_tokens": 100,
        "complete": True,
        "token_sha256": "a" * 64,
        "output_sha256": "b" * 64,
        "ttft_s": 0.1,
        "decode_tps": 10.0,
        "finish_reasons": ["length"],
        "speculative": {"drafted": 0, "accepted": 0, "rounds": 0},
        "sent": 10.0,
        "first": 10.1,
        "last": 10.9,
        "completed": 11.0,
    }
    base.update(overrides)
    return base


class BenchAdaptiveGuardTests(unittest.TestCase):
    def test_receipt_rejects_malformed_finish_reasons_speculative_and_timestamps(self):
        meta = {"ids_sha256": "c" * 64, "rendered": 100, "body_sha256": "d" * 64}
        with self.assertRaises(ValueError):
            bench.receipt("not-a-dict", meta, "plain", 0, 9.0)
        with self.assertRaises(ValueError):
            bench.receipt(sample_run(), "not-a-dict", "plain", 0, 9.0)
        for bad_reasons in ("x", "stop", 1, {"a": "b"}, [123]):
            with self.subTest(finish_reasons=bad_reasons), self.assertRaises(ValueError):
                bench.receipt(sample_run(finish_reasons=bad_reasons), meta, "plain", 0, 9.0)
        for bad_spec in ("bad", [1], 42):
            with self.subTest(speculative=bad_spec), self.assertRaises(ValueError):
                bench.receipt(sample_run(speculative=bad_spec), meta, "plain", 0, 9.0)
        for bad_ts in (True, False, float("nan"), float("inf"), 10**400, "10.0"):
            with self.subTest(sent=bad_ts), self.assertRaises(ValueError):
                bench.receipt(sample_run(sent=bad_ts), meta, "plain", 0, 9.0)
        for bad_origin in (True, False, float("nan"), float("inf"), 10**400, "9.0"):
            with self.subTest(origin=bad_origin), self.assertRaises(ValueError):
                bench.receipt(sample_run(), meta, "plain", 0, bad_origin)

    def test_fixtures_rejects_non_dict_tokenize_response(self):
        texts = MagicMock()
        texts.text.side_effect = [("prefix text", {}), ("suffix text", {})]
        for bad in ([1, 2, 3], None, "bad"):
            texts.text.side_effect = [("prefix text", {}), ("suffix text", {})]
            texts.post.return_value = bad
            with self.subTest(response=bad), self.assertRaises(ValueError):
                bench.fixtures(texts)

    def test_main_compare_rejects_nonfinite_deep_and_non_dict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for label, text in (
                ("nan", '{"protocol": 1, "x": NaN}'),
                ("inf", '{"protocol": 1, "x": Infinity}'),
                ("deep", "[" * 1500 + "]" * 1500),
                ("array", "[1, 2, 3]"),
            ):
                p = root / f"{label}.json"
                p.write_text(text, encoding="utf-8")
                stderr = io.StringIO()
                with self.subTest(label=label), contextlib.redirect_stderr(stderr):
                    code = bench.main(["compare", str(p), str(p), str(p), str(p)])
                self.assertEqual(code, 1)
                self.assertIn("Adaptive benchmark failed", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
