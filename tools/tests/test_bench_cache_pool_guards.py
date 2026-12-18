"""Regression tests for bench_cache_pool reply validation, sample checks, and budget guards."""
import contextlib
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_cache_pool as pool_bench


def valid_response(**overrides):
    resp = {
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "6"}}],
        "tensorfold": {"token_ids": [10, 20]},
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 2,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    }
    resp.update(overrides)
    return resp


class BenchCachePoolGuardTests(unittest.TestCase):
    def test_record_rejects_nonfinite_values(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pool_bench.record(event="reply", seconds=bad)

    def test_request_rejects_malformed_responses_and_bool_or_string_ids(self):
        bad_responses = [
            "not-a-dict",
            valid_response(choices=[]),
            valid_response(choices="bad"),
            valid_response(choices=["not-a-dict"]),
            valid_response(choices=[{"finish_reason": "stop"}]),
            valid_response(choices=[{"finish_reason": "", "message": {"role": "assistant"}}]),
            valid_response(tensorfold=None),
            valid_response(tensorfold={"token_ids": "ab"}),
            valid_response(tensorfold={"token_ids": [True, 2]}),
            valid_response(tensorfold={"token_ids": [-1, 2]}),
            valid_response(tensorfold={"token_ids": [2**32, 2]}),
            valid_response(usage=None),
            valid_response(usage={"prompt_tokens": True, "completion_tokens": 2,
                                  "prompt_tokens_details": {"cached_tokens": 0}}),
            valid_response(usage={"prompt_tokens": 12, "completion_tokens": True,
                                  "prompt_tokens_details": {"cached_tokens": False}},
                           tensorfold={"token_ids": [10]}),
            valid_response(usage={"prompt_tokens": 12, "completion_tokens": 2, "prompt_tokens_details": None}),
        ]
        for resp in bad_responses:
            with self.subTest(resp=resp), \
                    patch.object(pool_bench.client, "exchange", return_value=resp), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(ValueError):
                pool_bench.request((None, Path("unused.sock"), 0.0), "a", "0-a")

    def test_sample_rejects_bool_reserved_mib_and_malformed_stat(self):
        for stat, expected in (
            ({"observed_reserved_mib": False}, 0),
            ({"observed_reserved_mib": True}, 1),
            ("not-a-dict", 0),
            ({}, 0),
        ):
            with self.subTest(stat=stat, expected=expected), \
                    patch.object(pool_bench.cache_pool, "status", return_value=stat), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    self.assertRaises(ValueError):
                pool_bench.sample(Path("unused-pool"), "closed", expected)

    def test_server_and_exercise_reject_invalid_budgets_variants_and_rounds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            logs = root / "logs"
            logs.mkdir()
            exe = root / "exe"
            exe.write_bytes(b"bin")
            for first, total in ((0, 192), (192, 192), (True, 192), (96, True), (-10, 192)):
                args = types.SimpleNamespace(exe=exe, model=root / "m", logs=logs, first_mib=first, fixed_total_mib=total)
                with self.subTest(first=first, total=total), \
                        patch.object(pool_bench.subprocess, "Popen") as popen, \
                        self.assertRaises(ValueError), \
                        pool_bench.server(args, root, None, "a", "bit217"):
                    pass
                popen.assert_not_called()

            for variants, rounds in ((["bit217"], 1), (["bit217", "bit245", "bit300"], 1),
                                     (["bit217", "bit245"], 0), (["bit217", "bit245"], True)):
                args = types.SimpleNamespace(
                    exe=exe, model=root / "m", logs=logs, shared=False,
                    first_mib=96, fixed_total_mib=192, variants=variants, rounds=rounds,
                )
                with self.subTest(variants=variants, rounds=rounds), self.assertRaises(ValueError):
                    pool_bench.exercise(args, root)


if __name__ == "__main__":
    unittest.main()
