"""Model-free checks of the exact-length context probe's pass verdict."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_concurrent
import bench_xpu_context

CASE = {"name": "context-4", "kind": "completion", "prompt": [11, 12, 13, 14]}


def reply(pieces):
    chunks = [{"choices": [{"index": 0, "text": piece}]} for piece in pieces]
    chunks.append({"choices": [], "usage": {"prompt_tokens": 4, "completion_tokens": len(pieces),
                                            "prompt_tokens_details": {"cached_tokens": 0}},
                   "tensorfold": {"token_sha256": "c" * 64}})
    wire = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks)
    return io.BytesIO(wire + b"data: [DONE]\n\n")


class ObserveTests(unittest.TestCase):
    def observe(self, pieces):
        with patch.object(bench_concurrent.urllib.request, "urlopen", side_effect=lambda *a, **k: reply(pieces)):
            return bench_xpu_context.observe("http://127.0.0.1:8080", "fixture", CASE, len(pieces), 1, False)

    def test_reply_too_short_to_time_fails_instead_of_crashing(self):
        result = self.observe(["a", "b"])
        self.assertFalse(result["passed"])
        self.assertIsNone(result["requests"][0]["decode_tps"])
        self.assertEqual(result["requests"][0]["tokens"], 2)

    def test_observe_rejects_nonfinite_bool_and_short_run_counts(self):
        good = {"complete": True, "error": None, "token_sha256": "c" * 64, "tokens": 2,
                "prompt_tokens": 4, "cached_tokens": 0, "ttft_s": 0.5, "decode_tps": 10.0}
        bad_runs = (
            {**good, "ttft_s": float("inf")},
            {**good, "decode_tps": float("inf")},
            {**good, "ttft_s": True},
            {**good, "decode_tps": True},
            {**good, "cached_tokens": False},
            {**good, "complete": 1},
            {**good, "token_sha256": 123},
        )
        for bad in bad_runs:
            with self.subTest(bad=bad), \
                    patch.object(bench_concurrent, "together", return_value=[bad]), \
                    patch.object(bench_concurrent, "aggregates", return_value={"steady_overlap_s": 1.0}):
                result = bench_xpu_context.observe("http://127.0.0.1:8080", "fixture", CASE, 2, 1, False)
            self.assertFalse(result["passed"])

        with patch.object(bench_concurrent, "together", return_value=[good, good]), \
                patch.object(bench_concurrent, "aggregates", return_value={"steady_overlap_s": float("inf")}):
            result = bench_xpu_context.observe("http://127.0.0.1:8080", "fixture", CASE, 2, 2, False)
        self.assertFalse(result["passed"])

        with patch.object(bench_concurrent, "together", return_value=[good]), \
                patch.object(bench_concurrent, "aggregates", return_value={"steady_overlap_s": 1.0}):
            result = bench_xpu_context.observe("http://127.0.0.1:8080", "fixture", CASE, 2, 4, False)
        self.assertFalse(result["passed"])

    def test_main_handles_nonfinite_ttft_and_empty_requests(self):
        for fake in (
            {"passed": False, "requests": [{"ttft_s": float("inf"), "token_sha256": None}], "aggregate": {}},
            {"passed": False, "requests": [{"ttft_s": float("nan"), "token_sha256": None}], "aggregate": {}},
            {"passed": False, "requests": [], "aggregate": {}},
        ):
            with self.subTest(fake=fake), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "out.json"
                argv = ["bench_xpu_context.py", "http://127.0.0.1:1", "m", "--lengths", "4", "--output", str(out)]
                with patch.object(bench_xpu_context, "observe", return_value=fake), \
                        patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                    code = bench_xpu_context.main()
                self.assertEqual(code, 1)
                report = json.loads(out.read_text())
                self.assertIsNone(report["rows"][0]["prompt_tokens_per_cold_ttft"])


if __name__ == "__main__":
    unittest.main()
