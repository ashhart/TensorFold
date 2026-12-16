"""Regression tests for bench_cache_agents History, stream, load, and setup guards."""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_cache_agents as bench


class BenchCacheAgentsGuardTests(unittest.TestCase):
    def test_history_rejects_bool_index_and_malformed_delta_fields(self):
        for choice in (
            {"index": False, "delta": {"content": "hi"}},
            {"index": 0, "delta": "not-a-dict"},
            {"index": 0, "delta": ["not-a-dict"]},
            {"index": 0, "delta": {"content": 123}},
            {"index": 0, "delta": {"reasoning_content": [1]}},
            {"index": 0, "text": 99},
        ):
            with self.subTest(choice=choice), self.assertRaises(ValueError):
                bench.History().add(choice)

    def test_stream_rejects_non_http_scheme_invalid_timeout_and_nonfinite_body(self):
        with patch.object(bench.urllib.request, "urlopen") as urlopen:
            for base in ("file:///etc/passwd", "ftp://127.0.0.1:80", "http://user:pass@127.0.0.1:8080", ""):
                with self.subTest(base=base), self.assertRaises(ValueError):
                    bench.stream(base, {"model": "m"}, 5.0, None)
            for timeout in (True, False, 0, -1, float("nan"), float("inf"), 10**400):
                with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                    bench.stream("http://127.0.0.1:1", {"model": "m"}, timeout, None)
            with self.assertRaises(ValueError):
                bench.stream("http://127.0.0.1:1", {"model": "m", "x": float("nan")}, 5.0, None)
            urlopen.assert_not_called()

    def test_load_and_main_compare_handle_deep_nesting_and_non_dict_json(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            deep = root / "deep.json"
            deep.write_text("[" * 1500 + "]" * 1500, encoding="utf-8")
            arr = root / "arr.json"
            arr.write_text("[1, 2, 3]", encoding="utf-8")
            with self.assertRaises(ValueError):
                bench.load(deep)
            with self.assertRaises(ValueError):
                bench.load(arr)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = bench.main(["compare", str(deep), str(arr)])
            self.assertEqual(code, 2)
            self.assertEqual(json.loads(stdout.getvalue()), {"qualified": False, "error": "invalid_comparison_receipt"})

    def test_main_run_rejects_non_http_base_and_run_catches_discover_failure(self):
        with patch.object(bench.urllib.request, "urlopen") as urlopen, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as exc:
                bench.main(["run", "file:///etc/passwd", "m", "--trace", "agent_loops"])
            self.assertEqual(exc.exception.code, 2)
            urlopen.assert_not_called()

        args = types.SimpleNamespace(
            base="http://127.0.0.1:1", model="m", trace="agent_loops",
            conversations=1, rounds=2, prefix_tokens=8, tokens=2, seed=7, timeout=5.0,
        )
        with patch.object(bench.bench_thinking, "discover", side_effect=OSError("unreachable")):
            report, qualified = bench.run(args, None)
        self.assertFalse(qualified)
        self.assertEqual(report["setup_error"], "OSError")


if __name__ == "__main__":
    unittest.main()
