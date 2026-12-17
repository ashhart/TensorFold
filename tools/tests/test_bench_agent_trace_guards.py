"""Regression tests for bench_agent_trace validation, JSON safety, and schedule bounds."""
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_agent_trace as trace


class BenchAgentTraceGuardTests(unittest.TestCase):
    def test_digest_rejects_nonfinite_numbers(self):
        for bad in ({"x": float("nan")}, [float("inf")], {"y": float("-inf")}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                trace.digest(bad)

    def test_texts_init_and_post_guards(self):
        for bad_base in ("", "   ", 123, "file:///etc/passwd", "ftp://127.0.0.1:80",
                         "http://user:pass@127.0.0.1:8080", "http://127.0.0.1:8080?q=1", "http://127.0.0.1:8080#f"):
            with self.subTest(base=bad_base), self.assertRaises(ValueError):
                trace.Texts(bad_base, "m", 5.0)
        for bad_model in ("", "   ", None, 42):
            with self.subTest(model=bad_model), self.assertRaises(ValueError):
                trace.Texts("http://127.0.0.1:8080", bad_model, 5.0)
        for bad_timeout in (True, False, 0, -1, float("nan"), float("inf"), 10**400, "5"):
            with self.subTest(timeout=bad_timeout), self.assertRaises(ValueError):
                trace.Texts("http://127.0.0.1:8080", "m", bad_timeout)

        texts = trace.Texts("http://127.0.0.1:8080", "m", 5.0)
        with self.assertRaises(ValueError):
            texts.post("tokenize", {})
        with self.assertRaises(ValueError):
            texts.post("/tokenize", ["not-a-dict"])
        with self.assertRaises(ValueError):
            texts.post("/tokenize", {"prompt": float("nan")})

        for payload in (b'{"tokens": [NaN]}', b'{"tokens": Infinity}', b"[" * 1500 + b"]" * 1500):
            with self.subTest(payload=payload[:32]), \
                    patch("bench_agent_trace.urllib.request.urlopen", return_value=io.BytesIO(payload)), \
                    self.assertRaises(ValueError):
                texts.post("/tokenize", {"prompt": "hi"})

    def test_texts_text_rejects_invalid_count_label_and_stalled_tokenizer(self):
        texts = trace.Texts("http://127.0.0.1:8080", "m", 5.0)
        for bad_count in (0, -1, True, False, 1.5, "4"):
            with self.subTest(count=bad_count), self.assertRaises(ValueError):
                texts.text(bad_count)
        with self.assertRaises(ValueError):
            texts.text(4, label=123)

        calls = 0

        def stalled(_path, _body):
            nonlocal calls
            calls += 1
            return {"tokens": [1, 2]}

        with patch.object(texts, "post", side_effect=stalled), self.assertRaises(ValueError):
            texts.text(8, "stall")
        self.assertLessEqual(calls, 2)

    def test_prepare_schedule_and_requests_validate_settings_and_fixtures(self):
        texts = trace.Texts("http://127.0.0.1:8080", "m", 5.0)
        for bad in (
            "not-a-dict",
            {"trace": "unknown", "prefix_tokens": 8, "seed": 1},
            {"trace": "agent_loops", "prefix_tokens": True, "seed": 1},
            {"trace": "agent_loops", "prefix_tokens": 0, "seed": 1},
            {"trace": "agent_loops", "prefix_tokens": 8, "seed": False},
        ):
            with self.subTest(prepare=bad), self.assertRaises(ValueError):
                trace.prepare(texts, bad)

        for bad in (
            "not-a-dict",
            {"trace": "unknown", "conversations": 1, "rounds": 2},
            {"trace": "agent_loops", "conversations": True, "rounds": 2},
            {"trace": "agent_loops", "conversations": 0, "rounds": 2},
            {"trace": "agent_loops", "conversations": 1, "rounds": False},
            {"trace": "agent_loops", "conversations": 1, "rounds": 0},
            {"trace": "agent_cohorts", "conversations": 2, "rounds": 1},
            {"trace": "agent_edits", "conversations": 2, "rounds": 1},
        ):
            with self.subTest(schedule=bad), self.assertRaises(ValueError):
                list(trace.request_schedule(bad))

        valid_cohorts = {"trace": "agent_cohorts", "conversations": 1, "rounds": 2, "seed": 7}
        one_system = ([("sys0", {})], ["i0", "i1", "i2"], "g", ["o0"])
        with self.assertRaises(ValueError):
            list(trace.requests(valid_cohorts, one_system))
        empty_oneoffs = ([("sys0", {}), ("sys1", {})], ["i0", "i1", "i2"], "g", [])
        with self.assertRaises(ValueError):
            list(trace.requests(valid_cohorts, empty_oneoffs))


if __name__ == "__main__":
    unittest.main()
