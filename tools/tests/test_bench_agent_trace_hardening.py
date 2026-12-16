"""Regression tests for JSON depth, URL/path, bounds, and fixture shape guards in bench_agent_trace.py."""
import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_agent_trace as trace


class _StatusResponse(io.BytesIO):
    def __init__(self, payload, status=200):
        super().__init__(payload)
        self.status = status


class BenchAgentTraceHardeningTests(unittest.TestCase):
    def test_loads_object_enforces_iterative_depth_finite_floats_unique_keys_and_utf8(self):
        deep_129 = (('{"a":' * 129) + "1" + ("}" * 129)).encode("utf-8")
        deep_128 = (('{"a":' * 128) + "1" + ("}" * 128)).encode("utf-8")
        escaped_brackets = json.dumps({"note": ('\\"[' * 100) + '\\\\"' + ("[" * 200)}).encode("utf-8")

        self.assertIsInstance(trace._loads_object(deep_128), dict)
        self.assertEqual(trace._loads_object(escaped_brackets)["note"].count("["), 300)

        for label, payload in (
            ("deep_129", deep_129),
            ("overflow_float", b'{"x": 1e309}'),
            ("neg_overflow_float", b'{"x": -1e309}'),
            ("dup_key", b'{"tokens": [1], "tokens": [2]}'),
            ("bad_utf8", b"\xff\xfe"),
            ("list_root", b"[1, 2]"),
        ):
            with self.subTest(case=label), self.assertRaises(ValueError):
                trace._loads_object(payload)

    def test_base_url_model_path_status_and_tokenize_input_guards(self):
        for bad_base in (
            " http://127.0.0.1:8080",
            "http://127.0.0.1:8080 ",
            "http://127.0.0.1:0",
            "http://127.0.0.1:70000",
            "http://[::1",
            "http://127.0.0.1:8080\r\nX-Hdr: 1",
        ):
            with self.subTest(base=bad_base), self.assertRaises(ValueError):
                trace.Texts(bad_base, "model", 5.0)

        for bad_model in ("bad\rmodel", "bad\nmodel", "bad\x00model"):
            with self.subTest(model=bad_model), self.assertRaises(ValueError):
                trace.Texts("http://127.0.0.1:8080", bad_model, 5.0)

        texts = trace.Texts("http://127.0.0.1:8080", "model", 5.0)
        for bad_path in ("//127.0.0.1/tokenize", "/tokenize?q=1", "/tokenize#frag", "/../tokenize", "/tok\r\nen"):
            with self.subTest(path=bad_path), self.assertRaises(ValueError):
                texts.post(bad_path, {"prompt": "hi"})

        with patch("bench_agent_trace.urllib.request.urlopen", return_value=_StatusResponse(b'{"tokens":[1]}', status=500)), \
                self.assertRaises(ValueError):
            texts.post("/tokenize", {"prompt": "hi"})

        for bad_prompt in (None, 123, ["hi"], {"a": 1}):
            with self.subTest(prompt=bad_prompt), self.assertRaises(ValueError):
                texts.tokenize(bad_prompt)

    def test_digest_and_fixture_depth_size_and_shape_guards(self):
        deep = 1
        for _ in range(129):
            deep = [deep]
        with self.assertRaises(ValueError):
            trace.digest(deep)

        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaises(ValueError):
            trace.digest(cyclic)

        texts = trace.Texts("http://127.0.0.1:8080", "model", 5.0)
        with self.assertRaises(ValueError):
            texts.text(10**9)
        with self.assertRaises(ValueError):
            trace.prepare("not-a-client", {"trace": "agent_loops", "prefix_tokens": 16, "seed": 1})
        with self.assertRaises(ValueError):
            trace.prepare(texts, {"trace": "agent_loops", "prefix_tokens": 10**9, "seed": 1})

        settings = {"trace": "agent_loops", "conversations": 1, "rounds": 2, "seed": 7}
        for label, bad_fixtures in (
            ("str_system_entry", (["plain-string-not-pair"], ["a", "b", "c"], "g", ["o"])),
            ("int_system_text", ([(123, {})], ["a", "b", "c"], "g", ["o"])),
            ("non_str_initial", ([("sys", {})], ["a", 2, "c"], "g", ["o"])),
            ("non_str_oneoff", ([("sys", {})], ["a", "b", "c"], "g", [42])),
        ):
            with self.subTest(fixtures=label), self.assertRaises(ValueError):
                list(trace.requests(settings, bad_fixtures))


if __name__ == "__main__":
    unittest.main()
