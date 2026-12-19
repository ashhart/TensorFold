"""Hardening regression tests for bench_cache_agents JSON depth, SSE, URL, and atomic output guards."""
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_cache_agents as bench


class _BytesResponse:
    def __init__(self, payload: bytes, status: int = 200):
        self._buf = io.BytesIO(payload)
        self.status = status

    def read(self, size=-1):
        return self._buf.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class _StreamResponse:
    def __init__(self, lines):
        self._buf = io.BytesIO(b"".join(lines))

    def readline(self, size=-1):
        return self._buf.readline(size)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class BenchCacheAgentsHardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_load_enforces_preparse_depth_finite_floats_unique_keys_and_file_bounds(self):
        limit = bench._MAX_RECEIPT_JSON_DEPTH
        self.assertLess(limit, 500)
        deep = self.root / "deep.json"
        deep.write_text('{"a":' + "[" * limit + "0" + "]" * limit + "}", encoding="utf-8")
        with (
            mock.patch.object(json, "loads", side_effect=AssertionError("json.loads must not run on deep JSON")),
            self.assertRaisesRegex(ValueError, "deeply_nested_json"),
        ):
            bench.load(deep)

        at_limit = self.root / "limit.json"
        at_limit.write_text('{"a":' + "[" * (limit - 1) + "0" + "]" * (limit - 1) + "}", encoding="utf-8")
        self.assertIsInstance(bench.load(at_limit), dict)

        brackets = "[" * 200 + '"]' * 200
        valid = self.root / "brackets.json"
        valid.write_text(json.dumps({"note": brackets}), encoding="utf-8")
        self.assertEqual(bench.load(valid)["note"], brackets)

        for name, payload in (
            ("overflow.json", '{"x": 1e309}'),
            ("dup.json", '{"x": 1, "x": 2}'),
        ):
            bad = self.root / name
            bad.write_text(payload, encoding="utf-8")
            with self.subTest(case=name), self.assertRaises(ValueError):
                bench.load(bad)

        with self.assertRaises(ValueError):
            bench.load(self.root)

        oversized = self.root / "big.json"
        oversized.write_text('{"k": "v"}', encoding="utf-8")
        with mock.patch.object(bench, "_MAX_RECEIPT_BYTES", 4), self.assertRaisesRegex(ValueError, "size_limit"):
            bench.load(oversized)

    def test_stream_enforces_sse_depth_line_cap_body_cycles_and_clamps_ttft(self):
        deep_line = b'data: {"choices":[],"x":' + b"[" * 128 + b"0" + b"]" * 128 + b"}\n\n"
        with (
            mock.patch.object(bench.urllib.request, "urlopen", return_value=_StreamResponse([deep_line, b"data: [DONE]\n"])),
            mock.patch.object(json, "loads", side_effect=AssertionError("json.loads must not run on deep SSE")),
        ):
            row, _ = bench.stream("http://127.0.0.1:8080", {"model": "m"}, 5.0, None)
        self.assertEqual(row["error"], "ValueError")

        brackets = "[" * 200 + '"]' * 200
        ok_lines = [
            b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": brackets}, "finish_reason": "stop"}]}).encode() + b"\n",
            b"data: " + json.dumps({"choices": [], "usage": {"prompt_tokens": 2, "completion_tokens": 1}}).encode() + b"\n",
            b"data: [DONE]\n",
        ]
        with (
            mock.patch.object(bench.urllib.request, "urlopen", return_value=_StreamResponse(ok_lines)),
            mock.patch.object(bench.time, "perf_counter", side_effect=[10.0, 9.9, 9.95, 9.95]),
        ):
            row_ok, msg = bench.stream("http://127.0.0.1:8080", {"model": "m"}, 5.0, None)
        self.assertIsNone(row_ok["error"])
        self.assertEqual(msg["content"], brackets)
        self.assertEqual(row_ok["ttft_s"], 0.0)

        dup_line = b'data: {"choices":[],"a":1,"a":2}\n'
        with mock.patch.object(bench.urllib.request, "urlopen", return_value=_StreamResponse([dup_line, b"data: [DONE]\n"])):
            row_dup, _ = bench.stream("http://127.0.0.1:8080", {"model": "m"}, 5.0, None)
        self.assertEqual(row_dup["error"], "ValueError")

        long_line = b"data: " + b"a" * 32 + b"\n"
        with (
            mock.patch.object(bench, "_MAX_SSE_LINE_BYTES", 16),
            mock.patch.object(bench.urllib.request, "urlopen", return_value=_StreamResponse([long_line])),
        ):
            row_long, _ = bench.stream("http://127.0.0.1:8080", {"model": "m"}, 5.0, None)
        self.assertEqual(row_long["error"], "ValueError")

        cyclic = {}
        cyclic["self"] = cyclic
        with self.assertRaisesRegex(ValueError, "deeply_nested_body"):
            bench.stream("http://127.0.0.1:8080", cyclic, 5.0, None)

    def test_validate_base_and_cli_preflight_and_atomic_output(self):
        for bad_url in (
            " http://127.0.0.1:8080",
            "http://127.0.0.1:8080\n",
            "http://127.0.0.1:0",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:8080?",
            "http://127.0.0.1:8080#",
            "http://127.0.0.1\\bad",
        ):
            with self.subTest(url=bad_url), self.assertRaisesRegex(ValueError, "invalid_base_url"):
                bench._validate_base(bad_url)

        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as bad_model:
                bench.main(["run", "http://127.0.0.1:8080", "bad\nmodel", "--trace", "agent_loops"])
            self.assertEqual(bad_model.exception.code, 2)

        a = self.root / "a.json"
        b = self.root / "b.json"
        a.write_text('{"k": 1}', encoding="utf-8")
        b.write_text('{"k": 2}', encoding="utf-8")
        with (
            mock.patch.object(bench, "load", side_effect=AssertionError("load must not run on aliased output")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as aliased:
                bench.main(["compare", str(a), str(b), "--output", str(a)])
            self.assertEqual(aliased.exception.code, 2)

        out = self.root / "out.json"
        with contextlib.redirect_stdout(io.StringIO()):
            code = bench.main(["compare", str(a), str(b), "--output", str(out)])
        self.assertEqual(code, 2)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["error"], "invalid_comparison_receipt")
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_guarded_texts_and_setup_enforce_preparse_depth_and_allow_bracket_strings(self):
        client = bench._GuardedTexts("http://127.0.0.1:8080", "demo", 5.0, api_key="fixture-key")
        deep_tok = b'{"tokens":' + b"[" * 128 + b"0" + b"]" * 128 + b"}"
        with (
            mock.patch.object(bench.urllib.request, "urlopen", return_value=_BytesResponse(deep_tok)),
            mock.patch.object(json, "loads", side_effect=AssertionError("json.loads must not run on deep tokenizer JSON")),
            self.assertRaisesRegex(ValueError, "deeply_nested_json"),
        ):
            client.tokenize("hello")

        brackets = "[" * 200 + '"]' * 200
        seen_headers = []

        def fake_open(req, timeout=None):
            seen_headers.append((req.full_url, req.get_header("Authorization"), timeout))
            if req.full_url.endswith("/v1/models"):
                return _BytesResponse(b'{"data":' + b"[" * 129 + b"0" + b"]" * 129 + b"}")
            if req.full_url.endswith("/tokenize"):
                return _BytesResponse(deep_tok)
            raise AssertionError(req.full_url)

        args = types.SimpleNamespace(
            base="http://127.0.0.1:8080",
            model="demo",
            trace="agent_loops",
            conversations=1,
            rounds=2,
            prefix_tokens=8,
            tokens=2,
            seed=7,
            timeout=5.0,
        )
        with (
            mock.patch.object(bench.urllib.request, "urlopen", side_effect=fake_open),
            mock.patch.object(json, "loads", side_effect=AssertionError("json.loads must not run on deep setup JSON")),
        ):
            report, qualified = bench.run(args, "fixture-key")
        self.assertFalse(qualified)
        self.assertEqual(report["setup_error"], "ValueError")
        self.assertEqual(report["rows"], [])
        self.assertEqual(seen_headers[0][1], "Bearer fixture-key")
        self.assertEqual(seen_headers[1][1], "Bearer fixture-key")

        ok_tok = json.dumps({"tokens": [1, 2, 3], "note": brackets}).encode("utf-8")
        with mock.patch.object(bench.urllib.request, "urlopen", return_value=_BytesResponse(ok_tok)):
            self.assertEqual(client.tokenize("hello"), [1, 2, 3])

        for label, payload, status in (
            ("dup_key", b'{"tokens":[1],"tokens":[2]}', 200),
            ("overflow_float", b'{"tokens":[1],"x":1e309}', 200),
            ("non_dict", b"[1, 2, 3]", 200),
            ("bad_status", b'{"tokens":[1]}', 503),
        ):
            with (
                self.subTest(case=label),
                mock.patch.object(bench.urllib.request, "urlopen", return_value=_BytesResponse(payload, status=status)),
                self.assertRaises(ValueError),
            ):
                client.tokenize("hello")

        with (
            mock.patch.object(bench, "_MAX_TOKENIZER_BYTES", 8),
            mock.patch.object(bench.urllib.request, "urlopen", return_value=_BytesResponse(b'{"tokens":[1,2,3]}')),
            self.assertRaisesRegex(ValueError, "too_large"),
        ):
            client.tokenize("hello")


if __name__ == "__main__":
    unittest.main()
