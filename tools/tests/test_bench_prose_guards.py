"""Regression tests for JSON depth, URL, shape, overflow, and atomic-write guards in bench_prose.py."""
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
import bench_prose


def _fake_resp(raw: bytes):
    class Resp:
        def __init__(self, data: bytes):
            self._bio = io.BytesIO(data)

        def read(self, n: int = -1) -> bytes:
            return self._bio.read(n)

        def __iter__(self):
            return iter(self._bio)

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

    return Resp(raw)


class BenchProseGuardsTests(unittest.TestCase):
    def test_post_json_enforces_depth_finite_floats_unique_keys_object_root_and_url(self):
        deep_129 = (('{"a":' * 129) + "1" + ("}" * 129)).encode("utf-8")
        for label, payload in (
            ("deep_129", deep_129),
            ("nan", b'{"x": NaN}'),
            ("overflow_float", b'{"x": 1e309}'),
            ("dup_key", b'{"a": 1, "a": 2}'),
            ("list_root", b"[1, 2, 3]"),
            ("oversized", b"{" + (b" " * (bench_prose._MAX_JSON_BYTES + 4)) + b"}"),
        ):
            with (
                self.subTest(case=label),
                mock.patch.object(bench_prose.urllib.request, "urlopen", return_value=_fake_resp(payload)),
                self.assertRaises(ValueError),
            ):
                bench_prose.post_json("http://127.0.0.1:8888/v1/chat/completions", {"k": 1})

        nested_127 = json.loads(('{"a":' * 127) + "1" + ("}" * 127))
        ok_body = json.dumps({"meta": nested_127, "note": ('\\"[' * 100) + '\\\\"' + ("[" * 200)}).encode("utf-8")
        with mock.patch.object(bench_prose.urllib.request, "urlopen", return_value=_fake_resp(ok_body)):
            parsed = bench_prose.post_json("http://127.0.0.1:8888/v1/chat/completions", {"k": 1})
        self.assertIn("meta", parsed)

        with mock.patch.object(bench_prose.urllib.request, "urlopen", side_effect=AssertionError("no request")):
            for bad_url in ("file:///etc/passwd", "http://[::1", "http://acct@127.0.0.1:8888", "http://127.0.0.1:8888?q=1"):
                with self.subTest(url=bad_url), self.assertRaises(ValueError):
                    bench_prose.post_json(bad_url, {"k": 1})
            for bad_timeout in (True, 0, -5, float("nan"), 10**400):
                with self.subTest(timeout=bad_timeout), self.assertRaises(ValueError):
                    bench_prose.post_json("http://127.0.0.1:8888/v1/test", {"k": 1}, timeout=bad_timeout)
            with self.assertRaises(ValueError):
                bench_prose.post_json("http://127.0.0.1:8888/v1/test", {"x": float("nan")})

    def test_stream_chat_enforces_sse_depth_finite_floats_and_allows_bracket_strings(self):
        deep_line = b"data: " + (('{"a":' * 129) + "1" + ("}" * 129)).encode("utf-8") + b"\n\n"
        deep_tid_line = b"data: " + (('{"token_ids":' + '{"a":' * 128) + "1" + ("}" * 129)).encode("utf-8") + b"\n\n"
        overflow_line = b'data: {"choices": [{"index": 0, "delta": {"content": "hi"}}], "x": 1e309}\n\n'
        dup_line = b'data: {"choices": [], "choices": []}\n\n'
        for label, raw in (
            ("deep_129", deep_line),
            ("deep_token_ids", deep_tid_line),
            ("overflow_float", overflow_line),
            ("dup_key", dup_line),
        ):
            with (
                self.subTest(case=label),
                mock.patch.object(bench_prose.urllib.request, "urlopen", return_value=_fake_resp(raw)),
            ):
                row = bench_prose.stream_chat("http://127.0.0.1:8888/v1/chat/completions", {"model": "m"})
            self.assertFalse(row["accepted"])
            self.assertEqual(row["error"], "ValueError")

        bracket_text = ('\\"[' * 100) + '\\\\"' + ("[" * 200)
        valid_sse = (
            b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": bracket_text, "token_ids": [1, 2]}}]}).encode("utf-8") + b"\n\n"
            b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": " ok"}, "finish_reason": "stop"}]}).encode("utf-8") + b"\n\n"
            b"data: " + json.dumps({
                "choices": [],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}},
                "tensorfold": {"token_sha256": bench_prose.sha256_token_ids([1, 2])},
            }).encode("utf-8") + b"\n\n"
            b"data: [DONE]\n\n"
        )
        with mock.patch.object(bench_prose.urllib.request, "urlopen", return_value=_fake_resp(valid_sse)):
            ok_row = bench_prose.stream_chat("http://127.0.0.1:8888/v1/chat/completions", {"model": "m"})
        self.assertTrue(ok_row["accepted"])
        self.assertEqual(ok_row["token_ids"], [1, 2])

        with (
            mock.patch.object(bench_prose.urllib.request, "urlopen", side_effect=AssertionError("no request")),
            self.assertRaises(ValueError),
        ):
            bench_prose.stream_chat("http://[::1/v1/chat/completions", {"model": "m"})

    def test_book_traversal_numeric_overflow_and_malformed_shapes_guarded(self):
        for bad_name in ("", "../secret", "a/b", "a\\b", "bad\x00name"):
            with self.subTest(book=bad_name), self.assertRaises(ValueError):
                bench_prose.load_book("unused", bad_name)

        self.assertEqual(bench_prose._safe_median([1e308, 1e308]), 1e308)
        self.assertIsNone(bench_prose._safe_median([True, 10**400, float("nan")]))
        self.assertIsNone(bench_prose._safe_ratio(10**400, 1.0))
        self.assertIsNone(bench_prose._safe_ratio(1.0, 0.0))
        self.assertTrue(math.isfinite(bench_prose._safe_ratio(10.0, 2.0)))

        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "war_and_peace.txt").write_text("Long prose text. " * 200, encoding="utf-8")
            with (
                mock.patch.object(bench_prose, "post_json", return_value={"usage": ["bad"]}),
                self.assertRaises(ValueError),
            ):
                bench_prose.calibrate_stream_cpts("http://127.0.0.1:8888", td, 1)

            def fake_urlopen(req, timeout=10):
                url = req if isinstance(req, str) else req.full_url
                if url.endswith("/health"):
                    return _fake_resp((('{"a":' * 129) + "1" + ("}" * 129)).encode("utf-8"))
                body = json.loads(req.data.decode("utf-8"))
                if body.get("max_tokens") == 1:
                    return _fake_resp(json.dumps({"usage": {"prompt_tokens": 50}}).encode("utf-8"))
                return _fake_resp(json.dumps({"choices": ["bad-shape"], "usage": {"prompt_tokens": 50, "completion_tokens": 1}}).encode("utf-8"))

            with mock.patch.object(bench_prose.urllib.request, "urlopen", side_effect=fake_urlopen), contextlib.redirect_stdout(io.StringIO()):
                rep = bench_prose.run_distinct_long("http://127.0.0.1:8888", td, target_tokens=100, n_streams=1)
            self.assertFalse(rep["qualified"])
            self.assertIsNone(rep["observed_kv_resident_tokens"])

    def test_cli_url_output_guards_and_atomic_write(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "dir"
            out_dir.mkdir()
            bf16 = root / "bf16.json"
            fp8 = root / "fp8.json"
            bf16.write_text("{}", encoding="utf-8")
            fp8.write_text("{}", encoding="utf-8")

            for argv in (
                ["--mode", "distinct-long", "--url", "file:///etc/passwd"],
                ["--mode", "distinct-long", "--url", "http://[::1"],
                ["--mode", "distinct-long", "--model", "   "],
                ["--mode", "prose-loss-compare", "--bf16", str(bf16), "--fp8", str(fp8), "--output", str(out_dir)],
                ["--mode", "prose-loss-compare", "--bf16", str(bf16), "--fp8", str(fp8), "--output", str(bf16)],
            ):
                with (
                    self.subTest(argv=argv),
                    mock.patch.object(bench_prose.urllib.request, "urlopen", side_effect=AssertionError("no request")),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    bench_prose.main(argv)
                self.assertEqual(caught.exception.code, 2)

            out_file = root / "report.json"
            out_file.write_text("keep-existing\n", encoding="utf-8")
            with (
                mock.patch.object(bench_prose, "compare_prose_loss", return_value={"bad": float("nan")}),
                self.assertRaises(ValueError),
            ):
                bench_prose.main(["--mode", "prose-loss-compare", "--bf16", str(bf16), "--fp8", str(fp8), "--output", str(out_file)])
            self.assertEqual(out_file.read_text(encoding="utf-8"), "keep-existing\n")


if __name__ == "__main__":
    unittest.main()
