"""Hardening regression tests for bench_prompt16_smallm_tokens JSON depth, URL, prior, and write guards."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import bench_prompt16_smallm_tokens as p16


class _BytesResponse:
    def __init__(self, payload: bytes):
        self._buf = io.BytesIO(payload)

    def read(self, size=-1):
        return self._buf.read(size)

    def readline(self, size=-1):
        return self._buf.readline(size)

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


class BenchPrompt16HardeningTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.source = self.root / "source.txt"
        self.source.write_bytes(b"alpha beta gamma delta epsilon zeta eta theta iota kappa\r\n")

    def test_tokenize_enforces_preparse_depth_strict_json_uint32_and_url_guards(self):
        deep = b'{"tokens":' + b"[" * 128 + b"0" + b"]" * 128 + b"}"
        with (
            mock.patch.object(p16.urllib.request, "urlopen", return_value=_BytesResponse(deep)),
            mock.patch.object(json, "loads", side_effect=AssertionError("json.loads must not run on deep JSON")),
            self.assertRaisesRegex(ValueError, "depth"),
        ):
            p16.tokenize("http://127.0.0.1:8080", "hello", None)

        brackets = "[" * 200 + '"]' * 200
        ok_resp = json.dumps({"tokens": [1, 2, 3], "note": brackets}).encode("utf-8")
        with mock.patch.object(p16.urllib.request, "urlopen", return_value=_BytesResponse(ok_resp)):
            self.assertEqual(p16.tokenize("http://127.0.0.1:8080", "hello", None), [1, 2, 3])

        for label, body in (
            ("overflow_float", b'{"tokens":[1],"x":1e309}'),
            ("dup_key", b'{"tokens":[1],"tokens":[2]}'),
            ("not_dict", b"[1, 2, 3]"),
            ("huge_tok", json.dumps({"tokens": [10**400]}).encode("utf-8")),
            ("bool_tok", b'{"tokens":[true]}'),
        ):
            with (
                self.subTest(case=label),
                mock.patch.object(p16.urllib.request, "urlopen", return_value=_BytesResponse(body)),
                self.assertRaises(ValueError),
            ):
                p16.tokenize("http://127.0.0.1:8080", "hello", None)

        for bad_url in ("file:///etc/passwd", "http://127.0.0.1:0", "http://user:pw@127.0.0.1:8080", "http://127.0.0.1:8080?x=1"):
            with (
                self.subTest(url=bad_url),
                mock.patch.object(p16.urllib.request, "urlopen") as urlopen,
                self.assertRaises(ValueError),
            ):
                p16.tokenize(bad_url, "hello", None)
                urlopen.assert_not_called()

    def test_make_prompts_validates_bounds_and_prior_structure(self):
        with self.assertRaises(ValueError):
            p16.make_prompts("http://127.0.0.1:8080", "src", [True], 1, None)
        with self.assertRaises(ValueError):
            p16.make_prompts("http://127.0.0.1:8080", "src", [4], True, None)

        for bad_prior in (
            {"prompts": "not-a-list"},
            {"prompts": [{"trial": 0, "rows": 4, "nonce": -1, "prompt_ids": [1, 2, 3, 4]}]},
            {"prompts": [{"trial": 0, "rows": 4, "nonce": 0, "prompt_ids": [1, 2, 3, 10**400]}]},
            {
                "prompts": [
                    {"trial": 0, "rows": 2, "nonce": 0, "prompt_ids": [1, 2]},
                    {"trial": 0, "rows": 2, "nonce": 1, "prompt_ids": [3, 4]},
                ]
            },
        ):
            with self.subTest(prior=bad_prior), self.assertRaises(ValueError):
                p16.make_prompts("http://127.0.0.1:8080", "src", [2], 1, None, prior=bad_prior)

    def test_cli_guards_baseline_depth_urls_metadata_output_alias_and_atomic_write(self):
        out = self.root / "out.json"
        deep_base = self.root / "deep_baseline.json"
        deep_base.write_text('{"x":' + "[" * 128 + "0" + "]" * 128 + "}", encoding="utf-8")

        base_args = [
            "candidate",
            "http://127.0.0.1:8080",
            "fixture-model",
            "--source",
            str(self.source),
            "--lengths",
            "2",
            "--repeats",
            "1",
            "--tokens",
            "2",
            "--baseline",
            str(deep_base),
            "--checkpoint",
            "ckpt",
            "--engine",
            "eng",
            "--gpu",
            "gpu",
            "--dispatch",
            "smallm",
            "--output",
            str(out),
        ]
        with (
            mock.patch.object(json, "loads", side_effect=AssertionError("json.loads must not run on deep baseline")),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exited:
                p16.main(base_args)
            self.assertEqual(exited.exception.code, 2)

        for override in (
            (1, "file:///etc/passwd"),
            (2, "bad\nmodel"),
            (14, "bad\x07ckpt"),
            (22, str(self.source)),
        ):
            mutated = list(base_args)
            mutated[override[0]] = override[1]
            with (
                self.subTest(override=override),
                mock.patch.object(p16, "tokenize", side_effect=AssertionError("tokenize must not run")),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                with self.assertRaises(SystemExit) as exited:
                    p16.main(mutated)
                self.assertEqual(exited.exception.code, 2)

        # The benchmark preserves CRLF when hashing this UTF-8 fixture.
        source_sha = hashlib.sha256(self.source.read_bytes()).hexdigest()
        ok_baseline = self.root / "ok_baseline.json"
        brackets = "[" * 200 + '"]' * 200
        ok_baseline.write_text(
            json.dumps(
                {
                    "schema_version": 2,
                    "role": "baseline",
                    "model": "fixture-model",
                    "checkpoint": "ckpt",
                    "engine": "eng",
                    "gpu": "gpu",
                    "dispatch": "classic",
                    "source_sha256": source_sha,
                    "lengths": [2],
                    "repeats": 1,
                    "reply_tokens": 2,
                    "note": brackets,
                    "prompts": [{"trial": 0, "rows": 2, "nonce": 0, "prompt_ids": [10, 11]}],
                    "rows": [{"trial": 0, "rows": 2, "token_sha256": "a" * 64, "tokens": 2, "complete": True}],
                }
            ),
            encoding="utf-8",
        )
        cand_args = list(base_args)
        cand_args[12] = str(ok_baseline)
        sse_ok = b"".join([
            b"data: " + json.dumps({"choices": [{"index": 0, "text": brackets, "finish_reason": "stop"}]}).encode() + b"\n",
            b"data: " + json.dumps({
                "choices": [],
                "usage": {"prompt_tokens": 2, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 0}},
                "tensorfold": {"token_sha256": "a" * 64, "token_sha": "a" * 12},
            }).encode() + b"\n",
            b"data: [DONE]\n",
        ])

        def fake_open_ok(req, timeout=None):
            if req.full_url.endswith("/tokenize"):
                return _BytesResponse(json.dumps({"tokens": [10, 11, 12]}).encode("utf-8"))
            if req.full_url.endswith("/v1/completions"):
                return _BytesResponse(sse_ok)
            raise AssertionError(req.full_url)

        with (
            mock.patch.object(p16.urllib.request, "urlopen", side_effect=fake_open_ok),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(p16.main(cand_args), 0)
        written = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(written["source_sha256"], source_sha)
        self.assertTrue(written["all_token_ids_equal"])
        self.assertEqual(written["rows"][0]["token_sha256"], "a" * 64)
        self.assertEqual(list(self.root.glob(".*.tmp")), [])

    def test_completion_sse_enforces_preparse_depth_strict_json_and_line_bounds(self):
        item = {"name": "trial-0-prompt-2", "kind": "completion", "prompt": [10, 11]}
        deep_sse = b'data: {"choices":[],"x":' + b"[" * 128 + b"0" + b"]" * 128 + b"}\n\ndata: [DONE]\n"
        with (
            mock.patch.object(p16.urllib.request, "urlopen", return_value=_BytesResponse(deep_sse)),
            mock.patch.object(json, "loads", side_effect=AssertionError("json.loads must not run on deep SSE")),
            self.assertRaisesRegex(ValueError, "depth"),
        ):
            p16._stream_completion("http://127.0.0.1:8080", "fixture-model", item, 2, 0, 1234)

        for label, payload in (
            ("dup_key", b'data: {"choices":[],"a":1,"a":2}\ndata: [DONE]\n'),
            ("overflow_float", b'data: {"choices":[],"x":1e309}\ndata: [DONE]\n'),
        ):
            with (
                self.subTest(case=label),
                mock.patch.object(p16.urllib.request, "urlopen", return_value=_BytesResponse(payload)),
                self.assertRaises(ValueError),
            ):
                p16._stream_completion("http://127.0.0.1:8080", "fixture-model", item, 2, 0, 1234)

        with (
            mock.patch.object(p16, "_MAX_SSE_LINE_BYTES", 16),
            mock.patch.object(p16.urllib.request, "urlopen", return_value=_BytesResponse(b"data: " + b"x" * 32 + b"\n")),
            self.assertRaisesRegex(ValueError, "size limit"),
        ):
            p16._stream_completion("http://127.0.0.1:8080", "fixture-model", item, 2, 0, 1234)

        out = self.root / "failed_sse_out.json"
        cli_args = [
            "baseline",
            "http://127.0.0.1:8080",
            "fixture-model",
            "--source",
            str(self.source),
            "--lengths",
            "2",
            "--repeats",
            "1",
            "--tokens",
            "2",
            "--checkpoint",
            "ckpt",
            "--engine",
            "eng",
            "--gpu",
            "gpu",
            "--dispatch",
            "classic",
            "--output",
            str(out),
        ]
        real_loads = json.loads

        def reject_deep_loads(s, *args, **kwargs):
            if isinstance(s, str) and "[[[[[" in s:
                raise AssertionError("json.loads must not run on deep SSE")
            return real_loads(s, *args, **kwargs)

        def fake_open_deep(req, timeout=None):
            if req.full_url.endswith("/tokenize"):
                return _BytesResponse(json.dumps({"tokens": [10, 11, 12]}).encode("utf-8"))
            if req.full_url.endswith("/v1/completions"):
                return _BytesResponse(deep_sse)
            raise AssertionError(req.full_url)

        with (
            mock.patch.object(p16.urllib.request, "urlopen", side_effect=fake_open_deep),
            mock.patch.object(json, "loads", side_effect=reject_deep_loads),
            contextlib.redirect_stderr(io.StringIO()),
        ):
            with self.assertRaises(SystemExit) as exited:
                p16.main(cli_args)
            self.assertEqual(exited.exception.code, 2)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
