"""Regression guards for exact_restarts JSON depth, URL, token-ID, and atomic write checks."""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))
import exact_receipt as rc
import exact_restarts as er


class _FakeResp:
    def __init__(self, body: bytes):
        self._buf = io.BytesIO(body)

    def read(self, n=-1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ExactRestartsGuardsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_load_prompts_enforces_depth_finite_floats_and_array_shape(self):
        deep = self.root / "deep.json"
        deep.write_text('[{"name":"p","x":' + "[" * 130 + "0" + "]" * 130 + "}]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "depth"):
            er.load_prompts(deep)

        for label, payload in (("nan", '[{"name":"p","x":NaN}]'), ("ovf", '[{"name":"p","x":1e309}]')):
            with self.subTest(label=label):
                bad = self.root / f"{label}.json"
                bad.write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    er.load_prompts(bad)

        non_list = self.root / "obj.json"
        non_list.write_text('{"name":"p"}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "array"):
            er.load_prompts(non_list)

        mixed = self.root / "mixed.json"
        brackets = "[" * 200 + '"]' * 200
        mixed.write_text(json.dumps([123, {"name": "   "}, {"name": "ok", "prompt": brackets}]), encoding="utf-8")
        self.assertEqual(er.load_prompts(mixed), [{"name": "ok", "prompt": brackets}])

    def test_request_ids_validates_url_bounds_json_depth_and_uint32_token_ids(self):
        prompt = {"name": "p1", "kind": "completion", "prompt": "hello"}
        for bad_url in (
            "file:///etc/hosts",
            "http://[::1",
            "http://127.0.0.1:0",
            "http://127.0.0.1:99999",
            "http://127.0.0.1:8080?x=1",
            "http://127.0.0.1:8080\r\nX: 1",
        ):
            with self.subTest(bad_url=bad_url), self.assertRaisesRegex(ValueError, "URL|authority|port|credentials"):
                er.request_ids(bad_url, prompt, 4)

        for bad_tok in (0, -1, True):
            with self.subTest(bad_tok=bad_tok), self.assertRaisesRegex(ValueError, "positive integer"):
                er.request_ids("http://127.0.0.1:8080", prompt, bad_tok)

        for bad_timeout in (0, -5, True, float("nan"), float("inf"), 10**400):
            with self.subTest(bad_timeout=bad_timeout), self.assertRaisesRegex(ValueError, "positive finite"):
                er.request_ids("http://127.0.0.1:8080", prompt, 4, timeout=bad_timeout)

        deep_body = ('{"tensorfold":{"token_ids":[1,2],"x":' + "[" * 130 + "0" + "]" * 130 + "}}").encode("utf-8")
        with (
            mock.patch.object(er.urllib.request, "urlopen", return_value=_FakeResp(deep_body)),
            self.assertRaisesRegex(RuntimeError, "depth"),
        ):
            er.request_ids("http://127.0.0.1:8080", prompt, 4)

        with (
            mock.patch.object(er, "_MAX_HTTP_BYTES", 32),
            mock.patch.object(er.urllib.request, "urlopen", return_value=_FakeResp(b'{"tensorfold":{"token_ids":[1,2,3,4,5,6,7,8,9]}}')),
            self.assertRaisesRegex(RuntimeError, "byte limit"),
        ):
            er.request_ids("http://127.0.0.1:8080", prompt, 4)

        for bad_ids in ([True], [-1], [2**32], ["7"]):
            body = json.dumps({"tensorfold": {"token_ids": bad_ids}}).encode("utf-8")
            with (
                self.subTest(bad_ids=bad_ids),
                mock.patch.object(er.urllib.request, "urlopen", return_value=_FakeResp(body)),
                self.assertRaisesRegex(RuntimeError, "tensorfold.token_ids"),
            ):
                er.request_ids("http://127.0.0.1:8080", prompt, 4)

    def test_first_diff_collect_and_server_port_guards(self):
        self.assertEqual(er.first_diff([1, 2], [True, 2]), 0)
        self.assertIsNone(er.first_diff([0, 1], [0, 1]))

        with self.assertRaisesRegex(ValueError, "nonnegative"):
            er.collect("http://127.0.0.1:8080", [], 4, busy=True)
        with (
            mock.patch.object(er, "request_ids", return_value=[1, 2]),
            self.assertRaisesRegex(ValueError, "duplicate prompt name"),
        ):
            er.collect("http://127.0.0.1:8080", [{"name": "dup"}, {"name": "dup"}], 2)

        for bad_port in (0, 65536, True):
            with self.subTest(bad_port=bad_port), self.assertRaisesRegex(ValueError, "TCP port"):
                er.Server(["echo"], bad_port)

    def test_main_rejects_bad_base_urls_and_deep_prompt_or_recording_json(self):
        prompts_path = self.root / "prompts.json"
        prompts_path.write_text('[{"name":"p","x":' + "[" * 130 + "0" + "]" * 130 + "}]", encoding="utf-8")
        out_path = self.root / "out.json"
        base_argv = [
            "--build-id", "b1", "--output", str(out_path),
            "--checkpoint-id", "c1", "--checkpoint-sha256", "a" * 64,
            "--family", "f1", "--quant", "q1",
        ]
        for extra in (
            ["--base", "file:///etc/hosts", "--prompts", str(prompts_path)],
            ["--base", "http://[::1", "--prompts", str(prompts_path)],
            ["--base", "http://127.0.0.1:8080", "--fresh-base", "ftp://127.0.0.1:8081", "--prompts", str(prompts_path)],
            ["--base", "http://127.0.0.1:8080", "--prompts", str(prompts_path)],
        ):
            with (
                self.subTest(extra=extra),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as raised,
            ):
                er.main(base_argv + extra)
            self.assertEqual(raised.exception.code, 2)

        rec_path = self.root / "rec.json"
        rec_path.write_text('{"x":' + "[" * 130 + "0" + "]" * 130 + "}", encoding="utf-8")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as raised:
            er.main(base_argv + ["--base", "http://127.0.0.1:8080", "--recording", str(rec_path)])
        self.assertEqual(raised.exception.code, 2)

    def test_main_matrix_http_responses_enforce_depth_finite_floats_and_allow_bracket_strings(self):
        prompt = {
            "name": "near-tie", "kind": "chat", "prompt": "Choose one.",
            "followup": "Continue.", "expected_token_ids": list(range(8)),
            "near_tie_offset": 0, "recording_sha256": "a" * 64,
            "near_tie": {"ids": [0, 1], "logits": [16.0, 15.9375], "position": 0},
        }
        prompts_path = self.root / "valid-prompts.json"
        prompts_path.write_text(json.dumps([prompt]), encoding="utf-8")

        def run_cli(mode: str, stream_only=False):
            out_path = self.root / f"out-{mode}-{stream_only}.json"
            seen = {}

            def fake_urlopen(req, timeout=600):
                body = json.loads(req.data.decode("utf-8"))
                fresh = req.full_url.startswith("http://127.0.0.1:8081/")
                messages = body.get("messages") or []
                key = json.dumps(messages, sort_keys=True)
                seen[key] = seen.get(key, 0) + 1
                cached = 0 if fresh else (9 if seen[key] > 1 or len(messages) > 1 else 0)
                content = "[" * 200 + '"]' * 200 if mode == "brackets" else "ok"
                tail = {
                    "tensorfold": {"token_ids": list(range(8)), "drafts": False},
                    "speculative": {"drafted": 0, "accepted": 0},
                    "usage": {"prompt_tokens": 9, "completion_tokens": 8,
                              "prompt_tokens_details": {"cached_tokens": cached}},
                }

                def faulted(obj):
                    raw = json.dumps(obj)
                    if stream_only and not body.get("stream"):
                        return raw
                    if mode == "deep":
                        raw = raw[:-1] + ',"extra":' + "[" * 130 + "0" + "]" * 130 + "}"
                    elif mode == "overflow":
                        raw = raw[:-1] + ',"extra":1e309}'
                    return raw

                if not body.get("stream"):
                    choice = {"finish_reason": "length", "message": {"content": content}}
                    return _FakeResp(faulted({"choices": [choice], **tail}).encode("utf-8"))
                half = len(content) // 2
                chunks = [
                    json.dumps({"choices": [{"delta": {"content": content[:half]}, "finish_reason": None}]}),
                    faulted({"choices": [{"delta": {"content": content[half:]}, "finish_reason": "length"}], **tail}),
                ]
                return _FakeResp("".join(f"data: {c}\n\n" for c in chunks + ["[DONE]"]).encode("utf-8"))

            argv = [
                "--base", "http://127.0.0.1:8080", "--fresh-base", "http://127.0.0.1:8081",
                "--prompts", str(prompts_path), "--output", str(out_path),
                "--build-id", "public-build", "--checkpoint-id", "public-checkpoint",
                "--checkpoint-sha256", "b" * 64, "--family", "f1", "--quant", "q1",
                "--tokens", "8", "--eos-tokens", "8", "--streams", "1",
                "--sampling", "greedy", "--stops", "budget", "--skip", "restart", "--skip", "draft",
            ]
            orig_decoder = rc._loads_strict
            with (
                mock.patch.object(rc.urllib.request, "urlopen", side_effect=fake_urlopen),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                code = er.main(argv)
            self.assertIs(rc._loads_strict, orig_decoder)
            return code, json.loads(out_path.read_text(encoding="utf-8"))

        code_ok, rep_ok = run_cli("brackets")
        self.assertEqual(code_ok, 0, rep_ok["failures"])
        self.assertEqual(rep_ok["status"], "pass")
        self.assertEqual(rep_ok["failures"], [])

        code_deep, rep_deep = run_cli("deep")
        self.assertEqual(code_deep, 1)
        self.assertEqual(rep_deep["status"], "fail")
        self.assertTrue(any("depth" in f["reason"] for f in rep_deep["failures"]), rep_deep["failures"])

        code_ovf, rep_ovf = run_cli("overflow")
        self.assertEqual(code_ovf, 1)
        self.assertEqual(rep_ovf["status"], "fail")
        self.assertTrue(any("non-finite" in f["reason"] for f in rep_ovf["failures"]), rep_ovf["failures"])

        for mode, reason in (("deep", "depth"), ("overflow", "non-finite")):
            code_sse, rep_sse = run_cli(mode, stream_only=True)
            self.assertEqual(code_sse, 1)
            self.assertEqual(rep_sse["status"], "fail")
            self.assertTrue(rep_sse["failures"], mode)
            for failure in rep_sse["failures"]:
                self.assertIn("/stream/", failure["request"])
                self.assertIn(reason, failure["reason"])


if __name__ == "__main__":
    unittest.main()
