"""Regression tests for URL, timeout, JSON depth, redaction, and atomic write guards in tools/eval_hx_entu.py."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_hx_entu


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self, limit=-1):
        return self._payload if limit < 0 else self._payload[:limit]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class EvalHxEntuGuardsTests(unittest.TestCase):
    def test_client_and_cli_reject_invalid_urls_and_timeouts(self):
        for bad_url in (
            "file:///etc/hosts",
            "ftp://127.0.0.1:8080/v1",
            "http://127.0.0.1:8080/v1?x=1",
            "http://127.0.0.1:8080/v1#frag",
            "http://127.0.0.1:99999/v1",
            "http://127.0.0.1:8080/v1\r\nX-Injected: 1",
        ):
            with self.subTest(url=bad_url):
                with self.assertRaises(ValueError):
                    eval_hx_entu.Client(bad_url, "m", {})
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    eval_hx_entu.parse_args(["--base-url", bad_url])
                self.assertEqual(caught.exception.code, 2)

        for bad_timeout in (0, -5.0, float("nan"), float("inf"), True, 10**400):
            with self.subTest(timeout=bad_timeout), self.assertRaises(ValueError):
                eval_hx_entu.Client("http://127.0.0.1:8080/v1", "m", {}, timeout=bad_timeout)

        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as caught:
            eval_hx_entu.parse_args(["--temperature", "-0.1"])
        self.assertEqual(caught.exception.code, 2)

    def test_client_request_bounds_depth_floats_size_and_redacts_transport_errors(self):
        client = eval_hx_entu.Client("http://127.0.0.1:8080/v1", "m", {}, api_key="demo-val")
        deep_payload = (b'{"a":' * 140) + b"1" + (b"}" * 140)
        for payload in (
            b'{"choices": [{"x": NaN}]}',
            b'{"choices": [{"x": 1e309}]}',
            deep_payload,
            b" " * (eval_hx_entu._MAX_RESPONSE_BYTES + 2),
        ):
            with (
                self.subTest(size=len(payload), head=payload[:24]),
                mock.patch.object(eval_hx_entu.urllib.request, "urlopen", return_value=_FakeResponse(payload)),
                self.assertRaises(eval_hx_entu.EvalError),
            ):
                client.request("/models")

        bracket_string = b'{"note": "' + (b"[" * 200) + (b"]" * 200) + b'"}'
        with mock.patch.object(eval_hx_entu.urllib.request, "urlopen", return_value=_FakeResponse(bracket_string)):
            parsed = client.request("/models")
        self.assertEqual(len(parsed["note"]), 400)

        with (
            mock.patch.object(eval_hx_entu.urllib.request, "urlopen", side_effect=OSError("bad header demo-val")),
            self.assertRaises(eval_hx_entu.EvalError) as caught,
        ):
            client.request("/models")
        self.assertNotIn("demo-val", str(caught.exception))
        self.assertIn("[REDACTED]", str(caught.exception))

    def test_answer_json_and_call_code_guard_depth_and_malformed_inputs(self):
        deep_answer = ('{"a":' * 140) + "1" + ("}" * 140)
        self.assertIsNone(eval_hx_entu.answer_json(deep_answer, ["q_W"]))
        self.assertEqual(
            eval_hx_entu.answer_json(f'prefix {deep_answer} {{"q_W": 60000}}', ["q_W"]),
            {"q_W": 60000},
        )
        self.assertEqual(
            eval_hx_entu.answer_json('{"note": "' + ("{" * 200) + '", "q_W": 60000}', ["q_W"])["q_W"],
            60000,
        )
        self.assertIsNone(eval_hx_entu.call_code("not-a-dict"))
        deep_args = '{"code": "print(1)", "x": ' + ("[" * 140) + ("]" * 140) + "}"
        self.assertIsNone(eval_hx_entu.call_code({"function": {"name": "run_python", "arguments": deep_args}}))
        nan_args = '{"code": "print(1)", "x": NaN}'
        self.assertIsNone(eval_hx_entu.call_code({"function": {"name": "run_python", "arguments": nan_args}}))

    def test_atomic_write_preserves_existing_file_on_non_finite_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "hx.json"
            original = '{"eval": "hx_entu"}\n'
            target.write_text(original, encoding="utf-8")
            with self.assertRaises(ValueError):
                eval_hx_entu._write_json_atomic(target, {"bad": float("nan")})
            self.assertEqual(target.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(tmp).glob(".eval-hx-*")), [])


if __name__ == "__main__":
    unittest.main()
