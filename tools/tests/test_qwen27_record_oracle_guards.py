"""Regression tests for HTTP, timeout, JSON, token_ids, and write guards in tools/qwen27/record_oracle.py."""
import contextlib
import hashlib
import http.client
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qwen27"))
import record_oracle


class _FakeResp:
    def __init__(self, payload: bytes):
        self._payload = payload

    def read(self, limit=-1):
        return self._payload if limit < 0 else self._payload[:limit]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class RecordOracleGuardsTests(unittest.TestCase):
    def test_served_runtime_rejects_bad_url_timeout_http_error_and_malformed_health(self):
        with mock.patch.object(record_oracle.urllib.request, "urlopen") as open_mock:
            for bad_url in ("file:///etc/hosts", "ftp://127.0.0.1:4100", "http://127.0.0.1:4100?x=1"):
                with (
                    self.subTest(url=bad_url),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    record_oracle.served_runtime(bad_url, 5.0)
                self.assertEqual(caught.exception.code, 2)
            for bad_timeout in (0, -1, float("nan"), float("inf"), True, 10**400):
                with (
                    self.subTest(timeout=bad_timeout),
                    contextlib.redirect_stderr(io.StringIO()),
                    self.assertRaises(SystemExit) as caught,
                ):
                    record_oracle.served_runtime("http://127.0.0.1:4100", bad_timeout)
                self.assertEqual(caught.exception.code, 2)
            open_mock.assert_not_called()

        with (
            mock.patch.object(
                record_oracle.urllib.request, "urlopen", side_effect=http.client.RemoteDisconnected("gone")
            ),
            contextlib.redirect_stderr(io.StringIO()),
            self.assertRaises(SystemExit) as caught,
        ):
            record_oracle.served_runtime("http://127.0.0.1:4100", 5.0)
        self.assertEqual(caught.exception.code, 2)

        for payload in (
            b'{"version": "1.2.3", "x": NaN}',
            b'{"version": "1.2.3", "x": 1e309}',
            b"[" * 140 + b"]" * 140,
            b'{"version": "1.2.3\\ninjected"}',
        ):
            with (
                self.subTest(payload=payload[:32]),
                mock.patch.object(record_oracle.urllib.request, "urlopen", return_value=_FakeResp(payload)),
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as caught,
            ):
                record_oracle.served_runtime("http://127.0.0.1:4100", 5.0)
            self.assertEqual(caught.exception.code, 2)

    def test_two_turn_messages_rejects_missing_oracle_token_sha(self):
        oracle = {
            "gpu_family": "apple-m4",
            "cases": [{
                "name": record_oracle.OPENING_CASE,
                "endpoint": "/v1/chat/completions",
                "prompt": "hello",
                "max_tokens": 8,
                "token_sha": None,
            }],
        }
        reply = {"choices": [{"message": {"content": "hi"}}]}
        with mock.patch.object(record_oracle, "post", return_value=reply), self.assertRaises(SystemExit):
            record_oracle.two_turn_messages(oracle, "http://127.0.0.1:4100", "m", 5.0)

    def test_main_rejects_non_dict_tensorfold_and_invalid_token_ids(self):
        oracle = {
            "gpu_family": "apple-m4",
            "cases": [{
                "name": record_oracle.OPENING_CASE,
                "endpoint": "/v1/chat/completions",
                "prompt": "hello",
                "max_tokens": 8,
                "token_sha": "demo-sha",
            }],
        }
        sha_str = hashlib.sha256(b"1,2,3").hexdigest()[:12]
        sha_bool = hashlib.sha256(b"True,False").hexdigest()[:12]
        turn1 = {
            "choices": [{"message": {"content": "turn 1 reply"}}],
            "tensorfold": {"token_sha": "demo-sha"},
        }
        bad_turn2_replies = (
            {"tensorfold": "not-a-dict"},
            {"tensorfold": {"token_ids": "123", "token_sha": sha_str}},
            {"tensorfold": {"token_ids": [True, False], "token_sha": sha_bool}},
            {"tensorfold": {"token_ids": [-1], "token_sha": hashlib.sha256(b"-1").hexdigest()[:12]}},
        )
        with tempfile.TemporaryDirectory() as tmp:
            oracle_path = Path(tmp) / "oracle.json"
            oracle_path.write_text(json.dumps(oracle))
            argv = ["record_oracle.py", "--base-url", "http://127.0.0.1:4100", "--oracle", str(oracle_path)]
            for turn2 in bad_turn2_replies:
                with (
                    self.subTest(turn2=turn2),
                    mock.patch.object(sys, "argv", argv),
                    mock.patch.object(record_oracle, "served_runtime", return_value="tensorfold-native 1.0"),
                    mock.patch.object(record_oracle, "family_refusal", return_value=None),
                    mock.patch.object(record_oracle, "post", side_effect=[turn1, turn2]),
                    contextlib.redirect_stdout(io.StringIO()),
                    self.assertRaises(SystemExit),
                ):
                    record_oracle.main()

    def test_write_atomic_preserves_existing_file_on_non_finite_document(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "oracle.json"
            original = '{"gpu_family": "apple-m4", "cases": []}\n'
            target.write_text(original, encoding="utf-8")
            with self.assertRaises(ValueError):
                record_oracle._write_json_atomic(target, {"bad": float("nan")})
            self.assertEqual(target.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(tmp).glob(".record-oracle-*")), [])


if __name__ == "__main__":
    unittest.main()
