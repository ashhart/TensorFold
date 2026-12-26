"""Regression guards for quality_receipt qr_collect validation, socket hygiene, and follow bounds."""
import socket
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

QR = Path(__file__).resolve().parents[1] / "quality_receipt"
if str(QR) not in sys.path:
    sys.path.insert(0, str(QR))

import qr_collect
from qr_receipt import QualityError


class QualityReceiptCollectGuardsTests(unittest.TestCase):
    def test_server_validates_origin_timeout_and_call_json_guards(self):
        for bad_base in ("", "file:///tmp/x", "http://user:pw@127.0.0.1:8080", "http://127.0.0.1:99999",
                         "http://127.0.0.1:0", "http://127.0.0.1:8080?q=1"):
            with self.subTest(base=bad_base), self.assertRaises(QualityError):
                qr_collect.Server(bad_base)

        for bad_timeout in (True, False, 0, -1, float("nan"), float("inf"), 10**400):
            with self.subTest(timeout=bad_timeout), self.assertRaises(QualityError):
                qr_collect.Server("http://127.0.0.1:8080", timeout=bad_timeout)

        server = qr_collect.Server("http://127.0.0.1:8080")
        with mock.patch.object(qr_collect.http.client, "HTTPConnection") as conn_cls:
            with self.assertRaises(QualityError):
                server.call("/v1/completions", {"temperature": float("nan")})
            conn_cls.return_value.request.assert_not_called()

            for raw in (b'{"x": NaN}', b"[" * 10000 + b"]" * 10000):
                reply = mock.Mock(status=200)
                reply.read.return_value = raw
                conn_cls.return_value.getresponse.return_value = reply
                with self.subTest(raw=raw[:20]), self.assertRaises(QualityError):
                    server.call("/v1/models")

    def test_unix_connect_closes_socket_on_failure(self):
        fake_sock = mock.Mock()
        fake_sock.connect.side_effect = OSError("refused")
        conn = qr_collect.Unix("/tmp/nonexistent-qr-guard.sock", timeout=1.0)
        af_unix = getattr(socket, "AF_UNIX", 1)  # Windows Python 3.11 has no AF_UNIX: stand one in
        with (
            mock.patch.object(qr_collect.socket, "AF_UNIX", af_unix, create=True),
            mock.patch.object(qr_collect.socket, "socket", return_value=fake_sock) as make,
            self.assertRaises(OSError),
        ):
            conn.connect()
        make.assert_called_once_with(af_unix, socket.SOCK_STREAM)
        fake_sock.close.assert_called_once()
        self.assertIsNone(conn.sock)

    def test_missing_af_unix_is_an_os_error_and_a_quality_error(self):
        make = mock.Mock()
        no_unix = types.SimpleNamespace(SOCK_STREAM=socket.SOCK_STREAM, socket=make, timeout=socket.timeout)
        path = "/tmp/nonexistent-qr-guard.sock"
        with mock.patch.object(qr_collect, "socket", no_unix):
            conn = qr_collect.Unix(path, timeout=1.0)
            with self.assertRaises(OSError) as got:
                conn.connect()
            self.assertNotIsInstance(got.exception, AttributeError)
            self.assertIn("not supported", str(got.exception))
            self.assertIsNone(conn.sock)
            with self.assertRaises(QualityError) as failed:
                qr_collect.Server("http://localhost", unix=path).call("/v1/models")
            self.assertIn("not supported", str(failed.exception))
            self.assertFalse(qr_collect.health(path, mock.Mock(), 0))
            with mock.patch.object(qr_collect.subprocess, "Popen") as popen, self.assertRaises(OSError):
                qr_collect.launch("unused", "unused", {}, [], "/tmp/unused.log", wait=1)
            popen.assert_not_called()
        make.assert_not_called()

    def test_model_tokenize_generate_and_score_reject_malformed_shapes(self):
        server = qr_collect.Server("http://127.0.0.1:8080")
        for payload in (
            {"data": [None]},
            {"data": [{"id": "m", "capabilities": []}]},
            {"data": [{"id": None, "capabilities": {"logprobs": True}}]},
            {"data": [{"id": "", "capabilities": {"logprobs": True}}]},
        ):
            with (
                self.subTest(model_payload=payload),
                mock.patch.object(server, "call", return_value=payload),
                self.assertRaises(QualityError),
            ):
                server.model(["decode"])

        with mock.patch.object(server, "call", return_value={"tokens": {0: "not-a-list"}}), self.assertRaises(QualityError):
            server.tokenize([{"role": "user", "content": "hi"}], None, None)

        bad_gen = [
            {"tensorfold": {"token_ids": [True]}, "choices": [{"text": "a", "logprobs": {"tokens": ["a"], "token_logprobs": [-0.1], "top_logprobs": [{"a": -0.1}]}}]},
            {"tensorfold": {"token_ids": [-1]}, "choices": [{"text": "a", "logprobs": {"tokens": ["a"], "token_logprobs": [-0.1], "top_logprobs": [{"a": -0.1}]}}]},
            {"tensorfold": {"token_ids": [1]}, "choices": [{"text": 123, "logprobs": {"tokens": ["a"], "token_logprobs": [-0.1], "top_logprobs": [{"a": -0.1}]}}]},
            {"tensorfold": {"token_ids": [1]}, "choices": [{"text": "a", "logprobs": {"tokens": [1], "token_logprobs": [-0.1], "top_logprobs": [{"a": -0.1}]}}]},
            {"tensorfold": {"token_ids": [1]}, "choices": [{"text": "a", "logprobs": {"tokens": ["a"], "token_logprobs": [-0.1], "top_logprobs": [{"a": True}]}}]},
            {"tensorfold": {"token_ids": [1]}, "choices": [{"text": "a", "logprobs": {"tokens": ["a"], "token_logprobs": [-0.1], "top_logprobs": [{"a": float("nan")}]}}]},
        ]
        for payload in bad_gen:
            with (
                self.subTest(gen_payload=payload),
                mock.patch.object(server, "call", return_value=payload),
                self.assertRaises(QualityError),
            ):
                server.generate([1], 1, 1)

        bad_score = [
            {"choices": [{"prompt_logprobs": [{"-1": {"logprob": -0.2, "rank": 2}, "1": {"logprob": -0.1, "rank": 1}}]}]},
            {"choices": [{"prompt_logprobs": [{"01": {"logprob": -0.2, "rank": 2}, "1": {"logprob": -0.1, "rank": 1}}]}]},
            {"choices": [{"prompt_logprobs": [{"1": {"logprob": -0.1, "rank": -1}}]}]},
        ]
        for payload in bad_score:
            with (
                self.subTest(score_payload=payload),
                mock.patch.object(server, "call", return_value=payload),
                self.assertRaises(QualityError),
            ):
                server.score([1], 0, 1)

        with self.assertRaises(QualityError):
            server.score([1, 2], -1, 1)

    def test_follow_rejects_empty_or_oversized_rows_and_wanted_checks_forced_alignment(self):
        fake_server = mock.Mock()
        with self.assertRaises(QualityError):
            qr_collect.follow(fake_server, [1], [2, 3], {"rows": []}, 2)
        with self.assertRaises(QualityError):
            qr_collect.follow(fake_server, [1], [2], {"rows": [{"id": 2}, {"id": 3}]}, 2)
        fake_server.generate.assert_not_called()

        pack = {"items": [{"name": "code-1", "kind": "domain", "ids": [1, 2]}]}
        doc = {"items": {"code-1": {"prompt_rows": [{"id": 3, "top": [[3, -0.1]]}]}}}
        other = {"items": {"code-1": {"prompt_rows": [{"id": 4, "top": [[4, -0.1]]}]}}}
        with self.assertRaises(QualityError):
            qr_collect.wanted(pack, doc, other)

        for bad_wait in (True, 0, -1, float("nan"), float("inf"), 10**400):
            with self.subTest(wait=bad_wait), self.assertRaises(QualityError):
                qr_collect.launch("unused", "unused", {}, [], "/tmp/unused.log", wait=bad_wait)


if __name__ == "__main__":
    unittest.main()
