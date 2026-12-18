"""tools/lfm3/serve_check.py on the fake served API: clean it passes; unexercised drafts or sampling fail by name."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_served_api import fake

SPEC = importlib.util.spec_from_file_location("lfm3_serve_check", Path(__file__).resolve().parents[1] / "lfm3" /
                                              "serve_check.py")
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


def fake_server(fault):
    """``serve_check.Server`` with a fake served API (with ``fault``) in place of the native binary."""

    class Fake(check.Server):
        def __enter__(self):
            self.command = ["fake", str(self.cache)]
            self.log = tempfile.NamedTemporaryFile(mode="w+b", dir=self.log_directory, delete=False)
            self.running = fake(self.cache > 0, fault)
            self.base = self.running.__enter__()
            return self

        def __exit__(self, *exc):
            self.running.__exit__(*exc)
            self.log.close()
    return Fake


def run(fault=None):
    """The exit code and the failed checks' names of one ``--sampled`` run against the fake."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps({"model_type": "lfm3"}))
        (root / "binary").write_bytes(b"fake")
        argv = ["serve_check.py", "--binary", str(root / "binary"), "--model-dir", str(root), "--output",
                str(root / "out.json"), "--sampled"]
        with mock.patch.object(check, "Server", fake_server(fault)), mock.patch.object(sys, "argv", argv), \
                mock.patch.object(check.tempfile, "mkdtemp", lambda prefix: tmp), \
                contextlib.redirect_stdout(io.StringIO()):
            code = check.main()
        receipt = json.loads((root / "out.json").read_text())
    return code, [t["name"] for t in receipt["tests"] if t["status"] == "failed"]


class Lfm3ServeCheckTests(unittest.TestCase):
    def test_clean_fake_passes(self):
        self.assertEqual(run(), (0, []))

    def test_unexercised_drafts_fail(self):
        for fault in ("undrafted", "plain_drafts"):
            with self.subTest(fault=fault):
                self.assertEqual(run(fault), (1, ["drafts/exercised"]))

    def test_a_sampler_that_never_ran_fails(self):
        self.assertEqual(run("unsampled"), (1, ["sampled_code/sampler_ran", "sampled_chat/sampler_ran"]))

    def test_request_tolerates_compact_done_null_error_and_null_choices(self):
        lines = [
            b'data: {"error": null, "choices": null}\n',
            b'data: {"choices": [{"delta": {"content": "ok"}, "token_id": 7}]}\n',
            b'data: {"choices": null, "usage": {"prompt_tokens": 3, "completion_tokens": 1}, '
            b'"tensorfold": {"token_sha256": "' + b"a" * 64 + b'"}, "speculative": {"accepted": 1, "drafted": 1}}\n',
            b"data:[DONE]\n",
        ]
        server = check.Server(Path("bin"), Path("model"), 0, Path("."))
        server.base = "http://127.0.0.1:1"
        with mock.patch.object(check.urllib.request, "urlopen", return_value=io.BytesIO(b"".join(lines))):
            result = server.request({"messages": [{"role": "user", "content": "hi"}]})
        self.assertTrue(result["complete"])
        self.assertIsNone(result.get("error"))
        self.assertEqual(result["text"], "ok")
        self.assertEqual(result["accepted"], 1)

    def test_request_rejects_falsy_error_and_malformed_chunks(self):
        server = check.Server(Path("bin"), Path("model"), 0, Path("."))
        server.base = "http://127.0.0.1:1"
        cases = (
            b'data: {"error": {}}\n',
            b"data: null\n",
            b'data: {"choices": [{"delta": {"content": 123}}]}\ndata: [DONE]\n',
        )
        for wire in cases:
            with self.subTest(wire=wire):
                with mock.patch.object(check.urllib.request, "urlopen", return_value=io.BytesIO(wire)):
                    result = server.request({"messages": [{"role": "user", "content": "hi"}]})
                self.assertFalse(result["complete"])
                self.assertTrue(result.get("error"))

    def test_cancel_stream_tolerates_compact_done_null_error_and_null_choices(self):
        server = check.Server(Path("bin"), Path("model"), 0, Path("."))
        server.base = "http://127.0.0.1:1"
        stream = b"".join([
            b'data: {"error": null, "choices": null}\n',
            b'data: {"id": "req-1", "choices": [{"delta": {"content": "hi"}}]}\n',
        ])
        with mock.patch.object(server, "disconnections", side_effect=[0, 1]), \
                mock.patch.object(check.urllib.request, "urlopen", return_value=io.BytesIO(stream)):
            result = server.cancel_stream({"messages": [{"role": "user", "content": "hi"}]})
        self.assertTrue(result["closed_before_done"])
        self.assertTrue(result["server_confirmed_cancel"])
        self.assertEqual(result["request_id"], "req-1")

        with mock.patch.object(server, "disconnections", return_value=0), \
                mock.patch.object(check.urllib.request, "urlopen", return_value=io.BytesIO(b"data:[DONE]\n")):
            done = server.cancel_stream({"messages": [{"role": "user", "content": "hi"}]})
        self.assertFalse(done["closed_before_done"])

        with mock.patch.object(server, "disconnections", return_value=0), \
                mock.patch.object(check.urllib.request, "urlopen", return_value=io.BytesIO(b'data: {"error": {}}\n')):
            with self.assertRaises(RuntimeError):
                server.cancel_stream({"messages": [{"role": "user", "content": "hi"}]})


if __name__ == "__main__":
    unittest.main()
