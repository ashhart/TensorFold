"""Host tests ensuring EXL3 qualification gates exit nonzero on mismatches or errors."""
import hashlib
import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def sha_of(ids):
    return hashlib.sha256(",".join(str(x) for x in ids).encode()).hexdigest()


def start_mock(handler_fn):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            status, payload = handler_fn(self.path, body)
            raw = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


class Exl3GateExitTests(unittest.TestCase):
    def test_serve_gate_requires_both_golden_and_draft_parity(self):
        golden_ids = [10, 11, 12]
        wrong_ids = [99, 98, 97]
        mode = {"draft": golden_ids, "no_draft": golden_ids}

        def handle(path, body):
            ids = mode["no_draft"] if body.get("draft") is False else mode["draft"]
            return 200, {
                "choices": [{"text": "ok"}],
                "tensorfold": {"token_sha256": sha_of(ids), "tokens_per_second": 10.0, "prefill_seconds": 0.1, "drafts": body.get("draft", True)},
                "speculative": {"drafted": 4, "accepted": 4, "acceptance_rate": 1.0, "tokens_per_round": 2.0},
            }

        srv = start_mock(handle)
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
                json.dump({"prompts": [{"name": "p0", "ids": [1, 2, 3], "greedy_ids": golden_ids}]}, tf)
                golden_path = tf.name
            cmd = [sys.executable, str(ROOT / "tools/exl3_serve_gate.py"), str(srv.server_port), golden_path]

            ok = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

            mode["draft"] = wrong_ids
            mode["no_draft"] = wrong_ids
            bad_golden = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(bad_golden.returncode, 0, bad_golden.stdout)

            mode["no_draft"] = golden_ids
            mode["draft"] = wrong_ids
            bad_parity = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(bad_parity.returncode, 0, bad_parity.stdout)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_longctx_client_exits_nonzero_when_needle_fails(self):
        state = {"answer": "wrong", "sha_draft": "aaa", "sha_plain": "aaa"}

        def handle(path, body):
            if path == "/v1/tokenize":
                return 200, {"count": 1024}
            is_plain = body.get("draft") is False
            sha = state["sha_plain"] if is_plain else state["sha_draft"]
            return 200, {
                "usage": {"prompt_tokens": 1024},
                "choices": [{"message": {"content": state["answer"]}}],
                "tensorfold": {"token_sha256": sha, "tokens_per_second": 10.0, "prefill_seconds": 0.1},
                "speculative": {"drafted": 2, "accepted": 2},
            }

        srv = start_mock(handle)
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
                tf.write("filler sentence\n" * 400)
                text_path = tf.name
            cmd = [sys.executable, str(ROOT / "tools/exl3_longctx_client.py"), str(srv.server_port), "needle", "1024", "1", text_path]

            fail_ans = subprocess.run(cmd, capture_output=True, text=True)
            self.assertIn("NEEDLE NOT ALL OK", fail_ans.stdout, fail_ans.stderr)
            self.assertNotEqual(fail_ans.returncode, 0, fail_ans.stdout)

            want = fail_ans.stdout.split("want='", 1)[1].split("'", 1)[0]
            state["answer"] = want
            pass_run = subprocess.run(cmd, capture_output=True, text=True)
            self.assertIn("NEEDLE ALL OK", pass_run.stdout, pass_run.stderr)
            self.assertEqual(pass_run.returncode, 0, pass_run.stdout + pass_run.stderr)

            state["sha_draft"] = "bbb"
            fail_sha = subprocess.run(cmd, capture_output=True, text=True)
            self.assertIn("NEEDLE NOT ALL OK", fail_sha.stdout, fail_sha.stderr)
            self.assertNotEqual(fail_sha.returncode, 0)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
