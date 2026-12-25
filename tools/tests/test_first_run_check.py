#!/usr/bin/env python3
"""Unit and planted-fault tests for tools/first_run_check.py."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import signal
import stat
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import first_run_check as frc  # noqa: E402


def _token_hash(ids):
    return hashlib.sha256(",".join(str(t) for t in ids).encode("utf-8")).hexdigest()


def _make_fake_binary(directory, version_text="tensorfold 1.5.0-test", exit_code=0):
    """Create a minimal executable Python script simulating `tensorfold --version`."""
    script = Path(directory) / "tensorfold"
    body = (
        f"#!{sys.executable}\n"
        "import sys\n"
        f"print({version_text!r})\n"
        f"sys.exit({exit_code})\n"
    )
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


def start_mock_server(fault=None):
    """Start an in-process mock server matching real TensorFold /health, /v1/models, /memory, chat, and sessions."""
    state = {"fault": fault, "auth_headers": [], "chat_calls": 0, "freeze_calls": 0}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send_json(self, code, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            state["auth_headers"].append(self.headers.get("Authorization"))
            if state["fault"] == "redirect_302":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:9/steal")
                self.end_headers()
                return
            if self.path == "/health":
                if state["fault"] == "health_warming":
                    return self._send_json(200, {"status": "ok", "warming": True})
                if state["fault"] == "http_500":
                    secret = (self.headers.get("Authorization") or "").replace("Bearer ", "")
                    return self._send_json(500, {"error": f"health fail {secret}"})
                return self._send_json(200, {"status": "ok", "warming": False})
            if self.path == "/v1/models":
                if state["fault"] == "empty_models":
                    return self._send_json(200, {"data": []})
                return self._send_json(200, {"data": [{"id": "served-local-model"}]})
            if self.path == "/memory":
                if state["fault"] == "nan_memory":
                    raw_nan = b'{"schema_version":1,"energy":{"power_watts":NaN}}'
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw_nan)))
                    self.end_headers()
                    self.wfile.write(raw_nan)
                    return
                return self._send_json(200, {
                    "schema_version": 1, "context_window": 32768, "context_fitted": True,
                    "device": {"active_bytes": 4_200_000_000, "cache_bytes": 512_000_000, "peak_bytes": 4_600_000_000},
                    "process": {"physical_footprint_bytes": 4_900_000_000, "lifetime_peak_physical_footprint_bytes": 5_100_000_000},
                    "energy": {"power_watts": 28.5, "joules": 14.2},
                })
            return self._send_json(404, {"error": "not found"})

        def _handle_sessions(self, body):
            if self.path == "/v1/sessions/control":
                h = hashlib.sha256(f"ctrl:{body['prompt']}:{body['steps']}".encode()).hexdigest()
                return self._send_json(200, {"object": "session.control", "continuation_hash": h})
            if self.path == "/v1/sessions/freeze":
                state["freeze_calls"] += 1
                snap_path = Path(body["tfsnap_path"])
                sh = hashlib.sha256(f"state:{body['prompt']}".encode()).hexdigest()
                snap_path.write_text(json.dumps({"prompt": body["prompt"], "state_hash": sh}), encoding="utf-8")
                if state["fault"] == "sigterm_on_freeze":
                    os.kill(os.getpid(), signal.SIGTERM)
                    time.sleep(0.2)
                    return
                return self._send_json(200, {"object": "session.frozen", "state_hash": sh, "freeze_ms": 1.15})
            if self.path == "/v1/sessions/thaw":
                snap = json.loads(Path(body["tfsnap_path"]).read_text(encoding="utf-8"))
                h = hashlib.sha256(f"ctrl:{snap['prompt']}:{body['steps']}".encode()).hexdigest()
                exact = (h == body.get("control_hash")) and state["fault"] != "freeze_drift"
                if state["fault"] == "freeze_drift":
                    h = ("0" if h[0] != "0" else "1") + h[1:]
                rcpt_state = snap["state_hash"]
                if state["fault"] == "state_drift":
                    rcpt_state = ("0" if rcpt_state[0] != "0" else "1") + rcpt_state[1:]
                return self._send_json(200, {
                    "object": "session.thawed", "continuation_hash": h, "exact_match": exact, "thaw_ms": 0.45,
                    "continuation_tokens": [1, 2], "continuation_text": "ok", "tool_state": "{}",
                    "receipt": {"state_hash": rcpt_state, "continuation_hash": h, "exact_match": exact},
                })
            return self._send_json(404, {"error": "unknown route"})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.loads(raw.decode("utf-8"))
            state["auth_headers"].append(self.headers.get("Authorization"))
            if self.path.startswith("/v1/sessions/"):
                return self._handle_sessions(body)
            if self.path != "/v1/chat/completions":
                return self._send_json(404, {"error": "not found"})

            state["chat_calls"] += 1
            turn_no = state["chat_calls"]
            prompt_toks = 240 if turn_no == 1 else 310
            cached_toks = 0 if turn_no == 1 else 230
            if state["fault"] == "bad_cached_tokens":
                cached_toks = prompt_toks + 10
            if state["fault"] == "zero_reuse" and turn_no > 1:
                cached_toks = 0
            tok_ids = [10, 20, 30, 40] if turn_no == 1 else [50, 60, 70]
            need_tool = body.get("tool_choice") == "required"
            emit_tool = need_tool and state["fault"] != "silent_tool_drop"
            msg = {"role": "assistant", "content": "" if emit_tool else "check ok."}
            if state["fault"] == "bad_tool_calls_type":
                msg["tool_calls"] = ""
            elif emit_tool:
                t_args = "{bad-json" if state["fault"] == "malformed_tool_args" else json.dumps({"path": "mod.zig", "start": 1})
                msg["tool_calls"] = [{"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": t_args}}]
            self._send_json(200, {
                "choices": [{"message": msg, "finish_reason": "tool_calls" if emit_tool else "stop"}],
                "usage": {
                    "prompt_tokens": prompt_toks, "completion_tokens": len(tok_ids),
                    "total_tokens": prompt_toks + len(tok_ids),
                    "prompt_tokens_details": {"cached_tokens": cached_toks},
                },
                "tensorfold": {
                    "tokens_per_second": 118.5, "time_to_first_token": 0.014 if turn_no == 1 else 0.002,
                    "token_ids": tok_ids, "token_sha256": _token_hash(tok_ids),
                },
            })

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", state


class FirstRunCheckTest(unittest.TestCase):
    """End-to-end, security, and planted-fault tests for tools/first_run_check.py."""

    def test_full_local_readiness_binary_server_memory_and_freeze_thaw(self):
        srv1, url1, st1 = start_mock_server()
        srv2, url2, _ = start_mock_server()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                fake_bin = _make_fake_binary(tmp, "tensorfold 1.5.0-dev")
                out_dir = Path(tmp) / "out"
                scratch = Path(tmp) / "snap-tmp"
                scratch.mkdir()
                args = frc.parse_args([
                    "--binary", str(fake_bin), "--url", url1, "--resume-url", url2,
                    "--min-prefix-reuse", "0.7", "--check-session-freeze",
                    "--out-dir", str(out_dir), "--rev", "v1.5.0",
                ])
                with mock.patch.object(tempfile, "tempdir", str(scratch)):
                    rcpt = frc.run_check(args)
                self.assertEqual(rcpt["status"], "PASS")
                self.assertEqual(rcpt["telemetry_mode"], "local_only_zero_phone_home")
                self.assertFalse(rcpt["phone_home"])
                self.assertEqual(rcpt["endpoint_scope"], "loopback")
                self.assertTrue(rcpt["within_ten_min_budget"])
                c = rcpt["checks"]
                self.assertEqual(c["binary"]["binary_name"], "tensorfold")
                self.assertEqual(c["binary"]["version"], "tensorfold 1.5.0-dev")
                self.assertGreaterEqual(c["binary"]["cold_startup_ms"], 0.0)
                self.assertEqual(c["health"]["status"], "ok")
                self.assertEqual(c["models"]["selected_model"], "served-local-model")
                self.assertEqual(c["agent_session"]["turn1_tool_calls_valid"], 1)
                self.assertEqual(c["agent_session"]["turn1_hash_basis"], "token_ids")
                self.assertEqual(c["agent_session"]["turn1_ttft_ms"], 14.0)
                self.assertEqual(c["agent_session"]["turn2_ttft_ms"], 2.0)
                self.assertGreater(c["agent_session"]["turn2_prefix_reuse_ratio"], 0.7)
                self.assertEqual(c["memory"]["device_vram"]["active_bytes"], 4_200_000_000)
                self.assertEqual(c["memory"]["energy"]["power_watts"], 28.5)
                self.assertTrue(c["freeze_thaw"]["checked"] and c["freeze_thaw"]["exact_match"])
                self.assertEqual(st1["freeze_calls"], 1)
                self.assertEqual(list(scratch.glob("tf-firstrun-snap-*")), [])
                self.assertTrue((out_dir / "first-run-receipt.json").is_file())
                self.assertTrue((out_dir / "first-run-receipt.md").is_file())
        finally:
            srv1.shutdown()
            srv1.server_close()
            srv2.shutdown()
            srv2.server_close()

    def test_binary_only_mode_and_broken_binary_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            good_bin = _make_fake_binary(tmp, "tensorfold 1.5.0")
            rcpt = frc.run_check(frc.parse_args(["--binary", str(good_bin)]))
            self.assertEqual(rcpt["status"], "PASS")
            self.assertEqual(rcpt["endpoint_scope"], "none")
            self.assertIsNone(rcpt["checks"]["health"])
            bad_bin = _make_fake_binary(tmp, "err", exit_code=2)
            with self.assertRaises(RuntimeError):
                frc.run_check(frc.parse_args(["--binary", str(bad_bin)]))
            with self.assertRaises(ValueError):
                frc.run_check(frc.parse_args(["--binary", str(Path(tmp) / "missing-bin")]))
            with self.assertRaises(ValueError):
                frc.run_check(frc.parse_args([]))
            with self.assertRaises(ValueError):
                frc.run_check(frc.parse_args(["--binary", str(good_bin), "--check-session-freeze"]))
            leak_bin = _make_fake_binary(tmp, "/" + "Users" + "/alice/tensorfold 1.5.0")
            with self.assertRaises(AssertionError):
                frc.run_check(frc.parse_args(["--binary", str(leak_bin)]))
            with mock.patch.object(frc.time, "perf_counter", side_effect=[0.0, 0.001, 0.002, 700.0]):
                with self.assertRaises(AssertionError):
                    frc.run_check(frc.parse_args(["--binary", str(good_bin), "--budget-seconds", "600"]))

    def test_zero_phone_home_blocks_remote_urls_redirects_and_ambient_proxy(self):
        with self.assertRaises(ValueError):
            frc.validate_url("https://api.example.com:8443", allow_remote=False)
        self.assertEqual(frc.validate_url("https://api.example.com:8443/", allow_remote=True), "https://api.example.com:8443")
        self.assertFalse(frc._same_auth_origin("https://api.example.com:8443", "http://api.example.com:8443"))
        self.assertTrue(frc._same_auth_origin("http://127.0.0.1:8080", "http://127.0.0.1:8081"))

        srv, url, _ = start_mock_server()
        srv_redir, url_redir, _ = start_mock_server(fault="redirect_302")
        try:
            proxy_env = {
                "HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1",
                "ALL_PROXY": "http://127.0.0.1:1", "NO_PROXY": "", "no_proxy": "",
            }
            with mock.patch.dict(os.environ, proxy_env):
                self.assertEqual(frc.run_check(frc.parse_args(["--url", url]))["status"], "PASS")
            secret = "tf-redir-secret-123"
            with mock.patch.dict(os.environ, {"TF_FIRST_RUN_KEY": secret}):
                with self.assertRaises(RuntimeError) as ctx:
                    frc.run_check(frc.parse_args(["--url", url_redir, "--api-key-env", "TF_FIRST_RUN_KEY"]))
                self.assertIn("HTTP redirect (302) refused", str(ctx.exception))
                self.assertNotIn(secret, str(ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()
            srv_redir.shutdown()
            srv_redir.server_close()

    def test_fault_injection_health_models_tools_memory_and_prefix_reuse(self):
        cases = (
            ("health_warming", [], AssertionError),
            ("empty_models", [], AssertionError),
            ("silent_tool_drop", [], AssertionError),
            ("malformed_tool_args", [], (AssertionError, ValueError)),
            ("bad_tool_calls_type", [], AssertionError),
            ("bad_cached_tokens", [], ValueError),
            ("zero_reuse", ["--min-prefix-reuse", "0.5"], AssertionError),
            ("nan_memory", [], ValueError),
        )
        for fault, extra, exc_type in cases:
            srv, url, _ = start_mock_server(fault=fault)
            try:
                with self.subTest(fault=fault), self.assertRaises(exc_type):
                    frc.run_check(frc.parse_args(["--url", url] + extra))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_freeze_thaw_drift_and_sigterm_cleanup(self):
        for fault in ("freeze_drift", "state_drift"):
            srv, url, _ = start_mock_server(fault=fault)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    scratch = Path(tmp) / "snap"
                    scratch.mkdir()
                    with mock.patch.object(tempfile, "tempdir", str(scratch)), self.assertRaises(AssertionError):
                        frc.run_check(frc.parse_args(["--url", url, "--check-session-freeze"]))
                    self.assertEqual(list(scratch.glob("tf-firstrun-snap-*")), [])
            finally:
                srv.shutdown()
                srv.server_close()

        if hasattr(signal, "SIGTERM"):
            srv_sig, url_sig, _ = start_mock_server(fault="sigterm_on_freeze")
            orig = signal.getsignal(signal.SIGTERM)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    scratch = Path(tmp) / "snap-sig"
                    scratch.mkdir()
                    with mock.patch.object(tempfile, "tempdir", str(scratch)), self.assertRaises(SystemExit) as ctx:
                        frc.check_session_freeze_thaw(url_sig, url_sig, None, 10.0)
                    self.assertEqual(ctx.exception.code, 128 + signal.SIGTERM)
                    self.assertEqual(list(scratch.glob("tf-firstrun-snap-*")), [])
                    self.assertEqual(signal.getsignal(signal.SIGTERM), orig)
            finally:
                srv_sig.shutdown()
                srv_sig.server_close()

    def test_public_receipt_hygiene_secret_redaction_and_cli_main(self):
        frc.assert_receipt_clean('{"ok": true, "host": "127.0.0.1"}', "# clean")
        root_seg = "/" + "ro" + "ot"
        for bad in (
            "/" + "Users" + "/alice/bin",
            "C:\\" + "Users" + "\\alice\\tf.exe",
            "C:\\" + "users" + "\\alice\\tf.exe",
            "c:\\" + "USERS" + "\\alice\\tf.exe",
            root_seg + " path",
            f"`{root_seg}`",
        ):
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                frc.assert_receipt_clean(json.dumps({"p": bad}), "# clean")
            with self.subTest(md=bad), self.assertRaises(AssertionError):
                frc.assert_receipt_clean('{"ok": true}', f"bin {bad}")
        bad_ip = ".".join(("10", "0", "0", "42"))
        with self.assertRaises(AssertionError):
            frc.assert_receipt_clean('{"ok": true}', f"host {bad_ip}")
        with self.assertRaises(ValueError):
            frc.assert_receipt_clean('{"ms": NaN}', "# clean")
        with self.assertRaises(AssertionError):
            frc.assert_receipt_clean('{"k": "sec-99"}', "# clean", api_key="sec-99")

        srv_err, url_err, _ = start_mock_server(fault="http_500")
        srv_ok, url_ok, st_ok = start_mock_server()
        try:
            secret = "tf-first-run-secret-8841"
            with mock.patch.dict(os.environ, {"TF_FRC_KEY": secret}):
                with self.assertRaises(RuntimeError) as ctx:
                    frc.run_check(frc.parse_args(["--url", url_err, "--api-key-env", "TF_FRC_KEY"]))
                self.assertNotIn(secret, str(ctx.exception))
                self.assertIn("[REDACTED]", str(ctx.exception))
                out_buf = []
                with mock.patch("builtins.print", side_effect=lambda txt: out_buf.append(txt)):
                    rc = frc.main(["--url", url_ok, "--api-key-env", "TF_FRC_KEY"])
                self.assertEqual(rc, 0)
                parsed = json.loads("".join(out_buf))
                self.assertEqual(parsed["status"], "PASS")
                self.assertNotIn(secret, "".join(out_buf))
                self.assertTrue(all(h == f"Bearer {secret}" for h in st_ok["auth_headers"]))
                raw_args = frc.build_parser().parse_args(["--url", url_ok, "--api-key-env", "TF_FRC_KEY"])
                self.assertEqual(frc.run_check(raw_args)["status"], "PASS")
        finally:
            srv_err.shutdown()
            srv_err.server_close()
            srv_ok.shutdown()
            srv_ok.server_close()


if __name__ == "__main__":
    unittest.main()
