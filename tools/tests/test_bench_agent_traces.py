#!/usr/bin/env python3
"""Unit and planted-fault tests for tools/bench_agent_traces.py."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_agent_traces as bench  # noqa: E402
import bench_agent_traces_schema as schema  # noqa: E402


def _token_hash(ids):
    return hashlib.sha256(",".join(str(t) for t in ids).encode("utf-8")).hexdigest()


def _msg_token_units(messages):
    """Map serialized messages into deterministic synthetic token units for prefix-reuse simulation."""
    units = []
    for idx, msg in enumerate(messages):
        raw = json.dumps(msg, sort_keys=True, separators=(",", ":"))
        scale = 6 if idx == 0 else 1
        units.extend(raw.split() * scale)
    return units


def start_mock_server(fault=None, cold_delay_s=0.025, warm_delay_s=0.001, chunk_delay_s=0.0005):
    """Start an in-process OpenAI-compatible + /v1/sessions/* mock server matching TensorFold wire envelopes."""
    state = {"fault": fault, "session_headers": [], "seen_prefixes": [], "auth_headers": [], "freeze_calls": 0}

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

        def _handle_sessions(self, body):
            if self.path == "/v1/sessions/control":
                h = hashlib.sha256(f"ctrl:{body['prompt']}:{body['steps']}".encode()).hexdigest()
                return self._send_json(200, {"object": "session.control", "continuation_hash": h})
            if self.path == "/v1/sessions/freeze":
                state["freeze_calls"] += 1
                snap_path = Path(body["tfsnap_path"])
                sh = hashlib.sha256(f"state:{body['prompt']}".encode()).hexdigest()
                payload = json.dumps({"prompt": body["prompt"], "state_hash": sh}).encode("utf-8")
                snap_path.write_bytes(payload)
                if state["fault"] == "sigterm_on_freeze":
                    signal.raise_signal(signal.SIGTERM)
                return self._send_json(200, {
                    "object": "session.frozen", "state_hash": sh, "freeze_ms": 1.25, "compression_ratio": 2.4,
                    "tfsnap_sha256": hashlib.sha256(payload).hexdigest(),
                })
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
                    "object": "session.thawed", "continuation_hash": h, "exact_match": exact, "thaw_ms": 0.65,
                    "continuation_tokens": [1, 2], "continuation_text": "ok", "tool_state": "{}",
                    "receipt": {"state_hash": rcpt_state, "continuation_hash": h, "exact_match": exact},
                })
            return self._send_json(404, {"error": "unknown route"})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.loads(raw.decode("utf-8"))
            if state["fault"] == "redirect_302":
                self.send_response(302)
                self.send_header("Location", "http://127.0.0.1:9/steal")
                self.end_headers()
                return
            if self.path.startswith("/v1/sessions/"):
                return self._handle_sessions(body)
            if self.path != "/v1/chat/completions":
                return self._send_json(404, {"error": "not found"})

            sess_hdr = self.headers.get("X-TensorFold-Session-Id")
            state["session_headers"].append(sess_hdr)
            state["auth_headers"].append(self.headers.get("Authorization"))
            active_fault = state["fault"]
            if active_fault == "http_500":
                secret = (self.headers.get("Authorization") or "").replace("Bearer ", "")
                return self._send_json(500, {"error": f"boom {secret}"})
            if active_fault == "nan_timing":
                raw_nan = (
                    b'{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],'
                    b'"usage":{"prompt_tokens":10,"completion_tokens":2},"tensorfold":{"tokens_per_second":NaN}}'
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_nan)))
                self.end_headers()
                self.wfile.write(raw_nan)
                return

            units = _msg_token_units(body["messages"])
            prompt_toks = max(1, len(units))
            cached_toks = 0
            for prev in state["seen_prefixes"][-4:]:
                lo, hi = 0, min(len(prev), len(units))
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if prev[:mid] == units[:mid]:
                        lo = mid
                    else:
                        hi = mid - 1
                cached_toks = max(cached_toks, lo)
            state["seen_prefixes"].append(units)
            if active_fault == "bad_cached_tokens":
                cached_toks = prompt_toks + 5

            time.sleep(warm_delay_s if cached_toks > 0 else cold_delay_s)
            turn_idx = sum(1 for m in body["messages"] if m.get("role") == "user")
            need_tool = body.get("tool_choice") == "required"
            seed_key = json.dumps(body["messages"], sort_keys=True)
            digest = hashlib.sha256(seed_key.encode("utf-8")).digest()
            tok_ids = [100 + (digest[i] % 50) for i in range(6)]
            if active_fault == "greedy_drift" and sess_hdr and sess_hdr.endswith("-r2") and turn_idx == 2:
                tok_ids[0] ^= 1

            tool_name = "read_file"
            tools_decl = body.get("tools") or []
            if tools_decl:
                tool_name = tools_decl[(turn_idx - 1) % len(tools_decl)]["function"]["name"]
            tool_args = json.dumps({"path": f"mod_{turn_idx}.zig", "pattern": "kv", "old": "a", "new": "b", "target": "t"})
            if active_fault == "malformed_tool_args":
                tool_args = "{not-valid-json"

            replay = sess_hdr and sess_hdr.endswith("-r2")
            if replay and active_fault == "argument_drift":
                tool_args = '{"path":"other.zig"}'
            call_id = "another-id" if replay and active_fault == "id_drift" else f"call_{turn_idx}"
            thought = "other" if replay and active_fault == "reasoning_drift" else ""
            emit_tool = need_tool and active_fault != "silent_tool_drop"
            usage = {
                "prompt_tokens": prompt_toks, "completion_tokens": len(tok_ids),
                "total_tokens": prompt_toks + len(tok_ids),
                "prompt_tokens_details": {"cached_tokens": cached_toks},
            }
            tf_block = {
                "tokens_per_second": 125.0,
                "time_to_first_token": 0.012 if cached_toks == 0 else 0.001,
                "token_ids": tok_ids,
                "token_sha256": _token_hash(tok_ids),
            }

            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = [{"choices": [{"delta": {"reasoning_content": thought}}]}] if thought else []
                if active_fault == "bad_sse_tool_delta":
                    chunks.append({"choices": [{"delta": {"tool_calls": ["corrupt-item"]}}]})
                elif emit_tool:
                    half = len(tool_args) // 2
                    chunks.append({"choices": [{"delta": {"tool_calls": [{"index": 0, "id": call_id, "type": "function", "function": {"name": tool_name, "arguments": tool_args[:half]}}]}}]})
                    chunks.append({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": tool_args[half:]}}]}}]})
                else:
                    chunks.append({"choices": [{"delta": {"content": f"step-{turn_idx} "}}]})
                    chunks.append({"choices": [{"delta": {"content": "verified."}}]})
                chunks.append({"choices": [{"delta": {}, "finish_reason": "tool_calls" if emit_tool else "stop"}], "tensorfold": tf_block})
                chunks.append({"choices": [], "usage": usage})
                try:
                    for i, ch in enumerate(chunks):
                        if i == 1:
                            time.sleep(chunk_delay_s)
                        self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):
                    return
                return

            msg = {"role": "assistant", "content": "" if emit_tool else f"step-{turn_idx} verified."}
            if thought:
                msg["reasoning_content"] = thought
            if active_fault == "bad_json_tool_calls":
                msg["tool_calls"] = ""
            elif emit_tool:
                msg["tool_calls"] = [{"id": call_id, "type": "function", "function": {"name": tool_name, "arguments": tool_args}}]
            self._send_json(200, {
                "choices": [{"message": msg, "finish_reason": "tool_calls" if emit_tool else "stop"}],
                "usage": usage, "tensorfold": tf_block,
            })

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}", state


class AgentTraceBenchTest(unittest.TestCase):
    """End-to-end and fault-injection tests for tools/bench_agent_traces.py."""

    def test_builtin_48_turn_trace_streaming_reuse_and_repeat_parity(self):
        srv, url, state = start_mock_server()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                out_dir = Path(tmp) / "receipt"
                args = bench.parse_args([
                    "--url", url, "--turns", "48", "--prefix-blocks", "24",
                    "--verify-repeat", "--out-dir", str(out_dir), "--rev", "v1.5.0",
                ])
                receipt = bench.run_benchmark(args)
                s = receipt["summary"]
                self.assertEqual(receipt["status"], "PASS")
                self.assertEqual(s["turns_completed"], 48)
                self.assertTrue(all(t["hash_basis"] == "token_ids" for t in receipt["turns"]))
                self.assertGreater(s["warm_prefix_reuse_ratio"], 0.96)
                self.assertGreater(s["cold_turn1_ttft_ms"], s["warm_turns_ttft_p50_ms"])
                self.assertGreater(s["ttft_cold_to_warm_speedup"], 1.0)
                self.assertGreater(s["mean_decode_tok_s"], 0.0)
                self.assertEqual(s["tool_calls_valid"], 24)
                self.assertEqual(s["silent_tool_drops"], 0)
                self.assertEqual(s["malformed_tool_calls"], 0)
                self.assertTrue(s["greedy_hash_invariant"])
                self.assertEqual(len(state["session_headers"]), 96)
                self.assertTrue(all(h and h.startswith("tf-trace-") for h in state["session_headers"]))
                self.assertTrue((out_dir / "agent-trace-receipt.json").is_file())
                self.assertTrue((out_dir / "agent-trace-receipt.md").is_file())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_jsonl_trace_loader_and_pause_boundary_freeze_resume(self):
        srv1, url1, st1 = start_mock_server(cold_delay_s=0.002, warm_delay_s=0.001)
        srv2, url2, st2 = start_mock_server(cold_delay_s=0.002, warm_delay_s=0.001)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                trace_path = Path(tmp) / "coding.jsonl"
                scratch = Path(tmp) / "scratch-tmp"
                scratch.mkdir()
                lines = [
                    json.dumps({"type": "session", "system": "Deterministic coding session.", "tools": list(schema.CODING_TOOLS)}),
                    json.dumps({"turn": 1, "user": "Read target module.", "expect_tool_call": True}),
                    json.dumps({"turn": 2, "user": "Review findings before pause.", "expect_tool_call": False, "pause_boundary": True}),
                    json.dumps({"turn": 3, "user": "Run final check.", "expect_tool_call": True}),
                ]
                trace_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
                args = bench.parse_args([
                    "--url", url1, "--resume-url", url2, "--trace-file", str(trace_path),
                    "--check-session-freeze", "--no-stream",
                ])
                with mock.patch.object(tempfile, "tempdir", str(scratch)):
                    receipt = bench.run_benchmark(args)
                self.assertEqual(receipt["trace"]["label"], "coding.jsonl")
                self.assertTrue(all(t["hash_basis"] == "token_ids" for t in receipt["turns"]))
                self.assertEqual(receipt["turns"][0]["ttft_ms"], 12.0)
                self.assertEqual(receipt["turns"][1]["ttft_ms"], 1.0)
                self.assertEqual(receipt["summary"]["mean_decode_tok_s"], 125.0)
                self.assertTrue(receipt["summary"]["greedy_hash_invariant"])
                fr = receipt["summary"]["freeze_resume"]
                self.assertTrue(fr["checked"] and fr["exact_match"])
                self.assertEqual(fr["pause_turn"], 2)
                self.assertEqual(st1["freeze_calls"], 1)
                self.assertEqual(list(scratch.glob("tf-trace-snap-*")), [])
                self.assertEqual(len(st2["session_headers"]), 3)
        finally:
            srv1.shutdown()
            srv1.server_close()
            srv2.shutdown()
            srv2.server_close()

    def test_jsonl_loader_rejects_malformed_traces(self):
        bad_cases = [
            "",
            "[1, 2, 3]\n",
            '{"turn": 1}\n',
            '{"turn": 1, "user": "hi", "max_tokens": 0}\n',
            '{"turn": 1, "user": "hi", "expect_tool_call": "yes"}\n',
            '{"turn": 1, "user": "hi", "tool_results": [{"name": "x"}]}\n',
            '{"turn": 1, "user": "hi", "max_tokens": NaN}\n',
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for idx, payload in enumerate(bad_cases):
                p = Path(tmp) / f"bad-{idx}.jsonl"
                p.write_text(payload, encoding="utf-8")
                with self.subTest(idx=idx), self.assertRaises(ValueError):
                    schema.load_jsonl_trace(p)

    def test_prefix_reuse_math_and_cached_overflow_rejection(self):
        self.assertEqual(
            bench.extract_usage({"prompt_tokens": 200, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 195}}),
            (200, 195, 10),
        )
        with self.assertRaises(ValueError):
            bench.extract_usage({"prompt_tokens": 50, "completion_tokens": 10, "prompt_tokens_details": {"cached_tokens": 51}})
        srv, url, _ = start_mock_server(fault="bad_cached_tokens", cold_delay_s=0.001, warm_delay_s=0.001)
        try:
            args = bench.parse_args(["--url", url, "--turns", "2", "--no-stream"])
            with self.assertRaises(ValueError):
                bench.run_benchmark(args)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_silent_tool_drop_and_malformed_tool_calls_fail_closed(self):
        cases = (
            ("silent_tool_drop", False, AssertionError),
            ("malformed_tool_args", False, (AssertionError, ValueError)),
            ("bad_sse_tool_delta", False, AssertionError),
            ("bad_json_tool_calls", True, AssertionError),
        )
        for fault, no_stream, exc_type in cases:
            srv, url, _ = start_mock_server(fault=fault, cold_delay_s=0.001, warm_delay_s=0.001)
            try:
                argv = ["--url", url, "--turns", "2"] + (["--no-stream"] if no_stream else [])
                with self.subTest(fault=fault), self.assertRaises(exc_type):
                    bench.run_benchmark(bench.parse_args(argv))
            finally:
                srv.shutdown()
                srv.server_close()

    def test_repeat_compares_rendered_reply_even_when_token_ids_match(self):
        for fault in ("argument_drift", "reasoning_drift", "id_drift"):
            srv, url, _ = start_mock_server(fault=fault, cold_delay_s=0.001)
            try:
                for flags in ([], ["--no-stream"]):
                    with self.subTest(fault=fault, flags=flags):
                        args = bench.parse_args(["--url", url, "--turns", "1", "--verify-repeat", *flags])
                        if fault == "id_drift":
                            self.assertTrue(bench.run_benchmark(args)["summary"]["greedy_hash_invariant"])
                        else:
                            with self.assertRaisesRegex(AssertionError, "output divergence at turn 1"):
                                bench.run_benchmark(args)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_greedy_divergence_fails_closed(self):
        srv, url, _ = start_mock_server(fault="greedy_drift", cold_delay_s=0.001, warm_delay_s=0.001)
        try:
            args = bench.parse_args(["--url", url, "--turns", "3", "--verify-repeat"])
            with self.assertRaises(AssertionError) as ctx:
                bench.run_benchmark(args)
            self.assertIn("greedy hash divergence at turn 2", str(ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()

    def test_http_error_redacts_secret_and_nan_timing_fails_closed(self):
        srv_err, url_err, _ = start_mock_server(fault="http_500", cold_delay_s=0.001, warm_delay_s=0.001)
        srv_nan, url_nan, _ = start_mock_server(fault="nan_timing", cold_delay_s=0.001, warm_delay_s=0.001)
        try:
            secret = "tf-secret-token-9981"
            with mock.patch.dict(os.environ, {"TF_BENCH_TEST_KEY": secret}):
                args = bench.parse_args(["--url", url_err, "--turns", "1", "--api-key-env", "TF_BENCH_TEST_KEY"])
                with self.assertRaises(RuntimeError) as ctx:
                    bench.run_benchmark(args)
                self.assertNotIn(secret, str(ctx.exception))
                self.assertIn("[REDACTED]", str(ctx.exception))
            args_nan = bench.parse_args(["--url", url_nan, "--turns", "1", "--no-stream"])
            with self.assertRaises(ValueError):
                bench.run_benchmark(args_nan)
        finally:
            srv_err.shutdown()
            srv_err.server_close()
            srv_nan.shutdown()
            srv_nan.server_close()

    def test_freeze_thaw_faults_unmatched_pause_and_sigterm_cleanup(self):
        for fault in ("freeze_drift", "state_drift"):
            srv, url, _ = start_mock_server(fault=fault, cold_delay_s=0.001, warm_delay_s=0.001)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    scratch = Path(tmp) / "scratch-tmp"
                    scratch.mkdir()
                    args = bench.parse_args(["--url", url, "--turns", "2", "--check-session-freeze", "--no-stream"])
                    with mock.patch.object(tempfile, "tempdir", str(scratch)), self.assertRaises(AssertionError):
                        bench.run_benchmark(args)
                    self.assertEqual(list(scratch.glob("tf-trace-snap-*")), [])
            finally:
                srv.shutdown()
                srv.server_close()

        srv_ok, url_ok, _ = start_mock_server(cold_delay_s=0.001, warm_delay_s=0.001)
        try:
            args = bench.parse_args([
                "--url", url_ok, "--turns", "2", "--no-stream", "--check-session-freeze", "--pause-turn", "999",
            ])
            with self.assertRaises(ValueError):
                bench.run_benchmark(args)
        finally:
            srv_ok.shutdown()
            srv_ok.server_close()

        if hasattr(signal, "SIGTERM"):
            srv_sig, url_sig, _ = start_mock_server(fault="sigterm_on_freeze", cold_delay_s=0.001, warm_delay_s=0.001)
            orig_handler = signal.getsignal(signal.SIGTERM)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    scratch = Path(tmp) / "scratch-sig"
                    scratch.mkdir()
                    with mock.patch.object(tempfile, "tempdir", str(scratch)), self.assertRaises(SystemExit) as ctx:
                        bench.run_freeze_resume_check(url_sig, url_sig, "prompt", 1, 4, None, 10.0)
                    self.assertEqual(ctx.exception.code, 128 + signal.SIGTERM)
                    self.assertEqual(list(scratch.glob("tf-trace-snap-*")), [])
                    self.assertEqual(signal.getsignal(signal.SIGTERM), orig_handler)
            finally:
                srv_sig.shutdown()
                srv_sig.server_close()

    def test_loopback_bypasses_ambient_http_proxy_and_refuses_redirects(self):
        srv, url, _ = start_mock_server(cold_delay_s=0.001, warm_delay_s=0.001)
        srv_redir, url_redir, _ = start_mock_server(fault="redirect_302", cold_delay_s=0.001, warm_delay_s=0.001)
        try:
            proxy_env = {
                "HTTP_PROXY": "http://127.0.0.1:1", "http_proxy": "http://127.0.0.1:1",
                "ALL_PROXY": "http://127.0.0.1:1", "NO_PROXY": "", "no_proxy": "",
            }
            with mock.patch.dict(os.environ, proxy_env):
                receipt = bench.run_benchmark(bench.parse_args(["--url", url, "--turns", "3"]))
                self.assertEqual(receipt["status"], "PASS")
            secret = "tf-redir-key-4412"
            with mock.patch.dict(os.environ, {"TF_REDIR_KEY": secret}):
                args = bench.parse_args(["--url", url_redir, "--turns", "1", "--api-key-env", "TF_REDIR_KEY"])
                with self.assertRaises(RuntimeError) as ctx:
                    bench.run_benchmark(args)
                self.assertIn("HTTP redirect (302) refused", str(ctx.exception))
                self.assertNotIn(secret, str(ctx.exception))
        finally:
            srv.shutdown()
            srv.server_close()
            srv_redir.shutdown()
            srv_redir.server_close()

    def test_public_receipt_hygiene_rejects_paths_ips_nan_and_secrets(self):
        schema.assert_public_receipt_clean('{"ok": true, "host": "127.0.0.1"}', "# clean")
        root_seg = "/" + "ro" + "ot"
        bad_samples = (
            "/" + "Users" + "/alice/trace.jsonl",
            "C:\\" + "Users" + "\\alice\\trace.jsonl",
            "C:\\" + "users" + "\\alice\\trace.jsonl",
            "c:\\" + "USERS" + "\\alice\\trace.jsonl",
            root_seg + " trace",
            f"`{root_seg}`",
        )
        for bad in bad_samples:
            with self.subTest(bad=bad), self.assertRaises(AssertionError):
                schema.assert_public_receipt_clean(json.dumps({"p": bad}), "# clean")
            with self.subTest(md_bad=bad), self.assertRaises(AssertionError):
                schema.assert_public_receipt_clean('{"ok": true}', f"trace {bad}")
        bad_ip = ".".join(("10", "0", "0", "42"))
        with self.assertRaises(AssertionError):
            schema.assert_public_receipt_clean('{"ok": true}', f"endpoint {bad_ip}")
        with self.assertRaises(ValueError):
            schema.assert_public_receipt_clean('{"ms": NaN}', "# clean")
        with self.assertRaises(AssertionError):
            schema.assert_public_receipt_clean('{"k": "secret-val"}', "# clean", api_key="secret-val")

    def test_cli_main_url_guards_auth_origin_and_parserless_api_key(self):
        for bad_url in ("ftp://127.0.0.1:8080", "http://u:p@127.0.0.1:8080", "http://127.0.0.1:8080?x=1"):
            with self.subTest(bad_url=bad_url), self.assertRaises(ValueError):
                bench.validate_url(bad_url)
        self.assertTrue(bench._same_auth_origin("http://127.0.0.1:8080", "http://127.0.0.1:8081"))
        self.assertFalse(bench._same_auth_origin("https://api.example.com:8443", "http://api.example.com:8443"))
        self.assertFalse(bench._same_auth_origin("https://a.example.com", "https://b.example.com"))

        srv, url, state = start_mock_server(cold_delay_s=0.001, warm_delay_s=0.001)
        try:
            with self.assertRaises(ValueError):
                bench.run_benchmark(bench.parse_args(["--url", url, "--turns", "1", "--verify-repeat", "--temperature", "0.5"]))
            secret = "tf-live-key-7731"
            with mock.patch.dict(os.environ, {"TF_TRACE_KEY": secret}):
                out_buf = []
                with mock.patch("builtins.print", side_effect=lambda txt: out_buf.append(txt)):
                    rc = bench.main(["--url", url, "--turns", "2", "--api-key-env", "TF_TRACE_KEY"])
                self.assertEqual(rc, 0)
                summary = json.loads("".join(out_buf))
                self.assertEqual(summary["status"], "PASS")
                self.assertEqual(summary["turns"], 2)
                self.assertNotIn(secret, "".join(out_buf))
                self.assertEqual(state["auth_headers"], [f"Bearer {secret}", f"Bearer {secret}"])
                raw_args = bench.build_parser().parse_args(["--url", url, "--turns", "1", "--api-key-env", "TF_TRACE_KEY"])
                self.assertEqual(bench.run_benchmark(raw_args)["status"], "PASS")
                self.assertEqual(state["auth_headers"][-1], f"Bearer {secret}")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("TF_MISSING_KEY_99", None)
                bad_args = bench.build_parser().parse_args(["--url", url, "--turns", "1", "--api-key-env", "TF_MISSING_KEY_99"])
                with self.assertRaises(ValueError):
                    bench.run_benchmark(bad_args)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
