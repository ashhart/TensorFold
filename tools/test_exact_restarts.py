"""tools/exact_restarts.py low-level checks against a stub server scripting its own token_ids."""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import threading
import urllib.error
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
import exact_receipt as rc  # noqa: E402
import exact_restarts as er  # noqa: E402

BASE_IDS = list(range(100, 116))
FAILING_BINARY = b"#!/bin/sh\nexit 1\n"
PROMPT = {"name": "p", "kind": "completion", "prompt": "x"}
RECEIPT_PROMPT = {"name": "near-tie", "kind": "chat", "prompt": "Choose one and explain.",
                  "followup": "Now give the other one.", "expected_token_ids": list(range(8)),
                  "near_tie_offset": 0, "recording_sha256": "a" * 64,
                  "near_tie": {"ids": [0, 1], "logits": [16.0, 15.9375], "position": 0}}


class Stub(BaseHTTPRequestHandler):
    ids = []

    def do_POST(self):  # noqa: N802 (the library's name)
        self.rfile.read(int(self.headers["Content-Length"]))
        data = json.dumps({"tensorfold": {"token_ids": Stub.ids}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.end_headers()

    def log_message(self, *a):
        pass


class ExactRestartTests(unittest.TestCase):
    def setUp(self):
        self.httpd = HTTPServer(("127.0.0.1", 0), Stub)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.httpd.server_port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join()

    def collect(self):
        return er.collect(self.base, [PROMPT], 16)

    def test_identical_runs_report_no_flip(self):
        Stub.ids = BASE_IDS
        runs = {"a": self.collect(), "b": self.collect()}
        part = er.compare(["p"], runs)
        self.assertEqual(part["flips"], 0)
        self.assertIsNone(part["rows"][0]["first_diff"])

    def test_one_token_flip_is_found_at_its_position(self):
        for pos in (0, 7, 15):
            with self.subTest(pos=pos):
                Stub.ids = BASE_IDS
                first = self.collect()
                flipped = BASE_IDS.copy()
                flipped[pos] += 1000
                Stub.ids = flipped
                part = er.compare(["p"], {"a": first, "b": self.collect()})
                self.assertEqual(part["flips"], 1)
                self.assertEqual(part["rows"][0]["first_diff"], pos)

    def test_shorter_run_flips_at_the_first_missing_position(self):
        Stub.ids = BASE_IDS
        first = self.collect()
        Stub.ids = BASE_IDS[:9]
        part = er.compare(["p"], {"a": first, "b": self.collect()})
        self.assertEqual(part["rows"][0]["first_diff"], 9)

    def test_server_that_fails_to_start_is_named(self):
        bad = er.Server([sys.executable, "-c", "import sys; sys.exit(3)"], port=1)
        with self.assertRaisesRegex(er.ServerFailed, "exited 3"):
            bad.__enter__()
        bad.stop()

    def test_request_ids_reads_the_tensorfold_block(self):
        Stub.ids = BASE_IDS[:4]
        self.assertEqual(er.request_ids(self.base, PROMPT, 4), BASE_IDS[:4])

    def test_a_busy_peer_error_fails_the_run(self):
        calls = []

        def fake(base, item, tokens, api_key=None, timeout=600):
            calls.append(1)
            if len(calls) > 1:
                raise urllib.error.HTTPError(base, 500, "peer failed", {}, None)
            return BASE_IDS

        with patch.object(er, "request_ids", fake):
            with self.assertRaisesRegex(urllib.error.HTTPError, "peer failed"):
                er.collect("http://127.0.0.1:1", [PROMPT], 16, busy=3)

    def test_a_busy_peer_with_different_tokens_fails_the_run(self):
        calls = []

        def fake(base, item, tokens, api_key=None, timeout=600):
            calls.append(1)
            return BASE_IDS if len(calls) == 1 else BASE_IDS[:3] + [999] + BASE_IDS[4:]

        with patch.object(er, "request_ids", fake):
            with self.assertRaisesRegex(RuntimeError, "busy peer"):
                er.collect("http://127.0.0.1:1", [PROMPT], 16, busy=3)

    def test_fresh_server_disables_prompt_cache(self):
        argv = er.serve_argv("binary", "model", 8081, 8, "draft", cache_disabled=True)
        self.assertEqual(argv[-2:], ["--prompt-cache-gib", "0"])
        self.assertIn("--parallel", argv)
        self.assertIn("--drafter", argv)

    def launch_failure_receipt(self, candidate=False, existing=False):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "reference.bin"
            prompts, output = Path(tmp) / "prompts.json", Path(tmp) / "report.json"
            if existing:
                missing.write_bytes(FAILING_BINARY)
                missing.chmod(0o755)
            prompts.write_text(json.dumps([RECEIPT_PROMPT]))
            argv = ["exact_restarts.py", "--bin", str(missing), "--model", "public-model",
                    "--prompts", str(prompts), "--output", str(output),
                    "--checkpoint-id", "public-checkpoint", "--checkpoint-sha256", "b" * 64,
                    "--family", "public-family", "--quant", "public-quant", "--streams", "1",
                    "--sampling", "greedy", "--stops", "budget", "--skip", "restart", "--skip", "draft"]
            if candidate:
                argv += ["--candidate-bin", str(Path(tmp) / "missing-candidate.bin"),
                         "--build-id", "public-reference"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                code = er.main()
            return code, json.loads(output.read_text())

    def test_output_cannot_replace_the_selected_input(self):
        rows = [{"ids": [i, 99], "logits": [16.0, 15.9375], "position": i + 2} for i in range(8)]
        trace = {"name": "raw", "prompt": [1, 2], "tokens": list(range(8)), "top2": rows}
        recording = {"schema": 1, "identity": {"checkpoint": "public-checkpoint"}, "traces": [trace]}
        for flag, data in (("--prompts", [RECEIPT_PROMPT]), ("--recording", recording)):
            for alias in ("same", "hardlink"):
                with self.subTest(flag=flag, alias=alias), tempfile.TemporaryDirectory() as tmp:
                    source = Path(tmp) / "input.json"
                    original = json.dumps(data).encode()
                    source.write_bytes(original)
                    output = source
                    if alias == "hardlink":
                        output = Path(tmp) / "report.json"
                        output.hardlink_to(source)
                    argv = ["--base", "http://127.0.0.1:8080", "--build-id", "test", flag, str(source),
                            "--output", str(output), "--checkpoint-id", "public-checkpoint",
                            "--checkpoint-sha256", "b" * 64, "--family", "demo", "--quant", "demo",
                            "--near-tie-cases", "1", "--lookback", "0", "--near-tie-tokens", "8"]
                    errors = io.StringIO()
                    with patch.object(er, "_run_matrix_guarded") as run, contextlib.redirect_stdout(io.StringIO()), \
                            contextlib.redirect_stderr(errors):
                        run.side_effect = lambda _, base, p, a, f: er.empty_matrix(a)
                        with self.assertRaises(SystemExit) as caught:
                            er.main(argv)
                    self.assertEqual(caught.exception.code, 2)
                    self.assertIn("--output", errors.getvalue().splitlines()[-1])
                    run.assert_not_called()
                    self.assertEqual(source.read_bytes(), original)
                    self.assertTrue(source.samefile(output))

    def test_missing_reference_binary_writes_failure_receipt(self):
        code, report = self.launch_failure_receipt()
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["builds"], {"reference": None})
        self.assertEqual(report["failures"], [{"request": "runtime:reference", "runtime": "reference",
                                               "reason": "server launch or readiness failed"}])

    def test_missing_candidate_binary_writes_failure_receipt(self):
        code, report = self.launch_failure_receipt(candidate=True)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")
        self.assertEqual(report["builds"], {"reference": "public-reference", "candidate": None})
        self.assertIn({"request": "runtime:candidate", "runtime": "candidate",
                       "reason": "server launch or readiness failed"}, report["failures"])

    def test_existing_binary_launch_failure_keeps_its_hash(self):
        code, report = self.launch_failure_receipt(existing=True)
        self.assertEqual(code, 1)
        self.assertEqual(report["status"], "fail")
        expected = "sha256:" + hashlib.sha256(FAILING_BINARY).hexdigest()
        self.assertEqual(report["builds"], {"reference": expected})

    def test_compare_flags_missing_prompts_and_handles_empty_runs(self):
        self.assertEqual(er.compare(["p"], {}), {"rows": [], "flips": 0, "total": 0})
        missing_base = er.compare(["p"], {"a": {}, "b": {"p": BASE_IDS}})
        self.assertEqual(missing_base["flips"], 1)
        self.assertEqual(missing_base["rows"][0]["first_diff"], 0)
        null_candidate = er.compare(["p"], {"a": {"p": BASE_IDS}, "b": {"p": None}})
        self.assertEqual(null_candidate["flips"], 1)
        self.assertEqual(null_candidate["rows"][0]["first_diff"], 0)

    def test_request_ids_and_main_reject_null_nested_objects(self):
        class NullTensorfoldStub(Stub):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"tensorfold": null}')

        httpd = HTTPServer(("127.0.0.1", 0), NullTensorfoldStub)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            with self.assertRaisesRegex(RuntimeError, "tensorfold.token_ids"):
                er.request_ids(f"http://127.0.0.1:{httpd.server_port}", PROMPT, 4)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join()

        with tempfile.TemporaryDirectory() as tmp:
            bad_prompt = dict(RECEIPT_PROMPT, near_tie=None)
            prompts, output = Path(tmp) / "prompts.json", Path(tmp) / "report.json"
            prompts.write_text(json.dumps([bad_prompt]))
            argv = ["exact_restarts.py", "--base", "http://127.0.0.1:1", "--build-id", "b1",
                    "--prompts", str(prompts), "--output", str(output),
                    "--checkpoint-id", "c1", "--checkpoint-sha256", "b" * 64,
                    "--family", "f1", "--quant", "q1"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    er.main()
            self.assertEqual(raised.exception.code, 2)



CHAT = {"messages": [{"role": "user", "content": "q"}]}


def chat_choice(**message):
    return {"finish_reason": "length", "message": message}


def sse(*chunks, done=True):
    text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (text + ("data: [DONE]\n\n" if done else "")).encode()


def delta(**d):
    return {"choices": [{"delta": d, "finish_reason": None}]}


class FieldDigestTests(unittest.TestCase):
    def test_absent_null_and_empty_are_three_values_and_bytes_count(self):
        seen = {rc.text_digest({}, "content"), rc.text_digest({"content": None}, "content"),
                rc.text_digest({"content": ""}, "content")}
        self.assertEqual(len(seen), 3)
        self.assertEqual(rc.text_digest({}, "content"), "absent")
        self.assertEqual(rc.text_digest({"content": None}, "content"), "null")
        # NFC and NFD spell the same text in different bytes; a lone surrogate is kept, not replaced
        self.assertNotEqual(rc.text_digest({"c": "\u00e9"}, "c"), rc.text_digest({"c": "e\u0301"}, "c"))
        self.assertNotEqual(rc.text_digest({"c": "\ud800"}, "c"), rc.text_digest({"c": "\ufffd"}, "c"))
        with self.assertRaises(ValueError):
            rc.text_digest({"content": 5}, "content")

    def test_tool_calls_compare_names_and_argument_bytes_in_order_without_ids(self):
        def call(name, args, ident):
            return {"id": ident, "type": "function", "function": {"name": name, "arguments": args}}

        one = {"tool_calls": [call("a", '{"x":1}', "id-1"), call("b", "{}", "id-2")]}
        same = {"tool_calls": [call("a", '{"x":1}', "id-9"), call("b", "{}", "id-8")]}
        self.assertEqual(rc.calls_digest(one), rc.calls_digest(same))
        spaced = {"tool_calls": [call("a", '{"x": 1}', "id-1"), call("b", "{}", "id-2")]}
        swapped = {"tool_calls": list(reversed(one["tool_calls"]))}
        renamed = {"tool_calls": [call("c", '{"x":1}', "id-1"), call("b", "{}", "id-2")]}
        digests = {rc.calls_digest(x) for x in (one, spaced, swapped, renamed, {}, {"tool_calls": None},
                                               {"tool_calls": []})}
        self.assertEqual(len(digests), 7)

    def test_reply_fields_bind_the_prompt_and_ignore_transport_ids(self):
        base = rc.reply_fields(CHAT, chat_choice(content="x"))
        other = rc.reply_fields({"messages": [{"role": "user", "content": "r"}]}, chat_choice(content="x"))
        self.assertEqual(set(base), set(rc.FIELDS))
        self.assertNotEqual(base["prompt"], other["prompt"])
        moved = rc.reply_fields(CHAT, {**chat_choice(content="x"), "index": 3, "id": "x", "created": 1})
        self.assertEqual(base, moved)
        self.assertEqual(rc.reply_fields(CHAT, {"finish_reason": "length", "message": None})["content"], "null")
        self.assertEqual(rc.reply_fields(CHAT, {"finish_reason": "length"})["content"], "absent")
        text = rc.reply_fields({"prompt": "q"}, {"finish_reason": "stop", "text": ""})
        self.assertEqual((text["reasoning"], text["tool_calls"]), ("absent", "absent"))
        self.assertNotEqual(text["finish_reason"], base["finish_reason"])

    def test_a_comparison_with_equal_tokens_but_other_bytes_is_not_equal(self):
        def made(content, fields=True):
            value = rc.result("r", {"name": "p"}, "greedy", "budget", 1, False, "cold", 0, [1, 2], 0, "length",
                              0.1, 0.1, 0, 0)
            if fields:
                value["fields"] = rc.reply_fields(CHAT, chat_choice(content=content))
            return value

        row = rc.comparison("repeatability", "p", "a", made("x"), "b", made("x "))
        self.assertEqual((row["first_diff"], row["field_diffs"], row["equal"]), (None, ["content"], False))
        self.assertTrue(rc.comparison("repeatability", "p", "a", made("x"), "b", made("x"))["equal"])
        missing = rc.comparison("restart", "p", "a", made("x"), "b", made("x", fields=False))
        self.assertEqual(missing["field_diffs"], list(rc.FIELDS))
        self.assertFalse(missing["equal"])

    def test_a_stream_rebuilds_in_order_and_keeps_null_and_absent_apart(self):
        tail = {"choices": [{"delta": {}, "finish_reason": "length"}], "tensorfold": {"token_ids": [1]}}
        call = {"index": 0, "id": "c1", "function": {"name": "f", "arguments": '{"a'}}
        reply = rc.rebuild_stream(sse(delta(role="assistant"), delta(content="ab"), delta(content="c"),
                                      delta(tool_calls=[call]),
                                      delta(tool_calls=[{"index": 0, "function": {"arguments": '":1}'}}]), tail),
                                  True)
        message = reply["choices"][0]["message"]
        self.assertEqual(message["content"], "abc")
        self.assertNotIn("reasoning_content", message)
        self.assertEqual(message["tool_calls"], [{"function": {"name": "f", "arguments": '{"a":1}'}}])
        self.assertEqual((reply["choices"][0]["finish_reason"], reply["tensorfold"]),
                         ("length", {"token_ids": [1]}))
        nulls = rc.rebuild_stream(sse(delta(content=None), tail), True)["choices"][0]["message"]
        self.assertEqual(nulls, {"content": None})
        with self.assertRaisesRegex(ValueError, "DONE"):
            rc.rebuild_stream(sse(delta(content="a"), tail, done=False), True)
        with self.assertRaisesRegex(ValueError, "tool call"):
            rc.rebuild_stream(sse(delta(tool_calls=["x"]), tail), True)
        last = {"choices": [{"text": "b", "finish_reason": "stop"}]}
        text = rc.rebuild_stream(sse({"choices": [{"text": "a"}]}, last), False)
        self.assertEqual(text["choices"][0], {"finish_reason": "stop", "text": "ab"})

    def test_a_stream_without_text_rebuilds_the_content_the_whole_reply_writes(self):
        tail = {"choices": [{"delta": {}, "finish_reason": "length"}]}
        role = delta(role="assistant")
        call = {"index": 0, "id": "c1", "function": {"name": "f", "arguments": "{}"}}
        calls = [{"id": "c2", "type": "function", "function": {"name": "f", "arguments": "{}"}}]

        def diffs(chunks, **whole):
            streamed = rc.rebuild_stream(sse(*chunks, tail), True)["choices"][0]
            ours = rc.reply_fields(CHAT, streamed)
            theirs = rc.reply_fields(CHAT, chat_choice(role="assistant", **whole))
            return [f for f in rc.FIELDS if ours[f] != theirs[f]]

        thinking = (role, delta(reasoning_content="thin"), delta(reasoning_content="king"))
        empty_thought = (role, delta(reasoning_content=""))
        self.assertEqual(diffs(thinking, content="", reasoning_content="thinking"), [])
        self.assertEqual(diffs((role, delta(tool_calls=[call])), content=None, tool_calls=calls), [])
        empty_then_call = (role, delta(content=""), delta(tool_calls=[call]))
        self.assertEqual(diffs(empty_then_call, content=None, tool_calls=calls), [])
        self.assertEqual(diffs(empty_thought, content=""), [])
        # real differences still count
        self.assertEqual(diffs(thinking, content="hi", reasoning_content="thinking"), ["content"])
        self.assertEqual(diffs((role,), content=None), ["content"])
        self.assertEqual(diffs((role, delta(tool_calls=[call])), content="", tool_calls=calls), ["content"])
        self.assertEqual(diffs(empty_thought, content="", reasoning_content=""), ["reasoning"])
        self.assertEqual(diffs(thinking, content=""), ["reasoning"])


if __name__ == "__main__":
    unittest.main()
