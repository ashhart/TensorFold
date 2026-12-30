"""The cross-backend exact receipt catches each planted divergence without recording private request data."""
import contextlib
import io
import hashlib
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exact_receipt as rc  # noqa: E402
import exact_restarts as er  # noqa: E402

PROMPT = {"name": "near-tie", "kind": "chat", "prompt": "Choose one and explain.",
          "followup": "Now give the other one.", "expected_token_ids": list(range(8)),
          "near_tie_offset": 0, "recording_sha256": "a" * 64,
          "near_tie": {"ids": [0, 1], "logits": [16.0, 15.9375], "position": 0}}

TEXT_PROMPT = {"name": "text", "kind": "completion", "prompt": "Question?", "followup": "Continue.",
               "expected_token_ids": list(range(8)), "near_tie_offset": 0, "recording_sha256": "a" * 64,
               "near_tie": {"ids": [0, 1], "logits": [16.0, 15.9375], "position": 0}}
BASE = [11, 12, 13, 14, 15, 16]


def public(body, cached=0, ignore_seed=False):
    sampled = body.get("temperature", 0) != 0
    budget = body.get("ignore_eos", False)
    count = body["max_tokens"] if budget else min(4, body["max_tokens"])
    salt = 0 if ignore_seed else body.get("seed", 0) if sampled else 0
    ids = [(i + salt) % 97 for i in range(count)]
    return {"ids": ids, "finish": "length" if budget else "stop", "cached": cached,
            "text": "public reply"}


class Fake(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, fault=None, disabled=False):
        super().__init__(("127.0.0.1", 0), Handler)
        self.fault, self.active, self.seen, self.lock = fault, 0, {}, threading.Lock()
        self.cache_disabled = disabled
        self.requests = []
    @property
    def url(self):
        return f"http://127.0.0.1:{self.server_port}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        self.reply(200, {"data": [{"id": "public-model"}]})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        server = self.server
        server.requests.append(body)
        messages = body.get("messages") or []
        key = json.dumps(messages, sort_keys=True)
        with server.lock:
            server.seen[key] = server.seen.get(key, 0) + 1
            arrival = server.seen[key]
            server.active += 1
        time.sleep(0.005)
        with server.lock:
            concurrent = server.active > 1
            server.active -= 1
        if server.fault == "request_error" and body.get("draft") is False:
            return self.reply(500, {"error": {"message": "private details never enter a receipt"}})
        prefix_seen = len(messages) > 1 and server.seen.get(json.dumps(messages[:1], sort_keys=True), 0) > 0
        out = public(body, 0 if server.cache_disabled else 9 if arrival > 1 or prefix_seen else 0,
                     server.fault == "seed_ignored")
        ids = out["ids"][:]
        if server.fault == "warm" and len(messages) <= 1 and arrival > 1:
            ids[0] += 100
        if server.fault == "resumed" and len(messages) > 1:
            ids[1] += 100
        if server.fault == "draft" and body.get("draft") is True:
            ids[2] += 100
        if server.fault == "source" and not messages and body.get("draft") is False:
            ids[0] += 100
        if server.fault == "concurrent" and concurrent:
            ids[3] += 100
        if server.fault == "plain_concurrent" and concurrent and body.get("draft") is False:
            ids[3] += 100
        if server.fault == "empty":
            ids = []
        if server.fault == "cached" and out["cached"] > 0:
            out["cached"] = 0
        if server.fault in ("eos_limit", "eos_overrun") and not body.get("ignore_eos"):
            ids = list(range(body["max_tokens"] + int(server.fault == "eos_overrun")))
        if server.fault == "eos_finish" and not body.get("ignore_eos"):
            out["finish"] = "length"
        if server.fault == "budget_finish" and body.get("ignore_eos"):
            out["finish"] = "stop"
        drafted = 0 if server.fault == "no_draft" or (not body["draft"] and server.fault != "plain_drafts") else 3
        acknowledged = body["draft"] if server.fault != "bad_draft_ack" else not body["draft"]
        message = {"content": out["text"]}
        if messages:
            # tool call IDs change on every reply, as transport IDs do: they never enter a comparison
            message["reasoning_content"] = "public thought"
            message["tool_calls"] = [{"id": f"call-{time.monotonic_ns()}", "type": "function",
                                      "function": {"name": n, "arguments": a}}
                                     for n, a in (("lookup", '{"q":"private-args"}'), ("answer", '{"n":1}'))]
        drafted_reply = body.get("draft") is True
        content_fault = {"draft_content": "public reply!", "draft_content_null": None, "draft_content_empty": ""}
        if drafted_reply and server.fault in content_fault:
            message["content"] = content_fault[server.fault]
        if drafted_reply and server.fault == "draft_content_absent":
            del message["content"]
        if drafted_reply and server.fault == "draft_reasoning" and messages:
            message["reasoning_content"] = "public thought."
        if drafted_reply and server.fault == "draft_reasoning_absent" and messages:
            del message["reasoning_content"]
        if drafted_reply and server.fault == "draft_tool_args" and messages:
            message["tool_calls"][1]["function"]["arguments"] = '{"n":2}'
        if drafted_reply and server.fault == "draft_tool_order" and messages:
            message["tool_calls"].reverse()
        if body.get("stream") and server.fault == "stream_content":
            message["content"] = "public  reply"
        if body.get("stream") and server.fault == "stream_no_text":
            message["content"] = ""
        if server.fault == "reasoning_only" and messages:  # a reply still reasoning at its budget
            message["content"] = ""
            del message["tool_calls"]
        if server.fault == "calls_only" and messages:
            message["content"] = None
        accepted = 0 if server.fault == "zero_accept" else min(2, drafted)
        tail = {"tensorfold": {"token_ids": ids, "drafts": acknowledged, "token_sha256": hashlib.sha256(
                    json.dumps(ids, separators=(",", ":")).encode()).hexdigest()},
                "speculative": {"drafted": drafted, "accepted": accepted},
                "usage": {"prompt_tokens": 9, "completion_tokens": len(ids),
                          "prompt_tokens_details": {"cached_tokens": out["cached"]}}}
        if body.get("stream"):
            return self.stream(message if messages else None, message.get("content"), out["finish"], tail)
        choice = {"finish_reason": out["finish"]}
        if messages:
            choice["message"] = message
        else:
            choice["text"] = message.get("content")
        self.reply(200, {"choices": [choice], **tail})

    def stream(self, message, text, finish, tail):
        """The same reply as SSE: text, reasoning and each call's arguments in pieces, the tail last."""
        def cut(value):
            return [value[i:i + 5] for i in range(0, len(value), 5)] or [value]

        chunks = []
        if message is None:
            chunks += [{"choices": [{"text": piece, "finish_reason": None}]} for piece in cut(text)]
        else:
            chunks.append({"choices": [{"delta": {"role": "assistant"}, "finish_reason": None}]})
            for key in ("reasoning_content", "content"):
                if message.get(key):  # as the server: no empty or null text piece
                    pieces = cut(message[key])
                    chunks += [{"choices": [{"delta": {key: p}, "finish_reason": None}]} for p in pieces]
            for index, call in enumerate(message.get("tool_calls", [])):
                name, args = call["function"]["name"], call["function"]["arguments"]
                first = {"index": index, "id": call["id"], "function": {"name": name, "arguments": args[:4]}}
                rest = {"index": index, "function": {"arguments": args[4:]}}
                chunks += [{"choices": [{"delta": {"tool_calls": [c]}, "finish_reason": None}]}
                           for c in (first, rest)]
        last = {"delta": {}} if message is not None else {"text": ""}
        chunks.append({"choices": [{**last, "finish_reason": finish}], **tail})
        data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks).encode() + b"data: [DONE]\n\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class Running:
    def __init__(self, fault=None, disabled=False):
        self.server = Fake(fault, disabled)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self.server.url

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def invoke(url, fresh, fault, tmp, full=False, stops=("budget",), item=PROMPT, extra=()):
    prompts = Path(tmp) / "prompts.json"
    output = Path(tmp) / f"{fault}.json"
    prompts.write_text(json.dumps([item]))
    argv = ["exact_restarts.py", "--base", url, "--fresh-base", fresh, "--prompts", str(prompts),
            "--output", str(output), "--build-id", "public-build", "--checkpoint-id", "public-checkpoint",
            "--checkpoint-sha256", "b" * 64, "--family", "public-family", "--quant", "public-quant",
            "--tokens", "8", "--eos-tokens", "8", "--skip", "restart", *extra]
    if not full:
        argv += ["--streams", "1", "4", "--sampling", "greedy", "--stops", *stops]
    with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        code = er.main()
    return code, json.loads(output.read_text())


class ReceiptTests(unittest.TestCase):
    def matrix(self, fault=None, full=False, stops=("budget",), extra=()):
        with tempfile.TemporaryDirectory() as tmp, Running(fault) as url, Running(disabled=True) as fresh:
            return invoke(url, fresh, fault or "clean", tmp, full, stops, extra=extra)

    def test_clean_receipt_covers_the_whole_matrix_and_has_no_private_data(self):
        code, report = self.matrix(full=True)
        self.assertEqual(code, 0, report["failures"])
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["coverage"]["streams"], [1, 4, 8])
        self.assertEqual(report["coverage"]["sampling"], ["greedy", "seeded"])
        self.assertEqual(report["coverage"]["stops"], ["budget", "eos"])
        self.assertEqual(report["coverage"]["draft"], [False, True])
        self.assertTrue(report["runs"]["attached"]["rounds"])
        self.assertTrue(all(r["round_wall_seconds"] > 0 for r in report["runs"]["attached"]["rounds"]))
        text = json.dumps(report)
        for private in ("127.0.0.1", "http://", str(HERE), "public reply", "private details", "private-args",
                        "public thought", "call-"):
            self.assertNotIn(private, text)
        kinds = {r["kind"] for r in report["comparisons"]}
        self.assertTrue({"cold_vs_warm", "fresh_vs_resumed", "drafted_vs_plain", "solo_vs_concurrent",
                         "stream_vs_whole"} <= kinds)
        self.assertTrue(all(r["field_diffs"] == [] and r["candidate_fields"] for r in report["comparisons"]))

    def test_matching_eos_replies_cannot_exceed_the_requested_budget(self):
        for fault, expected in (("eos_limit", 0), ("eos_overrun", 1)):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp, \
                    Running(fault) as base, Running(fault, disabled=True) as fresh:
                code, report = invoke(base, fresh, fault, tmp, stops=("eos",))
                self.assertEqual(report["flips"], 0)
                self.assertEqual(code, expected)
                if expected:
                    failures = {r["request"] for r in report["failures"] if "budget" in r["reason"]}
                    self.assertEqual(failures, set(report["runs"]["attached"]["requests"]))

    def test_text_completion_followup_includes_the_first_reply(self):
        base_runner, fresh_runner = Running(), Running(disabled=True)
        with tempfile.TemporaryDirectory() as tmp, base_runner as url, fresh_runner as fresh:
            code, report = invoke(url, fresh, "clean", tmp, item=TEXT_PROMPT)
            requests = base_runner.server.requests + fresh_runner.server.requests
        self.assertEqual(code, 0, report["failures"])
        followups = [body["prompt"] for body in requests if body.get("prompt", "").endswith("Continue.")]
        self.assertEqual(followups, ["Question?\npublic reply\nContinue."] * 4)

    def test_warm_and_resumed_divergences_name_the_exact_requests(self):
        for fault, kind in (("warm", "cold_vs_warm"), ("resumed", "fresh_vs_resumed")):
            with self.subTest(fault=fault):
                code, report = self.matrix(fault)
                self.assertEqual(code, 1)
                rows = [r for r in report["comparisons"] if r["kind"] == kind and r["first_diff"] is not None]
                self.assertTrue(rows)
                self.assertIn("near-tie", rows[0]["candidate_request"])

    def test_qualified_plain_cell_is_compared_with_its_draft_and_concurrent_cells(self):
        cell = "near-tie/greedy/budget/{}/{}/{}/peer{}".format
        code, report = self.matrix()
        self.assertEqual(code, 0, report["failures"])
        pairs = {(r["kind"], r["reference_request"], r["candidate_request"]): r["equal"]
                 for r in report["comparisons"]}
        self.assertTrue(pairs[("drafted_vs_plain", cell("s1", "plain", "cold", 0),
                               cell("s1", "draft", "first", 0))])
        for phase, solo in (("first", "cold"), ("repeat", "warm")):
            for peer in range(4):
                self.assertTrue(pairs[("solo_vs_concurrent", cell("s1", "plain", solo, 0),
                                       cell("s4", "plain", phase, peer))])
        code, report = self.matrix("plain_concurrent", extra=("--skip", "draft"))
        self.assertEqual(code, 1)
        self.assertTrue(any(r["kind"] == "solo_vs_concurrent" and r["first_diff"] is not None
                            for r in report["comparisons"]))

    def test_draft_and_concurrent_divergences_fail(self):
        for fault, kind in (("draft", "drafted_vs_plain"), ("concurrent", "solo_vs_concurrent")):
            with self.subTest(fault=fault):
                code, report = self.matrix(fault)
                self.assertEqual(code, 1)
                self.assertTrue(any(r["kind"] == kind and r["first_diff"] is not None
                                    for r in report["comparisons"]))

    def test_cache_stop_empty_and_request_faults_fail_by_request(self):
        cases = (("cached", "cache"), ("empty", "empty"), ("request_error", "HTTP 500"))
        for fault, reason in cases:
            with self.subTest(fault=fault):
                code, report = self.matrix(fault)
                self.assertEqual(code, 1)
                self.assertTrue(any(reason in r["reason"] and "near-tie" in r["request"]
                                    for r in report["failures"]))
        for fault, stop in (("eos_finish", "eos"), ("budget_finish", "budget")):
            with self.subTest(fault=fault):
                code, report = self.matrix(fault, stops=(stop,))
                self.assertEqual(code, 1)
                self.assertTrue(any("finish" in r["reason"] for r in report["failures"]))

    def field_flip(self, fault, field, kind="drafted_vs_plain"):
        code, report = self.matrix(fault)
        self.assertEqual((code, report["status"]), (1, "fail"))
        flipped = [r for r in report["comparisons"] if not r["equal"]]
        self.assertTrue(all(r["first_diff"] is None for r in flipped))
        # a follow-up that quotes the drafted reply also differs in prompt; the reply itself in `field` alone
        rows = [r for r in flipped if r["kind"] == kind and r["field_diffs"] == [field]]
        self.assertTrue(rows, fault)
        for row in rows:
            self.assertEqual(row["reference_token_ids_json_sha256"], row["candidate_token_ids_json_sha256"])
        self.assertEqual(report["flips"], len(flipped))

    def test_drafted_content_bytes_differing_under_identical_token_ids_fail(self):
        for fault in ("draft_content", "draft_content_null", "draft_content_empty", "draft_content_absent"):
            with self.subTest(fault=fault):
                self.field_flip(fault, "content")

    def test_drafted_reasoning_and_tool_call_bytes_or_order_differing_fail(self):
        for fault, field in (("draft_reasoning", "reasoning"), ("draft_reasoning_absent", "reasoning"),
                             ("draft_tool_args", "tool_calls"), ("draft_tool_order", "tool_calls")):
            with self.subTest(fault=fault):
                self.field_flip(fault, field)

    def test_a_streamed_reply_rebuilt_unlike_the_whole_reply_fails(self):
        for fault in ("stream_content", "stream_no_text"):
            with self.subTest(fault=fault):
                self.field_flip(fault, "content", kind="stream_vs_whole")

    def test_streams_without_text_match_whole_replies_with_empty_or_null_content(self):
        for fault in ("reasoning_only", "calls_only"):
            with self.subTest(fault=fault), tempfile.TemporaryDirectory() as tmp, Running(fault) as url, \
                    Running(fault, disabled=True) as fresh:
                code, report = invoke(url, fresh, fault, tmp)  # both servers write this reply shape
                self.assertEqual((code, report["status"]), (0, "pass"), report["failures"])
                streamed = [r for r in report["comparisons"] if r["kind"] == "stream_vs_whole"]
                self.assertTrue(streamed)
                self.assertTrue(all(r["equal"] and r["field_diffs"] == [] for r in streamed))

    def test_zero_accepted_drafts_cannot_certify_speculative_parity(self):
        code, report = self.matrix("zero_accept")
        self.assertEqual((code, report["status"]), (1, "fail"))
        reasons = [r for r in report["failures"] if "no drafted token was accepted" in r["reason"]]
        self.assertTrue(reasons)
        self.assertTrue(all("/draft/" in r["request"] for r in reasons))
        self.assertTrue(all(r["equal"] for r in report["comparisons"]))

    def test_drafting_that_never_ran_is_not_a_pass(self):
        code, report = self.matrix("no_draft")
        self.assertEqual(code, 1)
        self.assertTrue(any("drafting was not observed" in r["reason"] for r in report["failures"]))

    def recording(self, fault=None):
        rows = [{"ids": [i, 99], "logits": [16.0, 15.9375] if i == 0 else [10.0, 0.0],
                 "position": i + 2} for i in range(8)]
        recording = {"schema": 1, "identity": {"checkpoint": "public-checkpoint"},
                     "traces": [{"name": "raw", "prompt": [1, 2], "tokens": list(range(8)), "top2": rows}]}
        with tempfile.TemporaryDirectory() as tmp, Running(fault) as url, Running(disabled=True) as fresh:
            source, output = Path(tmp) / "recording.json", Path(tmp) / "report.json"
            source.write_text(json.dumps(recording))
            argv = ["exact_restarts.py", "--base", url, "--fresh-base", fresh, "--recording", str(source),
                    "--output", str(output), "--build-id", "public-build", "--checkpoint-id", "public-checkpoint",
                    "--checkpoint-sha256", "b" * 64, "--family", "public-family", "--quant", "public-quant",
                    "--streams", "1", "--sampling", "greedy", "--stops", "budget", "--near-tie-cases", "1",
                    "--lookback", "0", "--near-tie-tokens", "8", "--skip", "restart", "--skip", "draft"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                code = er.main()
            return code, json.loads(output.read_text())

    def test_raw_recording_selection_and_source_reproduction_gate(self):
        code, report = self.recording()
        self.assertEqual(code, 0, report["failures"])
        self.assertEqual(report["coverage"]["near_tie_cases"][0]["prompt"], "raw:0")
        self.assertTrue(all("token_ids" not in row for row in report["runs"]["attached"]["requests"].values()))
        code, report = self.recording("source")
        self.assertEqual(code, 1)
        self.assertTrue(any("recorded greedy window" in r["reason"] for r in report["failures"]))

    def test_acknowledgement_plain_drafting_and_ignored_seed_faults(self):
        for fault, reason in (("bad_draft_ack", "acknowledge"), ("plain_drafts", "plain request")):
            with self.subTest(fault=fault):
                code, report = self.matrix(fault)
                self.assertEqual(code, 1)
                self.assertTrue(any(reason in r["reason"] for r in report["failures"]))
        code, report = self.matrix("seed_ignored", full=True)
        self.assertEqual(code, 1)
        self.assertTrue(any("changed seed" in r["reason"] for r in report["failures"]))

    def launched_receipt(self, *options, candidate=False, restart_fault=None):
        base_runner, fresh_runner = Running(), Running(disabled=True)
        with tempfile.TemporaryDirectory() as tmp, base_runner, fresh_runner:
            one, two = Path(tmp) / "one.bin", Path(tmp) / "two.bin"
            one.write_bytes(b"one")
            two.write_bytes(b"two")
            prompts, output = Path(tmp) / "prompts.json", Path(tmp) / "report.json"
            prompts.write_text(json.dumps([PROMPT]))
            calls = []

            class Launched:
                def __init__(self, argv, port):
                    calls.append(argv)
                    self.port = port

                def __enter__(self):
                    if self.port == base_runner.server.server_port and base_runner.server.requests:
                        base_runner.server.fault = restart_fault
                    base_runner.server.seen.clear()
                    fresh_runner.server.seen.clear()
                    return self

                def __exit__(self, *exc):
                    return False

            argv = ["exact_restarts.py", "--bin", str(one), "--model", "public-model",
                    "--port", str(base_runner.server.server_port), "--fresh-port",
                    str(fresh_runner.server.server_port),
                    "--prompts", str(prompts), "--output", str(output), "--checkpoint-id", "public-checkpoint",
                    "--checkpoint-sha256", "b" * 64, "--family", "public-family", "--quant", "public-quant",
                    "--skip", "draft", *options]
            if candidate:
                argv += ["--candidate-bin", str(two)]
            with patch.object(er, "Server", Launched), patch.object(sys, "argv", argv), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = er.main()
            report_text = output.read_text()
            self.assertNotIn(str(tmp), report_text)
            return code, json.loads(report_text), calls

    def test_pair_of_binaries_produces_cross_binary_receipt_without_paths(self):
        code, report, calls = self.launched_receipt("--streams", "1", "--sampling", "greedy", "--stops", "budget",
                                                    "--skip", "restart", candidate=True)
        self.assertEqual(code, 0, report["failures"])
        self.assertEqual(set(report["builds"]), {"reference", "candidate"})
        self.assertNotEqual(report["builds"]["reference"], report["builds"]["candidate"])
        self.assertTrue(any(r["kind"] == "cross_binary" for r in report["comparisons"]))
        self.assertEqual(sum("--prompt-cache-gib" in argv for argv in calls), 2)
        self.assertNotIn("restart", report["runs"])

    def test_restart_compares_every_request_in_the_selected_cell(self):
        cells = (("1", "seeded", "budget"), ("2", "greedy", "budget"), ("1", "greedy", "eos"))
        for streams, sampling, stop in cells:
            for fault in (None, "warm"):
                with self.subTest(streams=streams, sampling=sampling, stop=stop, fault=fault):
                    code, report, _ = self.launched_receipt("--streams", streams, "--sampling", sampling,
                                                            "--stops", stop, restart_fault=fault)
                    rows = [r for r in report["comparisons"] if r["kind"] == "restart"]
                    self.assertTrue(rows)
                    requests = report["runs"]["restart"]["requests"]
                    self.assertEqual({r["candidate_request"] for r in rows}, set(requests))
                    self.assertFalse(report["failures"])
                    self.assertEqual(any(r["first_diff"] == 0 for r in rows), fault is not None)
                    self.assertEqual((code, report["status"]), (1, "fail") if fault else (0, "pass"))

    def test_restart_stays_focused_in_a_mixed_matrix(self):
        code, report, _ = self.launched_receipt("--streams", "2", "1")
        self.assertEqual(code, 0, report["failures"])
        coverage = report["runs"]["restart"]["coverage"]
        self.assertEqual(coverage["streams"], [1])
        self.assertEqual(coverage["sampling"], ["greedy"])
        self.assertEqual(coverage["stops"], ["budget"])
        self.assertEqual(sum(r["kind"] == "restart" for r in report["comparisons"]), 5)

    def test_missing_restart_comparisons_cannot_pass_on_reference_comparisons(self):
        compare = rc.compare_results
        for keep in (0, 1):
            with self.subTest(keep=keep), patch.object(rc, "compare_results", lambda *a, n=keep: compare(*a)[:n]):
                code, report, _ = self.launched_receipt("--streams", "1", "--sampling", "greedy", "--stops", "budget")
                self.assertGreater(report["total"], 0)
                self.assertEqual((code, report["status"]), (1, "fail"))
                self.assertEqual(report["failures"][0]["runtime"], "restart")

    def test_cross_binary_greedy_seeded_eos_and_budget_flips_are_found(self):
        for sampling in ("greedy", "seeded"):
            for stop in ("budget", "eos"):
                with self.subTest(sampling=sampling, stop=stop):
                    req = f"near-tie/{sampling}/{stop}/s1/plain/cold/peer0"
                    result = rc.result(req, PROMPT, sampling, stop, 1, False, "cold", 0,
                                       BASE, 0, "length" if stop == "budget" else "stop", 0.1, 0.1, 0, 0)
                    other = dict(result, token_ids=BASE[:2] + [999] + BASE[3:])
                    other["token_ids_json_sha256"] = rc.token_sha256(other["token_ids"])
                    rows = rc.compare_results({req: result}, {req: other}, "binary")
                    self.assertEqual(rows[0]["first_diff"], 2)
                    self.assertEqual(rows[0]["candidate_request"], req)

    def test_identity_and_hash_rules(self):
        self.assertEqual(rc.token_sha256([1, 2, 3]), hashlib.sha256(b"[1,2,3]").hexdigest())
        for value in ("public-build", "sha256:abc123", "Qwen3.8-27B_Q4"):
            self.assertEqual(rc.public_id(value, "build"), value)
        for value in ("root/private/model", "host/name", "user@example.com", "white space", "~model"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                rc.public_id(value, "checkpoint")

    def test_fetch_handles_malformed_shapes_bad_counters_and_http_exceptions(self):
        import http.client

        spec = {
            "request": "near-tie/greedy/budget/s1/draft/first/peer0",
            "body": rc.request_body(PROMPT, 1, "greedy", "budget", 1234, True),
        }

        def valid_reply():
            return {
                "choices": [{"finish_reason": "length", "message": {"content": "ok"}}],
                "tensorfold": {"token_ids": [7], "drafts": True},
                "speculative": {"drafted": 2, "accepted": 1},
                "usage": {"prompt_tokens": 5, "completion_tokens": 1,
                          "prompt_tokens_details": {"cached_tokens": 0}},
            }

        def run_raw(payload_bytes):
            with patch.object(rc.urllib.request, "urlopen", return_value=io.BytesIO(payload_bytes)):
                return rc.fetch("http://127.0.0.1:1", spec, None, 5)

        self.assertTrue(run_raw(json.dumps(valid_reply()).encode())["ok"])
        bad_payloads = [
            b"[]",
            b"null",
            b'{"choices": [], "tensorfold": NaN}',
            json.dumps({**valid_reply(), "tensorfold": "bad"}).encode(),
            json.dumps({**valid_reply(), "usage": "bad"}).encode(),
            json.dumps({**valid_reply(), "choices": "bad"}).encode(),
            json.dumps({**valid_reply(), "choices": [None]}).encode(),
            json.dumps({**valid_reply(), "choices": [{"finish_reason": "length", "message": "bad"}]}).encode(),
            json.dumps({**valid_reply(), "choices": [{"finish_reason": "length", "message": {"content": 123}}]}).encode(),
            json.dumps({**valid_reply(), "speculative": "bad"}).encode(),
            json.dumps({**valid_reply(), "speculative": {"drafted": True, "accepted": 0}}).encode(),
            json.dumps({**valid_reply(), "speculative": {"drafted": "2", "accepted": 0}}).encode(),
            json.dumps({**valid_reply(), "speculative": {"drafted": -1, "accepted": 0}}).encode(),
            json.dumps({**valid_reply(), "speculative": {"drafted": 2, "accepted": 3}}).encode(),
            json.dumps({**valid_reply(), "choices": [
                {"finish_reason": "length", "message": {"content": "ok", "reasoning_content": 7}}]}).encode(),
            json.dumps({**valid_reply(), "choices": [{"finish_reason": "length",
                                                      "message": {"content": "ok", "tool_calls": {}}}]}).encode(),
            json.dumps({**valid_reply(), "usage": {"prompt_tokens": 5, "completion_tokens": True,
                                                   "prompt_tokens_details": {"cached_tokens": 0}}}).encode(),
            b"[" * 1500 + b"]" * 1500,
        ]
        for raw in bad_payloads:
            with self.subTest(raw=raw[:40]):
                got = run_raw(raw)
                self.assertFalse(got["ok"])
                self.assertEqual(got["request"], spec["request"])

        with patch.object(rc.urllib.request, "urlopen", side_effect=http.client.IncompleteRead(b"part")):
            got = rc.fetch("http://127.0.0.1:1", spec, None, 5)
        self.assertFalse(got["ok"])
        self.assertEqual(got["reason"], "request transport failure")


if __name__ == "__main__":
    unittest.main()
