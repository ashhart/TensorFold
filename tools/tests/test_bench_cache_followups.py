"""Exercise the paired chat client with actual SSE framing and an in-memory HTTP transport."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_http_fixture import MemoryHTTP
import bench_cache_agents as agents


class Labels:
    def __init__(self, fault=None):
        self.fault = fault
        self.sent = []
        self.salts = set()

    def response(self, path, body, authorization):
        self.sent.append((body, path, authorization))
        salt = body["cache_salt"]
        turn = (len(body["messages"]) - 2) // 2
        reused = salt in self.salts
        self.salts.add(salt)
        table = body["messages"][0]["content"].splitlines()[1:]
        number = int(body["messages"][-1]["content"].split("bin ")[1].split("?")[0])
        label = table[number].split(" = ")[1]
        fault = self.fault if len(self.sent) == 2 else None
        cached = 100 if reused else 0
        if fault == "missing":
            cached = None
        if fault == "no_hit":
            cached = 0
        if fault == "false_hit":
            cached = 100
        usage = {"prompt_tokens": 200 + turn + (fault == "prompt"), "completion_tokens": 5,
                 "prompt_tokens_details": {"cached_tokens": cached}}
        runtime = {"token_sha256": ("a" if fault == "drift" else "b") * 64}
        if fault == "no_hash":
            runtime.clear()
        if fault == "error":
            return 500, {"detail": "private-error"}
        reason = "different" if fault == "reason" else "private-analysis"
        content = "private-answer" if fault == "wrong" or self.fault == "both_wrong" else label
        finish = {"truncated": "length", "filtered": "content_filter"}.get(fault, "stop")
        events = [{"choices": [{"delta": {"reasoning_content": reason}}]},
                  {"choices": [{"delta": {"content": content}, "finish_reason": finish}]},
                  {"choices": [], "usage": usage, "tensorfold": runtime}]
        if fault == "conflicting_finish":
            events[0]["choices"][0]["finish_reason"] = "length"
        if self.fault == "after_stop":
            events.insert(2, {"choices": [{"delta": {"content": " "}}]})
        wire = b"".join(b"data: " + json.dumps(e).encode() + b"\n\n" for e in events)
        return 200, wire if fault == "incomplete" else wire + b"data: [DONE]\n\n"


def invoke(fault=None, *options, key="private-key"):
    import bench_cache_followups as client

    fixture = Labels(fault)
    stdout = io.StringIO()
    with patch.dict(os.environ, TF_TEST_KEY=key), contextlib.redirect_stdout(stdout), \
            patch.object(agents.urllib.request, "urlopen", side_effect=MemoryHTTP(fixture)):
        status = client.main(["https://example.org", "private-model", "--api-key-env", "TF_TEST_KEY", *options])
    return status, json.loads(stdout.getvalue()), fixture.sent


class FollowupTests(unittest.TestCase):
    def test_two_orders_and_sizes(self):
        for args in [(), ("--cold-first", "--rows", "4000")]:
            with self.subTest(args=args):
                code, report, sent = invoke(None, *args)
                self.assertEqual(code, 0)
                self.assertTrue(report["qualified"])
                self.assertEqual(len(sent), 12)
                self.assertEqual(len(report["pairs"]), 6)
                self.assertTrue(all(path == "/v1/chat/completions" and key == "Bearer private-key"
                                    for _, path, key in sent))
                bodies = [b.copy() for b, _, _ in sent]
                salts = [b.pop("cache_salt") for b in bodies]
                self.assertEqual(bodies[:6], bodies[6:])
                self.assertEqual(len(set(salts)), 7)
                self.assertEqual(len(set(salts[:6])), 6 if args else 1)
                self.assertEqual(len(set(salts[6:])), 1 if args else 6)
                self.assertEqual(len(bodies[0]["messages"][0]["content"].splitlines()), 4001 if args else 901)
                for i, pair in enumerate(report["pairs"]):
                    self.assertTrue(pair["equal_tokens"] and pair["equal_output"])
                    self.assertEqual(pair["cold"]["cached_tokens"], 0)
                    self.assertEqual(pair["shared"]["cached_tokens"], 100 if i else 0)
                    self.assertEqual(len(bodies[i]["messages"]), 2 + i * 2)
                    if i:
                        self.assertEqual(bodies[i]["messages"][:-2], bodies[i - 1]["messages"])
                    for row in (pair["cold"], pair["shared"]):
                        self.assertLessEqual(row["ttft_s"], row["first_content_s"])
                        self.assertLessEqual(row["first_content_s"], row["elapsed_s"])
                for private in ("private-", "example.org", "bin 000", *salts):
                    self.assertNotIn(private, json.dumps(report))

    def test_no_false_pass(self):
        for fault in ("no_hit", "missing", "prompt", "drift", "no_hash", "reason", "wrong", "both_wrong",
                      "truncated", "filtered", "incomplete", "error", "false_hit", "conflicting_finish", "after_stop"):
            with self.subTest(fault=fault):
                options = ("--cold-first",) if fault == "false_hit" else ()
                code, report, sent = invoke(fault, *options)
                self.assertEqual(code, 1)
                self.assertFalse(report["qualified"])
                self.assertNotIn("private-", json.dumps(report))
                if fault in ("error", "incomplete"):
                    self.assertEqual(len(sent), 2)
                if fault == "drift":
                    self.assertTrue(report["pairs"][1]["equal_output"])
                    self.assertFalse(report["pairs"][1]["equal_tokens"])
                if fault == "reason":
                    self.assertFalse(report["pairs"][1]["equal_output"])
                if fault == "wrong":
                    self.assertEqual(sent[2][0]["messages"], sent[8][0]["messages"])
                    self.assertNotIn("private-answer", json.dumps(sent[2][0]))

    def test_redacted_evidence_cannot_qualify(self):
        for key in ("b" * 64, "private-analysis"):
            with self.subTest(key_length=len(key)):
                code, report, _ = invoke(key=key)
                self.assertEqual(code, 1)
                self.assertFalse(report["qualified"])
                self.assertNotIn(key, json.dumps(report))
                self.assertFalse(any(pair.get("qualified") for pair in report["pairs"]))

    def test_unsupported_size_refused_before_io(self):
        with self.assertRaises(SystemExit) as caught, contextlib.redirect_stderr(io.StringIO()):
            invoke(None, "--rows", "2")
        self.assertEqual(caught.exception.code, 2)
