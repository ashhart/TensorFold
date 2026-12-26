"""Regression tests for bench_trace_run error preservation, completion state, and bounds."""
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_trace_run as trace_run
import bulk_json


def sample_item():
    return {
        "custom_id": "r0",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": "fixture", "messages": [{"role": "user", "content": "hi"}]},
    }


class FakeResponse:
    def __init__(self, content_type="text/event-stream"):
        self.content_type = content_type

    def getheader(self, name, default=""):
        return self.content_type if name.lower() == "content-type" else default


class StubClient:
    def __init__(self, nonstream=None, lines=()):
        self.key = None
        self.stopped = None
        self._nonstream = nonstream
        self._lines = lines

    def post(self, _url, _body, consume):
        if self._nonstream is not None:
            return self._nonstream
        return consume(FakeResponse(), self._lines)

    def cancel(self):
        pass


class TraceRunGuardTests(unittest.TestCase):
    def test_http_and_stream_errors_are_not_clobbered_by_choice_count(self):
        http_client = StubClient(nonstream={"status_code": 503, "body": {}})
        row = trace_run.request(http_client, 0, sample_item(), 0.0, 0.0)
        self.assertEqual(row["error"], "http_503")
        self.assertFalse(row["complete"])

        err_lines = [b'data: {"error":{"message":"boom"}}\n']
        stream_client = StubClient(lines=err_lines)
        row = trace_run.request(stream_client, 0, sample_item(), 0.0, 0.0)
        self.assertEqual(row["error"], "stream_error")
        self.assertFalse(row["complete"])

    def test_zero_choice_done_stream_marks_row_incomplete_and_null_choices_chunk_passes(self):
        empty_done = StubClient(lines=[b"data: [DONE]\n"])
        row = trace_run.request(empty_done, 0, sample_item(), 0.0, 0.0)
        self.assertEqual(row["error"], "unverified_choice_count")
        self.assertFalse(row["complete"])

        lines = [
            b"data: " + bulk_json.dumps({"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]}) + b"\n",
            b"data: " + bulk_json.dumps({"choices": None, "usage": {"completion_tokens": 1}}) + b"\n",
            b"data: [DONE]\n",
        ]
        row = trace_run.request(StubClient(lines=lines), 0, sample_item(), 0.0, 0.0)
        self.assertIsNone(row["error"])
        self.assertTrue(row["complete"])
        self.assertEqual(row["tokens"], 1)

    def test_tool_only_reply_retains_verified_token_and_output_evidence(self):
        call = {"index": 0, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
        frames = [
            {"choices": [{"index": 0, "delta": {"tool_calls": [call]}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]},
            {"choices": [], "usage": {"completion_tokens": 8}, "tensorfold": {"token_sha256": "a" * 64}},
        ]
        lines = [b"data: " + bulk_json.dumps(frame) + b"\n" for frame in frames] + [b"data: [DONE]\n"]
        row = trace_run.request(StubClient(lines=lines), 0, sample_item(), 0.0, 0.0)
        self.assertTrue(row["complete"])
        self.assertEqual(row["token_sha256"], "a" * 64)
        self.assertEqual(row["tool_calls"], 1)
        self.assertEqual(row["finish_reasons"], ["tool_calls"])
        self.assertRegex(row["output_sha256"], "^[0-9a-f]{64}$")
        self.assertRegex(row["tool_sha256"], "^[0-9a-f]{64}$")

    def test_huge_token_count_does_not_fail_request_with_overflow_error(self):
        lines = [
            b"data: " + bulk_json.dumps({"choices": [{"index": 0, "delta": {"content": "a"}}]}) + b"\n",
            b"data: " + bulk_json.dumps({"choices": [{"index": 0, "delta": {"content": "b"}, "finish_reason": "stop"}]}) + b"\n",
            b"data: " + bulk_json.dumps({"choices": [], "usage": {"completion_tokens": 10**400}}) + b"\n",
            b"data: [DONE]\n",
        ]
        with patch.object(trace_run.time, "perf_counter", side_effect=[1.0, 2.0, 3.0, 3.5, 4.0, 4.0]):
            row = trace_run.request(StubClient(lines=lines), 0, sample_item(), 0.0, 0.0)
        self.assertIsNone(row["error"])
        self.assertTrue(row["complete"])
        self.assertIsNone(row["tpot_ms"])

    def test_run_rejects_bool_and_float_concurrency(self):
        class DummyPlan:
            count = 1

        for bad in (True, False, 1.5, 0, 65):
            with self.subTest(concurrency=bad), self.assertRaises(ValueError):
                trace_run.run(StubClient(), DummyPlan(), [0.0], bad)


if __name__ == "__main__":
    unittest.main()
