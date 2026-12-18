"""Regression tests for SSE JSON depth, endpoint, uint32, usage, and preload guards in bench_burst_client.py."""
import io
import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench_burst_client as client


def _valid_frames(extra=None):
    events = [
        {"object": "tensorfold.token.chunk", "version": 1, "offset": 0, "token_ids": [7, 8]},
        {"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]},
        {"usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11,
                   "prompt_tokens_details": {"cached_tokens": 0}}},
    ]
    lines = [b"data: " + json.dumps(e).encode() + b"\n" for e in events]
    if extra is not None:
        lines.insert(1, extra)
    lines.append(b"data: [DONE]\n")
    return lines


class BenchBurstClientHardeningTests(unittest.TestCase):
    def test_parse_enforces_iterative_depth_finite_floats_unique_keys_and_bracket_strings(self):
        deep_129 = b"data: " + (('{"a":' * 129) + "1" + ("}" * 129)).encode() + b"\n"
        deep_128 = b"data: " + (('{"a":' * 128) + "1" + ("}" * 128)).encode() + b"\n"
        escaped_brackets = b"data: " + json.dumps({"note": ('\\"[' * 100) + '\\\\"' + ("[" * 200)}).encode() + b"\n"

        self.assertEqual(client.parse(_valid_frames(deep_128), time.monotonic())["ids"], [7, 8])
        self.assertEqual(client.parse(_valid_frames(escaped_brackets), time.monotonic())["text"], "42")

        for label, bad_line in (
            ("deep_129", deep_129),
            ("nan", b'data: {"x": NaN}\n'),
            ("overflow_float", b'data: {"x": 1e309}\n'),
            ("dup_key", b'data: {"a": 1, "a": 2}\n'),
            ("bad_utf8", b"data: \xff\xfe\n"),
        ):
            with self.subTest(case=label), self.assertRaises(ValueError):
                client.parse(_valid_frames(bad_line), time.monotonic())

    def test_parse_guards_start_token_bounds_delta_finish_and_usage_bools(self):
        for bad_start in (True, False, float("nan"), float("inf"), 10**400, "0"):
            with self.subTest(start=bad_start), self.assertRaises(ValueError):
                client.parse(_valid_frames(), bad_start)

        for bad_ids in ([-1], [1 << 32], [10**400]):
            lines = _valid_frames()
            lines[0] = b"data: " + json.dumps({
                "object": "tensorfold.token.chunk", "version": 1, "offset": 0, "token_ids": bad_ids,
            }).encode() + b"\n"
            with self.subTest(token_ids=bad_ids), self.assertRaises(ValueError):
                client.parse(lines, time.monotonic())

        for label, bad_choice in (
            ("non_str_content", {"choices": [{"delta": {"content": 123}, "finish_reason": "stop"}]}),
            ("non_str_finish", {"choices": [{"delta": {"content": "42"}, "finish_reason": True}]}),
            ("bad_delta", {"choices": [{"delta": ["bad"], "finish_reason": "stop"}]}),
        ):
            lines = _valid_frames()
            lines[1] = b"data: " + json.dumps(bad_choice).encode() + b"\n"
            with self.subTest(choice=label), self.assertRaises(ValueError):
                client.parse(lines, time.monotonic())

        bool_usage = [
            b'data: {"object":"tensorfold.token.chunk","version":1,"offset":0,"token_ids":[7]}\n',
            b'data: {"choices":[{"delta":{"content":"42"},"finish_reason":"stop"}]}\n',
            b'data: {"usage":{"prompt_tokens":true,"completion_tokens":true,"prompt_tokens_details":{"cached_tokens":false}}}\n',
            b"data: [DONE]\n",
        ]
        with self.assertRaises(ValueError):
            client.parse(bool_usage, time.monotonic())

        missing_details = _valid_frames()
        missing_details[2] = b'data: {"usage":{"prompt_tokens":9,"completion_tokens":2}}\n'
        with self.assertRaises(ValueError):
            client.parse(missing_details, time.monotonic())

    def test_exchange_request_body_digest_and_preload_validation(self):
        for bad_item, bad_rows in ((True, 10), (-1, 10), (10, 10), (0, 0), (0, True), (0, 10**6)):
            with self.subTest(item=bad_item, rows=bad_rows), self.assertRaises(ValueError):
                client.request_body(bad_item, bad_rows)

        with self.assertRaises(ValueError):
            client.digest("not-bytes")

        for bad_path in ("", "   ", "sock\x00name", 123):
            with self.subTest(path=bad_path), self.assertRaises(ValueError):
                client.exchange(bad_path, "/health")

        for bad_ep in ("health", "//127.0.0.1/x", "/health?q=1", "/health#f", "/health\r\nX: 1"):
            with self.subTest(endpoint=bad_ep), self.assertRaises(ValueError):
                client.exchange("/tmp/unused.sock", bad_ep)

        for bad_timeout in (0, -1, True, float("nan"), float("inf"), 10**400):
            with self.subTest(timeout=bad_timeout), self.assertRaises(ValueError):
                client.exchange("/tmp/unused.sock", "/health", timeout=bad_timeout)

        for payload in (
            (('{"a":' * 129) + "1" + ("}" * 129)).encode(),
            b'{"ram_tokens": NaN}',
            b'{"ram_tokens": 1e309}',
            b'{"a": 1, "a": 2}',
        ):
            with self.subTest(resp=payload[:24]), self.assertRaises(ValueError):
                client._load_json_response(io.BytesIO(payload))

        with patch.object(client, "exchange", side_effect=[
            {"ram_tokens": False, "disk_tokens": True, "disk_bytes": 100},
            {"loaded_tokens": True},
        ]), self.assertRaises(ValueError):
            client.preload("/tmp/unused.sock", 7, 40)

        with patch.object(client, "exchange", side_effect=[
            {"ram_tokens": 0, "disk_tokens": 12},
            {"loaded_tokens": 12},
        ]), self.assertRaises(ValueError):
            client.preload("/tmp/unused.sock", 7, 40)


if __name__ == "__main__":
    unittest.main()
