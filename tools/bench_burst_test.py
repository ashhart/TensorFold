import copy
import json
import time
import unittest
from unittest.mock import patch

import bench_burst as burst
import bench_burst_client as client


def frames():
    events = [
        dict(object="tensorfold.token.chunk", version=1, offset=0, token_ids=[7, 8]),
        dict(choices=[dict(delta=dict(content="42"), finish_reason="stop")]),
        dict(usage=dict(prompt_tokens=9, completion_tokens=2, total_tokens=11,
                        prompt_tokens_details=dict(cached_tokens=0))),
    ]
    return [b"data: " + json.dumps(e).encode() for e in events] + [b"data: [DONE]"]


def parse(events):
    return client.parse(events, time.monotonic())


def group():
    reply = parse(frames())
    reply.update(item=42, request_sha="request", reply_sha="answer")
    return dict(phase="test", replies=[reply])


class BurstTest(unittest.TestCase):
    def test_read(self):
        reply = parse(frames())
        self.assertEqual(reply["ids"], [7, 8])
        self.assertEqual(reply["text"], "42")

    def test_refuse_truncated_or_duplicated_frames(self):
        lines = frames()
        for case in (lines[:-1], lines[1:], lines[:1] + lines, lines[:2] + lines[-1:], lines[:1] + lines[2:]):
            with self.assertRaises(ValueError):
                parse(case)

    def test_refuse_wrong_accounting(self):
        for field, value in (("completion_tokens", 1), ("cached_tokens", 10)):
            lines = frames()
            usage = json.loads(lines[2][6:])["usage"]
            obj = usage if field == "completion_tokens" else usage["prompt_tokens_details"]
            obj[field] = value
            lines[2] = b"data: " + json.dumps(dict(usage=usage)).encode()
            with self.assertRaises(ValueError):
                parse(lines)

    def test_allow_different_cache_use(self):
        original, reused = group(), group()
        reused["replies"][0]["usage"]["prompt_tokens_details"]["cached_tokens"] = 7
        burst.verify(original, reused)
        with self.assertRaises(ValueError):
            burst.verify(reused, reused)

    def test_refuse_drift_and_incomplete_groups(self):
        control = group()
        for key, change in (("ids",[8,7]), ("finish","length"), ("item",44),
                            ("request_sha","different"), ("reply_sha","different")):
            actual = copy.deepcopy(control)
            actual["replies"][0][key] = change
            with self.assertRaises(ValueError):
                burst.verify(control, actual)
        with self.assertRaises(ValueError):
            burst.verify(control, dict(replies=[]))

    @patch.object(client, "exchange")
    def test_preload_requires_a_disk_hit(self, exchange):
        for ram, disk, loaded in ((10, 10, 10), (0, 0, 0), (0, 10, 7)):
            exchange.side_effect = [dict(ram_tokens=ram, disk_tokens=disk), dict(loaded_tokens=loaded)]
            with self.assertRaises(ValueError):
                client.preload("unused", 7, 40)
        exchange.side_effect = [dict(ram_tokens=0, disk_tokens=12, disk_bytes=333), dict(loaded_tokens=12)]
        self.assertEqual(12, client.preload("unused", 7, 40)["tokens"])

    def test_parse_accepts_compact_sse_and_null_optional_fields(self):
        events = [
            dict(object="tensorfold.token.chunk", version=1, offset=0, token_ids=[7, 8], error=None),
            dict(choices=[dict(delta=None, finish_reason=None), dict(delta=dict(content="42"), finish_reason="stop")], error=None),
            dict(choices=None, error=None, usage=dict(prompt_tokens=9, completion_tokens=2, total_tokens=11,
                                                      prompt_tokens_details=dict(cached_tokens=0))),
        ]
        lines = [b"data:" + json.dumps(e).encode() + b"\r\n" for e in events] + [b"data:[DONE]\r\n"]
        reply = parse(lines)
        self.assertEqual(reply["ids"], [7, 8])
        self.assertEqual(reply["text"], "42")
        self.assertEqual(reply["finish"], "stop")

    def test_parse_refuses_non_dict_and_bool_chunk_metadata(self):
        for bad in (
            [b"data: [1, 2]\n", b"data: [DONE]\n"],
            [b'data: {"object":"tensorfold.token.chunk","version":true,"offset":0,"token_ids":[7]}\n', b"data: [DONE]\n"],
            [b'data: {"object":"tensorfold.token.chunk","version":1,"offset":false,"token_ids":[7]}\n', b"data: [DONE]\n"],
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                parse(bad)


if __name__ == "__main__":
    unittest.main()
