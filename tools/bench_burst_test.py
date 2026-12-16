import copy
import json
import math
import time
import unittest
from unittest.mock import patch

import bench_burst as burst
import bench_burst_client as client

_MAX_JSON_DEPTH = 128
_MAX_LINE_BYTES = 16 * 1024 * 1024
_UINT32_LIMIT = 1 << 32


def _check_json_depth(text, limit=_MAX_JSON_DEPTH):
    depth, in_string, escaped = 0, False, False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > limit:
                raise ValueError("JSON nesting exceeds depth limit")
        elif ch in "]}" and depth > 0:
            depth -= 1


def _reject_constant(token):
    raise ValueError(f"Non-finite JSON constant: {token}")


def _finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite JSON number: {token}")
    return value


def _unique_pairs(pairs):
    out = {}
    for key, val in pairs:
        if key in out:
            raise ValueError(f"Duplicate JSON key: {key}")
        out[key] = val
    return out


def _loads_json_object(raw):
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > _MAX_LINE_BYTES:
            raise ValueError("JSON frame exceeds byte limit")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("Invalid UTF-8 JSON frame") from exc
    elif type(raw) is str:
        if len(raw.encode("utf-8")) > _MAX_LINE_BYTES:
            raise ValueError("JSON frame exceeds byte limit")
        text = raw
    else:
        raise ValueError("Invalid JSON frame input")
    _check_json_depth(text)
    obj = json.loads(text, parse_constant=_reject_constant, parse_float=_finite_float, object_pairs_hook=_unique_pairs)
    if type(obj) is not dict:
        raise ValueError("Expected JSON object frame")
    return obj


def _whole(value, message, upper=None):
    if type(value) is not int or value < 0 or (upper is not None and value >= upper):
        raise ValueError(message)
    return value


def _finite_number(value, message):
    if type(value) not in (int, float):
        raise ValueError(message)
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(numeric):
        raise ValueError(message)
    return numeric


def _validate_event_shape(event):
    if event.get("object") == "tensorfold.token.chunk":
        tokens = event.get("token_ids")
        if not isinstance(tokens, list) or any(type(t) is not int or not 0 <= t < _UINT32_LIMIT for t in tokens):
            raise ValueError("Invalid committed tokens")
    choices = event.get("choices")
    if choices is not None and not isinstance(choices, list):
        raise ValueError("Invalid stream choices")
    for choice in choices or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if delta is not None and not isinstance(delta, dict):
            raise ValueError("Invalid stream delta")
        if isinstance(delta, dict):
            content = delta.get("content")
            if content is not None and type(content) is not str:
                raise ValueError("Invalid stream delta content")
        finish = choice.get("finish_reason")
        if finish is not None and (type(finish) is not str or not finish):
            raise ValueError("Invalid finish reason")
    usage = event.get("usage")
    if usage is not None:
        if type(usage) is not dict:
            raise ValueError("Invalid stream usage")
        _whole(usage.get("completion_tokens"), "Invalid completion_tokens")
        prompt_tokens = _whole(usage.get("prompt_tokens"), "Invalid prompt_tokens")
        details = usage.get("prompt_tokens_details")
        if type(details) is not dict:
            raise ValueError("Invalid prompt_tokens_details")
        cached = _whole(details.get("cached_tokens"), "Invalid cached_tokens")
        if cached > prompt_tokens:
            raise ValueError("Invalid reused length")


def frames(token_ids=(7, 8), content="42", prompt_tokens=9, cached_tokens=0):
    if not isinstance(token_ids, (list, tuple)) or not token_ids:
        raise ValueError("Invalid fixture token_ids")
    ids = [_whole(t, "Invalid fixture token_id", _UINT32_LIMIT) for t in token_ids]
    if type(content) is not str:
        raise ValueError("Invalid fixture content")
    prompt_count = _whole(prompt_tokens, "Invalid fixture prompt_tokens")
    if prompt_count < 1:
        raise ValueError("Invalid fixture prompt_tokens")
    cached_count = _whole(cached_tokens, "Invalid fixture cached_tokens")
    if cached_count > prompt_count:
        raise ValueError("Invalid fixture cached_tokens")
    events = [
        dict(object="tensorfold.token.chunk", version=1, offset=0, token_ids=ids),
        dict(choices=[dict(delta=dict(content=content), finish_reason="stop")]),
        dict(usage=dict(prompt_tokens=prompt_count, completion_tokens=len(ids), total_tokens=prompt_count + len(ids),
                        prompt_tokens_details=dict(cached_tokens=cached_count))),
    ]
    return [b"data: " + json.dumps(e, allow_nan=False).encode() for e in events] + [b"data: [DONE]"]


def parse(events, start=None):
    start_ts = time.monotonic() if start is None else _finite_number(start, "Invalid stream start time")
    if isinstance(events, (bytes, bytearray, str)):
        raise ValueError("Invalid events iterable")
    buffered = []
    for line in events:
        if not isinstance(line, (bytes, bytearray)):
            raise ValueError("Invalid SSE line")
        if len(line) > _MAX_LINE_BYTES:
            raise ValueError("SSE line exceeds byte limit")
        buffered.append(line)
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        _validate_event_shape(_loads_json_object(payload))
    return client.parse(buffered, start_ts)


def group(phase="test", item=42):
    if type(phase) is not str or not phase or any(ord(ch) < 32 or ord(ch) == 127 for ch in phase):
        raise ValueError("Invalid group phase")
    checked_item = _whole(item, "Invalid group item")
    reply = parse(frames())
    reply.update(item=checked_item, request_sha="request", reply_sha="answer")
    return dict(phase=phase, replies=[reply])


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
            usage = _loads_json_object(lines[2][6:])["usage"]
            obj = usage if field == "completion_tokens" else usage["prompt_tokens_details"]
            obj[field] = value
            lines[2] = b"data: " + json.dumps(dict(usage=usage), allow_nan=False).encode()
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
