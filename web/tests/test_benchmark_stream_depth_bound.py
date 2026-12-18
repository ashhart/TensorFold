import json
import threading

import httpx
import pytest

from tensorfold_web import bench_stream


def _reply(raw, status=200):
    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(status, stream=httpx.ByteStream(raw.encode())))) as client:
        return bench_stream.stream_once(client, "https://engine.example/v1/chat/completions", {},
                                        {"stream": True}, threading.Event())


@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_benchmark_stream_bounds_ignored_nested_event_data(depth, monkeypatch):
    raw = ('{"choices":[{"delta":{"content":"first"}}],"future":' +
           "[" * (depth - 1) + "0" + "]" * (depth - 1) + "}")
    stream = ('data: ' + raw + '\n\n' +
              'data: {"choices":[{"delta":{"content":"last"},"finish_reason":"stop"}]}\n\n' +
              'data: [DONE]\n\n')
    decoded = []
    loads = json.loads
    def tracked(text):
        decoded.append(text)
        return loads(text)
    monkeypatch.setattr(bench_stream.json, "loads", tracked)
    reply = _reply(stream)
    assert reply.error is None
    assert reply.text == ("firstlast" if depth == 128 else "last")
    assert len(decoded) == (2 if depth == 128 else 1)


@pytest.mark.parametrize("depth", [128, 129, 1500])
def test_benchmark_http_error_body_is_bounded_before_decoding(depth, monkeypatch):
    raw = '{"error":{"message":"refused"},"future":' + "[" * (depth - 1) + "0" + "]" * (depth - 1) + "}"
    decoded = []
    loads = json.loads
    def tracked(text):
        decoded.append(text)
        return loads(text)
    monkeypatch.setattr(bench_stream.json, "loads", tracked)
    reply = _reply(raw, status=400)
    assert reply.error == ("400: refused" if depth == 128 else "400: " + raw[:300])
    assert len(decoded) == (1 if depth == 128 else 0)


def test_stream_content_with_quoted_delimiters_and_escapes_is_preserved():
    text = '[{\\"' * 2000
    raw = json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]})
    reply = _reply("data: " + raw + "\n\ndata: [DONE]\n\n")
    assert reply.error is None and reply.text == text


@pytest.mark.parametrize("raw", ["{", "[]", "null", "42"])
def test_shallow_invalid_events_keep_later_reply_data(raw):
    stream = ('data: ' + raw + '\n\n' +
              'data: {"choices":[{"delta":{"content":"ready"},"finish_reason":"stop"}]}\n\n')
    reply = _reply(stream)
    assert reply.error is None and reply.text == "ready"
