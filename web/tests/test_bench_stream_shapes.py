"""A bench reply skips stream events whose JSON is not a chunk, instead of failing the whole run."""

from __future__ import annotations

import threading

import httpx
import pytest

from tensorfold_web.bench_stream import measure, stream_once

GOOD = (b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"lo"},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n')
ODD = [
    b'data: "keep-alive"\n\n',
    b"data: 42\n\n",
    b"data: [1, 2]\n\n",
    b"data: null\n\n",
    b'data: {"choices":"none"}\n\n',
    b'data: {"choices":["x"]}\n\n',
    b'data: {"choices":[{"delta":"x"}]}\n\n',
    b'data: {"choices":[{"delta":{"content":7,"reasoning":["x"]}}]}\n\n',
    b'data: {"choices":[],"usage":[1]}\n\n',
]


def _reply(events: bytes):
    def handler(_request):
        return httpx.Response(200, content=events, headers={"content-type": "text/event-stream"})
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return stream_once(client, "http://engine.test/v1/chat/completions", {}, {"stream": True}, threading.Event())


@pytest.mark.parametrize("odd", ODD, ids=lambda b: b.decode().strip())
def test_an_event_that_is_not_a_chunk_is_skipped(odd) -> None:
    rep = _reply(odd + GOOD + b"data: [DONE]\n\n")
    assert rep.error is None
    assert rep.text == "Hello" and rep.finish == "stop" and rep.events == 2
    assert measure(rep)["tokens"] == 2


def test_an_odd_event_between_chunks_keeps_the_usage_of_a_good_one() -> None:
    rep = _reply(GOOD + b'data: {"choices":[],"usage":[1]}\n\n' + b"data: [DONE]\n\n")
    assert rep.usage == {"prompt_tokens": 3, "completion_tokens": 2}


def test_an_error_event_still_stops_the_reply() -> None:
    rep = _reply(b'data: "keep-alive"\n\ndata: {"error":{"message":"out of memory"}}\n\n')
    assert rep.error == "the engine stopped: out of memory"
