import asyncio
import json

import pytest

from tensorfold_web import server_body


def request(body, *, path="/api/settings", step=7):
    sent, called, replayed = [], [], []
    chunks = [body[i:i + step] for i in range(0, len(body), step)] or [b""]
    pending = [{"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1}
               for i, chunk in enumerate(chunks)]

    async def receive():
        return pending.pop(0)

    async def downstream(scope, receive, send):
        called.append(True)
        replayed.append((await receive())["body"])
        await send({"type": "http.response.start", "status": 200})

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": path, "headers": [], "method": "PUT"}
    asyncio.run(server_body.JSONBodyLimit(downstream)(scope, receive, send))
    return sent, called, replayed


@pytest.mark.parametrize("shape", ["array", "object", "mixed"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-32"])
def test_requests_over_the_depth_limit_never_reach_the_framework(shape, encoding):
    if shape == "array":
        text = "[" * 129 + "0" + "]" * 129
    elif shape == "object":
        text = '{"a":' * 129 + "0" + "}" * 129
    else:
        text = '{"a":[' * 65 + "0" + "]}" * 65
    sent, called, replayed = request(text.encode(encoding))
    assert not called and not replayed
    assert sent[0]["status"] == 400
    assert json.loads(sent[1]["body"]) == {"detail": "JSON request nesting exceeds 128 levels"}


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
def test_exact_boundary_and_quoted_brackets_escapes_and_unicode_are_preserved(encoding):
    content = 'quoted " and slash \\\\ and brackets ' + "[{}]" * 150 + " café"
    text = "[" * 128 + json.dumps(content, ensure_ascii=False) + "]" * 128
    body = text.encode(encoding)
    sent, called, replayed = request(body, step=1)
    assert sent[0]["status"] == 200
    assert called == [True]
    assert replayed == [body]


@pytest.mark.parametrize("body", [b"\xff", b'{"name":"\xff"}'])
def test_invalid_unicode_is_reported_before_downstream_parsing(body):
    sent, called, _ = request(body)
    assert not called
    assert sent[0]["status"] == 400
    assert "Unicode" in json.loads(sent[1]["body"])["detail"]


@pytest.mark.parametrize("body", [b"", b"null", b"{}", b"[]", b'{"name":"ordinary"}'])
def test_shallow_and_empty_body_controls_are_replayed(body):
    sent, called, replayed = request(body)
    assert sent[0]["status"] == 200
    assert called == [True] and replayed == [body]


@pytest.mark.parametrize("path", ["/api/bench/suites", "/api/bench/suites/custom"])
def test_suite_requests_use_the_same_depth_bound(path):
    sent, called, _ = request(("[" * 129 + "0" + "]" * 129).encode(), path=path)
    assert sent[0]["status"] == 400
    assert not called
