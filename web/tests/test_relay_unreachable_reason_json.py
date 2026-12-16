"""The relay's 502 is JSON whatever the reason quotes: a quote or a control byte of the engine's answer included."""

from __future__ import annotations

import asyncio
import json
import socket
import threading

import httpx
import pytest

from tensorfold_web.proxy import Proxy


class _Req:
    method, query_params = "GET", httpx.QueryParams()
    headers = httpx.Headers({"accept": "application/json"})

    async def stream(self):
        yield b""


def _failing(exc: Exception) -> Proxy:
    p = Proxy(lambda: "http://127.0.0.1:9", lambda: None)

    def fail(request: httpx.Request) -> httpx.Response:
        raise exc

    p._client = httpx.AsyncClient(transport=httpx.MockTransport(fail))
    return p


@pytest.mark.parametrize("reason", [
    "illegal header line: bytearray(b'Bad\"Header')",
    "illegal status line: bytearray(b'HTTP/1.1 2\\x0100')",
    'a "quoted" reason with a back\\slash',
    "line one\nline two\ttab",
])
def test_the_reason_is_carried_as_a_json_string(reason) -> None:
    r = asyncio.run(_failing(httpx.RemoteProtocolError(reason)).handle(_Req(), "v1/models"))
    assert r.status_code == 502 and r.media_type == "application/json"
    assert json.loads(r.body) == {"error": {"message": f"engine unreachable: {reason}"}}


def test_a_plain_reason_reads_as_before() -> None:
    r = asyncio.run(_failing(httpx.ConnectError("[Errno 111] Connection refused")).handle(_Req(), "v1/models"))
    assert r.status_code == 502
    assert json.loads(r.body)["error"]["message"] == "engine unreachable: [Errno 111] Connection refused"


def _server(answer: bytes) -> int:
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve() -> None:
        c, _ = srv.accept()
        with c:
            c.recv(65536)
            c.sendall(answer)
        srv.close()

    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1]


def test_through_the_app_a_header_with_a_quote_gives_a_json_502(home) -> None:
    from fastapi.testclient import TestClient

    from tensorfold_web.server import create_app
    from tensorfold_web.settings import Settings

    port = _server(b'HTTP/1.1 200 OK\r\nBad"Header\r\n\r\n')
    c = TestClient(create_app(settings=Settings(engine_url=f"http://127.0.0.1:{port}"), token=None),
                   client=("127.0.0.1", 50000), base_url="http://127.0.0.1", raise_server_exceptions=False)
    r = c.get("/engine/v1/models")
    assert r.status_code == 502
    message = r.json()["error"]["message"]
    assert message.startswith("engine unreachable: ") and 'Bad"Header' in message
