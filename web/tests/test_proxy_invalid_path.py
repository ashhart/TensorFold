"""The engine relay answers a path it cannot send with a 400, not a server error."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from tensorfold_web.proxy import Proxy


class _Req:
    method, query_params = "GET", httpx.QueryParams()
    headers = httpx.Headers({"accept": "application/json"})

    async def stream(self):
        yield b""


def _proxy(sent: list) -> Proxy:
    p = Proxy(lambda: "http://engine.test:8080", lambda: None)
    p._client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda r: sent.append(r.url.path) or httpx.Response(200, json={"ok": True})))
    return p


@pytest.mark.parametrize("path", ["v1/mo\x00dels", "v1/a\x7fb", "v1/\x1bmodels"])
def test_a_path_with_a_control_character_is_a_400(path) -> None:
    sent: list = []
    r = asyncio.run(_proxy(sent).handle(_Req(), path))
    assert r.status_code == 400
    assert b"not a path the relay can send" in r.body
    assert sent == []


def test_an_ordinary_path_is_still_relayed() -> None:
    sent: list = []
    r = asyncio.run(_proxy(sent).handle(_Req(), "v1/models"))
    assert r.status_code == 200
    assert sent == ["/v1/models"]


def test_through_the_app_a_percent_encoded_nul_is_a_400(home) -> None:
    from fastapi.testclient import TestClient

    from tensorfold_web.server import create_app
    from tensorfold_web.settings import Settings

    c = TestClient(create_app(settings=Settings(engine_url="http://127.0.0.1:9"), token=None),
                   client=("127.0.0.1", 50000), base_url="http://localhost", raise_server_exceptions=False)
    r = c.get("/engine/v1/mo%00dels")
    assert r.status_code == 400
    assert "not a path the relay can send" in r.json()["error"]["message"]
