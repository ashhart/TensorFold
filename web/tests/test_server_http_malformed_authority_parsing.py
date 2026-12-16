import asyncio

import httpx
import pytest
from fastapi import FastAPI

from tensorfold_web import server_http, server_security


@pytest.mark.parametrize("authority", ["[", "[::1", "localhost]", "[invalid]", "[127.0.0.1]"])
@pytest.mark.parametrize("scheme", ["http", "https"])
def test_malformed_authorities_do_not_escape_the_origin_parser(authority, scheme):
    assert server_http._site(authority, scheme) is None


def app():
    application = FastAPI()
    server_security.install(lambda request: False, [], application, lambda: "l", "t", lambda: "v",
                            server_http.LOOPBACK_NAMES)

    @application.post("/api/change")
    async def change():
        return {"changed": True}

    return application


@pytest.mark.parametrize("forwarded", ["[", "[::1", "[invalid]"])
def test_malformed_forwarded_authorities_do_not_break_same_origin_requests(forwarded):
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app()),
                                     base_url="http://localhost") as client:
            return await client.post("/api/change", headers={"origin": "http://localhost",
                                     "x-forwarded-host": forwarded, "x-studio-token": "t"})

    response = asyncio.run(run())
    assert response.status_code == 200
    assert response.json() == {"changed": True}


@pytest.mark.parametrize(("authority", "scheme", "expected"), [
    ("", "http", None), ("localhost:bad", "http", None), ("localhost:65536", "http", None),
    ("LOCALHOST", "http", ("localhost", 80)), ("localhost", "https", ("localhost", 443)),
    ("localhost:8090", "http", ("localhost", 8090)), ("[::1]:8090", "http", ("::1", 8090)),
    ("[::1]", "https", ("::1", 443)),
])
def test_well_formed_authority_and_invalid_port_controls(authority, scheme, expected):
    assert server_http._site(authority, scheme) == expected


def test_a_different_origin_remains_refused():
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app()),
                                     base_url="http://localhost") as client:
            return await client.post("/api/change", headers={"origin": "http://other.example",
                                     "x-forwarded-host": "[", "x-studio-token": "t"})

    assert asyncio.run(run()).status_code == 403
