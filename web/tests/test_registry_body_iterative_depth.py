import asyncio
import json

import httpx
import pytest
from starlette.requests import Request

from tensorfold_web import myelin_hive_registry as registry


def _read(raw):
    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}
    return asyncio.run(registry._body(Request({"type": "http"}, receive)))


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16", "utf-16-le", "utf-16-be", "utf-32", "utf-32-le", "utf-32-be"])
@pytest.mark.parametrize("shape", ["array", "object"])
def test_overdeep_registry_bodies_are_refused_before_decoding(encoding, shape, monkeypatch):
    nested = "[" * 129 + "0" + "]" * 129 if shape == "array" else '{"x":' * 129 + "0" + "}" * 129
    raw = nested.encode(encoding)
    original = json.loads
    reached = []

    def decode(text, *args, **kwargs):
        reached.append(True)
        return original(text, *args, **kwargs)

    monkeypatch.setattr(registry.json, "loads", decode)
    assert _read(raw) is None
    assert reached == []


@pytest.mark.parametrize("raw", [b"[" * 2000 + b"0" + b"]" * 2000, b"\xff", b'{"x":'])
def test_deep_or_malformed_inputs_are_unavailable(raw):
    assert _read(raw) is None


@pytest.mark.parametrize("path", ["/v1/genomes", "/v1/votes"])
def test_routes_return_the_existing_json_error_for_excessive_depth(path):
    async def call():
        app = registry.create_registry_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://example.test") as client:
            return await client.post(path, content=b"[" * 129 + b"0" + b"]" * 129)
    response = asyncio.run(call())
    assert response.status_code == 400
    assert response.json() == registry.NOT_JSON[1]


def test_depth_limit_accepts_boundary_and_does_not_count_string_contents():
    assert _read(("[" * 128 + "0" + "]" * 128).encode()) == {}
    text = '[{\\"' * 300
    raw = json.dumps({"text": text, "nested": {"ok": True}}).encode()
    assert _read(raw) == {"text": text, "nested": {"ok": True}}
    assert _read(b'"scalar"') == {}
    assert _read(b'{"ok": true}') == {"ok": True}
