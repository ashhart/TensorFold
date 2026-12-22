import inspect
import json

import pytest
from server_fixtures import _client
from starlette.routing import Match

from tensorfold_web import server_body

PROBES = (
    "/api/engine", "/api/engine/flags", "/api/access", "/api/connect",
    "/api/connect/compose/open-webui", "/api/fleet", "/api/diagnostic", "/api/diagnostic/report",
    "/api/machine", "/api/catalog", "/api/catalog/owner/model/verdicts", "/api/catalog/living:copy/verdicts",
    "/api/living", "/api/living/peer/peer", "/api/living/copies/copy/card", "/api/living/copies/copy/facts",
    "/api/myelin/hive/status",
    "/living-view", "/living-view/", "/living-view/graph", "/living-view/main.js", "/engine/health",
)


@pytest.mark.parametrize("token", [None, "web-token"])
def test_cross_site_probes_are_refused_before_the_handler(tmp_path, monkeypatch, token):
    c, _ = _client(tmp_path, monkeypatch, 9)
    if token:
        # Construct with a token: assigning app.state.token alone does not change the gate's closure.
        from fastapi.testclient import TestClient

        from tensorfold_web.server import create_app

        c = TestClient(create_app(settings=c.app.state.settings, engine=c.app.state.engine,
                                 catalog=c.app.state.catalog, token=token))
        c.headers["x-studio-token"] = token
    calls = []

    def probe(**_):
        calls.append(True)
        return {"ok": True}

    async def async_probe(**kw):
        return probe(**kw)

    for path in PROBES:
        scope = {"type": "http", "method": "GET", "path": path, "root_path": ""}
        route = next(r for r in c.app.routes if r.matches(scope)[0] == Match.FULL)
        monkeypatch.setattr(route.dependant, "call", async_probe if inspect.iscoroutinefunction(
            route.dependant.call) else probe)
    for path in PROBES:
        for headers in ({"sec-fetch-site": "cross-site"}, {"origin": "https://elsewhere.example"},
                        {"origin": "http://testserver:8091"}, {"origin": "null"}):
            assert c.get(path, headers=headers).status_code == 403, (path, headers)
        assert calls == [], path
    for path in PROBES:
        for headers in ({}, {"origin": "http://testserver", "sec-fetch-site": "same-origin"}):
            assert c.get(path, headers=headers).status_code == 200, path
    assert len(calls) == 2 * len(PROBES)
    assert c.get("/api/settings", headers={"origin": "https://elsewhere.example"}).status_code == 200


def test_flags_cross_site_never_runs_the_native_probe(tmp_path, monkeypatch):
    from tensorfold_web import native

    c, _ = _client(tmp_path, monkeypatch, 9)
    calls = []
    monkeypatch.setattr(native, "find_binary", lambda: "native")
    monkeypatch.setattr(native, "version_of", lambda _: calls.append("version") or "1.0.11")
    monkeypatch.setattr(native, "serve_flags", lambda _: calls.append("flags") or {})
    assert c.get("/api/engine/flags", headers={"sec-fetch-site": "cross-site"}).status_code == 403
    assert calls == []
    assert c.get("/api/engine/flags", headers={"origin": "http://testserver"}).status_code == 200
    assert calls == ["version", "flags"]


def test_probing_get_keeps_proxy_origin_and_engine_key_behavior(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from tensorfold_web import native
    from tensorfold_web.server import create_app

    old, s = _client(tmp_path, monkeypatch, 9)
    s.api_key = "engine-key"
    c = TestClient(create_app(settings=s, engine=old.app.state.engine, catalog=old.app.state.catalog, token="web-token"))
    monkeypatch.setattr(native, "find_binary", lambda: None)
    headers = {"host": "127.0.0.1:8090", "x-forwarded-host": "web.example:9443", "x-studio-token": "web-token",
               "origin": "https://web.example:9443"}
    assert c.get("/api/engine/flags", headers=headers).status_code == 200
    assert c.get("/api/engine/flags", headers={**headers, "origin": "https://web.example:9444"}).status_code == 403
    assert c.get("/api/engine/flags", headers={**headers, "sec-fetch-site": "cross-site"}).status_code == 403
    # An explicit engine key still authenticates tools to the relay, under the existing exception to browser checks.
    route = next(r for r in c.app.routes if r.path == "/engine/{path:path}")

    async def relay(**_):
        return {"ok": True}

    monkeypatch.setattr(route.dependant, "call", relay)
    assert c.get("/engine/health", headers={"authorization": "Bearer engine-key",
                                           "sec-fetch-site": "cross-site"}).status_code == 200
    assert c.get("/api/engine/flags", headers={"authorization": "Bearer engine-key"}).status_code == 401
    monkeypatch.setattr(server_body, "JSON_BODY_BYTES", 8)
    assert c.put("/api/settings", content=b"x" * 9).status_code == 401


def test_json_limit_is_before_parsing_and_ignores_content_type_and_false_length(tmp_path, monkeypatch):
    c, _ = _client(tmp_path, monkeypatch, 9)
    monkeypatch.setattr(server_body, "JSON_BODY_BYTES", 64)
    body = b'{"theme":"dark","padding":"' + b"x" * 64 + b'"}'
    for headers in ({"content-type": "application/json"}, {"content-type": "text/plain"},
                    {"content-type": "application/json", "content-length": "1"}):
        r = c.put("/api/settings", content=iter([body[:40], body[40:]]), headers=headers)
        assert r.status_code == 413 and "JSON request body" in r.json()["detail"]
    # Authentication and origin rejection precede body reads; malformed JSON still has its usual validation error.
    assert c.put("/api/settings", content=body, headers={"origin": "https://elsewhere.example"}).status_code == 403
    assert c.put("/api/settings", content=b"{", headers={"content-type": "application/json"}).status_code == 422
    assert c.put("/api/settings", json={"theme": "dark"}).json()["theme"] == "dark"


def test_every_api_json_body_route_has_a_cap(tmp_path, monkeypatch):
    import re

    c, _ = _client(tmp_path, monkeypatch, 9)
    monkeypatch.setattr(server_body, "JSON_BODY_BYTES", 64)
    monkeypatch.setattr(server_body, "SUITE_BODY_BYTES", 128)
    routes = [r for r in c.app.routes if getattr(r, "body_field", None) and r.path.startswith("/api/")]
    assert len(routes) >= 30
    for route in routes:
        path = re.sub(r"\{[^}]+\}", "example", route.path)
        method = next(iter(route.methods))
        r = c.request(method, path, content=b"x" * 129, headers={"content-type": "application/json"})
        assert r.status_code == 413 and "JSON request body" in r.json()["detail"], (method, path)
    # The one-time-code route still counts its own smaller bound, instead of buffering under the general cap.
    assert c.post("/api/access/redeem", content=b"x" * 1025).status_code == 413
    assert c.post("/api/access/redeem", json={"code": "x" * 100}).status_code == 403


def test_conversation_larger_than_audit_suggestion_still_saves(tmp_path, monkeypatch):
    c, _ = _client(tmp_path, monkeypatch, 9)
    content = "x" * (5 * 1024 * 1024)
    r = c.post("/api/conversations", json={"messages": [{"role": "user", "content": content}]})
    assert r.status_code == 200 and r.json()["messages"][0]["content"] == content


def test_suite_larger_than_regular_cap_still_imports(tmp_path, monkeypatch):
    from tensorfold_web import suites

    c, _ = _client(tmp_path, monkeypatch, 9)
    text = "x" * suites.MAX_TEXT
    prompt = {"user": text, "system": text,
              "history": [{"role": "user", "content": text}] * suites.MAX_TURNS}
    body = json.dumps({"name": "Maximum text", "prompts": [prompt] * suites.MAX_PROMPTS}).encode()
    assert len(body) > server_body.JSON_BODY_BYTES
    r = c.post("/api/bench/suites", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 200 and len(r.json()["prompts"]) == suites.MAX_PROMPTS
    # The upper bound also leaves room for a surrogate pair escaped as twelve ASCII bytes per character.
    assert suites.MAX_PROMPTS * (suites.MAX_TURNS + 2) * suites.MAX_TEXT * 12 + 100_000 < server_body.SUITE_BODY_BYTES


@pytest.mark.parametrize("model", ["owner/model\nfake log", "owner/\x00model", "x" * 4097])
def test_model_rejected_on_save_and_start_without_a_launch(tmp_path, monkeypatch, model):
    c, s = _client(tmp_path, monkeypatch, 9)
    s.remote = False
    calls = []
    monkeypatch.setattr(c.app.state.engine, "start", lambda *a, **kw: calls.append(True) or {})
    assert c.put("/api/settings", json={"model": model}).status_code == 400
    assert s.model is None
    assert c.post("/api/engine/start", json={"model": model}).status_code == 400
    s.model = model                                     # An older settings file can hold an unchecked choice.
    assert c.post("/api/engine/start", json={}).status_code == 400
    assert calls == []


def test_start_checks_the_saved_model_when_no_override_is_sent(tmp_path, monkeypatch):
    c, s = _client(tmp_path, monkeypatch, 9)
    s.remote, s.model = False, "model\nfake log"
    calls = []
    monkeypatch.setattr(c.app.state.engine, "start", lambda *a, **kw: calls.append(True) or {})
    r = c.post("/api/engine/start", json={})
    assert r.status_code == 400 and "model" in r.json()["detail"]
    assert calls == []


@pytest.mark.parametrize("key", ["short\r\nInjected: yes", "x" * 401, "nonascii-\u00e9", "key\x7f"])
def test_api_key_rejected_before_mutating_settings(tmp_path, monkeypatch, key):
    c, s = _client(tmp_path, monkeypatch, 9)
    assert c.put("/api/settings", json={"api_key": key}).status_code == 400
    assert s.api_key is None


def test_access_redeem_rejects_oversized_chunk_before_buffering(tmp_path, monkeypatch):
    import asyncio

    from fastapi import HTTPException

    from tensorfold_web.server_http import REDEEM_BYTES

    c, _ = _client(tmp_path, monkeypatch, 9)
    endpoint = next(r.endpoint for r in c.app.routes if getattr(r, "path", None) == "/api/access/redeem")

    class OversizedChunk:
        def __init__(self, size: int):
            self._size = size

        def __len__(self) -> int:
            return self._size

        def __radd__(self, other):
            raise AssertionError("access_redeem concatenated an oversized chunk before enforcing REDEEM_BYTES")

    class FakeStreamRequest:
        def __init__(self, chunks):
            self._chunks = chunks
            self.yielded = 0

        async def stream(self):
            for chunk in self._chunks:
                self.yielded += 1
                yield chunk

    for chunks in (
        [OversizedChunk(REDEEM_BYTES + 1), b"never-read"],
        [b"a" * 600, OversizedChunk(REDEEM_BYTES - 599), b"never-read"],
    ):
        req = FakeStreamRequest(chunks)
        with pytest.raises(HTTPException) as exc:
            asyncio.run(endpoint(req))
        assert exc.value.status_code == 413
        assert req.yielded == len(chunks) - 1
