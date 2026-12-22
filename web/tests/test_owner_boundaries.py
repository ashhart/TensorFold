"""Owner-only settings, relay plugin boundary, and restricted extra-argument tests."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import native
from tensorfold_web.server import create_app
from tensorfold_web.server_http import owner_request
from tensorfold_web.settings import Settings, validate

LOCAL = {"client": ("127.0.0.1", 50000), "base_url": "http://localhost"}
GUEST = {"client": ("127.0.0.1", 50000), "base_url": "http://studio.example.ts.net"}
REMOTE_PEER = {"client": ("203.0.113.20", 50000), "base_url": "http://localhost"}
SHARE = {"X-Studio-Token": "share-tok"}


def test_owner_request_requires_direct_loopback() -> None:
    assert owner_request("127.0.0.1", {"host": "localhost:8090"})
    assert owner_request("::1", {"host": "[::1]:8090"})
    assert not owner_request("127.0.0.1", {"host": "localhost:8090", "x-forwarded-for": "203.0.113.5"})
    assert not owner_request("127.0.0.1", {"host": "studio.example.ts.net"})
    assert not owner_request("203.0.113.20", {"host": "localhost:8090"})
    assert not owner_request(None, {"host": "localhost:8090"})


def test_non_owner_cannot_change_engine_target_share_or_api_key(home) -> None:
    app = create_app(
        settings=Settings(
            engine_url="http://127.0.0.1:18080",
            remote=False,
            share=False,
            api_key="owner-secret-key",
        ),
        token="share-tok",
    )
    assert app.state.engine.owned is False

    local = TestClient(app, **LOCAL)
    for guest_kw, extra_headers in (
        (GUEST, SHARE),
        (REMOTE_PEER, SHARE),
        (LOCAL, {**SHARE, "X-Forwarded-For": "203.0.113.5"}),
    ):
        client = TestClient(app, **guest_kw)
        assert client.put("/api/settings", json={"engine_url": "http://127.0.0.1:19999"}, headers=extra_headers).status_code == 403
        assert client.put("/api/settings", json={"remote": True}, headers=extra_headers).status_code == 403
        assert client.put("/api/settings", json={"share": True}, headers=extra_headers).status_code == 403
        assert client.put("/api/settings", json={"api_key": "attacker-key"}, headers=extra_headers).status_code == 403
        assert client.post("/api/settings/api-key", headers=extra_headers).status_code == 403

    assert app.state.settings.engine_url == "http://127.0.0.1:18080"
    assert app.state.settings.remote is False
    assert app.state.settings.share is False
    assert app.state.settings.api_key == "owner-secret-key"

    assert TestClient(app, **GUEST).put("/api/settings", json={"theme": "dark"}, headers=SHARE).status_code == 200
    assert app.state.settings.theme == "dark"

    assert local.put("/api/settings", json={"share": True}, headers=SHARE).status_code == 200
    assert local.put("/api/settings", json={"remote": True, "engine_url": "http://127.0.0.1:19090"}, headers=SHARE).status_code == 200
    assert local.put("/api/settings", json={"api_key": "new-owner-key"}, headers=SHARE).status_code == 200
    assert local.post("/api/settings/api-key", headers=SHARE).status_code == 200
    assert app.state.settings.engine_url == "http://127.0.0.1:19090"
    assert app.state.settings.remote is True
    assert app.state.settings.share is True
    assert app.state.settings.api_key != "new-owner-key"


def test_guest_cannot_indirectly_mint_api_key_when_share_is_on_without_key(home) -> None:
    app = create_app(
        settings=Settings(
            engine_url="http://127.0.0.1:18080",
            share=True,
            api_key=None,
            context=4096,
        ),
        token="share-tok",
    )
    guest = TestClient(app, **GUEST)
    assert guest.put("/api/settings", json={"theme": "dark"}, headers=SHARE).status_code == 200
    assert guest.put("/api/settings", json={"context": 8192}, headers=SHARE).status_code == 403
    assert app.state.settings.api_key is None
    assert app.state.settings.context == 4096


def test_concurrent_share_transition_blocks_in_flight_guest_key_mint(home, monkeypatch) -> None:
    app = create_app(
        settings=Settings(
            engine_url="http://127.0.0.1:18080",
            share=False,
            api_key=None,
            context=4096,
        ),
        token="share-tok",
    )
    guest = TestClient(app, **GUEST)

    flipped = False
    real_take = app.state.gate.take

    def enable_share_before_lock(who: str) -> None:
        nonlocal flipped
        real_take(who)
        if who == "a settings change" and not flipped:
            flipped = True
            with app.state.engine.target_lock:
                app.state.settings.share = True

    monkeypatch.setattr(app.state.gate, "take", enable_share_before_lock)

    assert guest.put("/api/settings", json={"context": 8192}, headers=SHARE).status_code == 403
    assert app.state.settings.api_key is None
    assert app.state.settings.context == 4096
    assert app.state.gate.holder is None


def test_relay_refuses_optional_plugin_routes(home, monkeypatch) -> None:
    forwarded: list[str] = []

    async def handle(self, request, path):
        from fastapi.responses import JSONResponse

        forwarded.append(path)
        return JSONResponse({"ok": True})

    monkeypatch.setattr("tensorfold_web.proxy.Proxy.handle", handle)
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080", api_key="k" * 32), token="share-tok")
    guest = TestClient(app, **REMOTE_PEER)
    local = TestClient(app, **LOCAL)
    for client in (guest, local):
        assert client.post("/engine/v1/myelin/install", json={"source": "x"}, headers=SHARE).status_code == 403
        assert client.post("/engine/V1/Myelin/mode/", json={"mode": "on"}, headers=SHARE).status_code == 403
        assert client.post("/engine/v1/hive/publish", json={}, headers=SHARE).status_code == 403
    assert guest.get("/engine/v1/models", headers=SHARE).status_code == 200
    assert forwarded == ["v1/models"]


def test_extra_args_refuse_optional_plugin_flags() -> None:
    for bad in ("--myelin", "--allow-myelin-install", "--myelin-day0", "--hive-sync"):
        assert native.managed(bad) is not None
        with pytest.raises(ValueError):
            validate({"extra_args": [bad]})
    assert native.managed("--keep-warm") is None
    assert validate({"extra_args": ["--keep-warm", "5"]}) == {"extra_args": ["--keep-warm", "5"]}
