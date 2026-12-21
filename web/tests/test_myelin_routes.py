"""Myelin's TensorFold Web routes: Hive off by default, kernel changes from this machine's owner only."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import native
from tensorfold_web.server import create_app
from tensorfold_web.server_http import myelin_change, owner_request
from tensorfold_web.settings import Settings

LOCAL = {"client": ("127.0.0.1", 50000), "base_url": "http://localhost"}


def test_owner_request_is_a_direct_loopback_caller() -> None:
    assert owner_request("127.0.0.1", {"host": "localhost:8000"})
    assert owner_request("::1", {"host": "[::1]:8000"})
    assert not owner_request("203.0.113.20", {"host": "localhost:8000"})            # another device
    assert not owner_request("127.0.0.1", {"host": "studio.example.ts.net"})        # a tunnel's name
    assert not owner_request("127.0.0.1", {"host": "localhost", "x-forwarded-for": "203.0.113.5"})
    assert not owner_request(None, {"host": "localhost"})


def test_myelin_change_names_every_kernel_changing_route() -> None:
    for route in ("install", "uninstall", "mode", "reset", "step", "check", "profile", "graph/fuse", "graph/inspect"):
        assert myelin_change(f"v1/myelin/{route}") and myelin_change(f"/V1/Myelin/{route}/")
    for route in ("v1/myelin/status", "v1/myelin/source", "v1/myelin/events", "v1/chat/completions"):
        assert not myelin_change(route)


def test_hive_routes_refuse_while_off_and_for_guests(home) -> None:
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token=None)
    local = TestClient(app, **LOCAL)
    assert local.get("/api/myelin/hive/status").json()["enabled"] is False
    assert local.get("/api/myelin/hive/genomes").json() == {"genomes": []}
    for route in ("config", "publish", "ingest", "verify", "sync", "tick"):
        assert local.post(f"/api/myelin/hive/{route}", json={}).status_code == 409
    on = create_app(settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=True), token=None)
    guest = TestClient(on, client=("203.0.113.20", 50000), base_url="http://localhost")
    for route in ("config", "publish", "ingest", "verify", "sync", "tick"):
        assert guest.post(f"/api/myelin/hive/{route}", json={}).status_code == 403
    assert TestClient(on, **LOCAL).post("/api/myelin/hive/ingest", json={"schema": "x"}).json()["ok"] is False
    pin = {"myelin_hive_publishers": ["a" * 64]}
    assert guest.put("/api/settings", json=pin).status_code == 403
    assert guest.put("/api/settings", json={"myelin_hive": False}).status_code == 403
    assert TestClient(on, **LOCAL).put("/api/settings", json=pin).json()["myelin_hive_publishers"] == ["a" * 64]


def test_synth_and_relay_kernel_changes_are_owner_only(home, monkeypatch) -> None:
    forwarded: list[str] = []

    async def handle(self, request, path):
        from fastapi.responses import JSONResponse

        forwarded.append(path)
        return JSONResponse({"ok": True})

    monkeypatch.setattr("tensorfold_web.proxy.Proxy.handle", handle)
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080", api_key="k" * 32), token=None)
    guest = TestClient(app, client=("203.0.113.20", 50000), base_url="http://localhost")
    assert guest.post("/api/myelin/synth/config", json={"enabled": True}).status_code == 403
    assert guest.post("/api/myelin/synth/step", json={}).status_code == 403
    assert guest.post("/engine/v1/myelin/install", json={"source": "x", "shape_id": 1}).status_code == 403
    assert guest.post("/engine/v1/myelin/mode", json={"mode": "myelin"}).status_code == 403
    assert guest.get("/engine/v1/myelin/status").status_code == 200       # reading stays as before
    local = TestClient(app, **LOCAL)
    assert local.post("/engine/v1/myelin/install", json={"source": "x", "shape_id": 1}).status_code == 200
    # the engine's key is no proof of ownership: /api/connect hands it to anyone who holds Web's token
    keyed = guest.post("/engine/v1/myelin/install", json={}, headers={"Authorization": "Bearer " + "k" * 32})
    assert keyed.status_code == 403
    assert guest.put("/api/settings", json={"myelin": True}).status_code == 403
    assert forwarded == ["v1/myelin/status", "v1/myelin/install"]


def test_synth_external_endpoint_requires_owner_settings_opt_in(home) -> None:
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token=None)
    local = TestClient(app, **LOCAL)
    guest = TestClient(app, client=("203.0.113.20", 50000), base_url="http://localhost")
    # Plain HTTP to non-loopback is refused everywhere.
    assert local.post("/api/myelin/synth/config", json={"endpoint_url": "http://evil.example"}).status_code == 400
    assert local.put("/api/settings", json={"myelin_synth_endpoint": "http://evil.example"}).status_code == 400
    # External HTTPS is refused until owner explicitly opts in and pins the URL in Settings.
    assert local.post("/api/myelin/synth/config", json={"endpoint_url": "https://api.example.com"}).status_code == 409
    assert guest.put("/api/settings", json={"myelin_synth_external": True}).status_code == 403
    assert guest.put("/api/settings", json={"myelin_synth_endpoint": "https://api.example.com"}).status_code == 403
    # Loopback endpoint stays on this machine and works without external opt-in.
    assert local.post("/api/myelin/synth/config", json={"endpoint_url": "http://127.0.0.1:18081"}).status_code == 200
    # Opting in via owner Settings allows only the pinned HTTPS endpoint.
    assert local.put(
        "/api/settings",
        json={"myelin_synth_external": True, "myelin_synth_endpoint": "https://api.example.com"},
    ).status_code == 200
    assert local.post("/api/myelin/synth/config", json={"endpoint_url": "https://other.example.com"}).status_code == 409
    assert local.post("/api/myelin/synth/config", json={"endpoint_url": "https://api.example.com"}).status_code == 200


def test_relay_myelin_change_refuses_every_engine_key_from_another_machine(home, tmp_path, monkeypatch) -> None:
    forwarded: list[str] = []

    async def handle(self, request, path):
        from fastapi.responses import JSONResponse

        forwarded.append(path)
        return JSONResponse({"ok": True})

    monkeypatch.setattr("tensorfold_web.proxy.Proxy.handle", handle)
    keys_file = tmp_path / "keys.txt"
    keys_file.write_text("app[inference]: infer-secret\nops[admin]: admin-secret\n", encoding="utf-8")

    # Scoped inference key cannot pass myelin_change through the relay.
    app_inf = create_app(
        settings=Settings(
            engine_url="http://127.0.0.1:18080",
            api_key="infer-secret",
            extra_args=["--api-keys", str(keys_file)],
        ),
        token=None,
    )
    guest_inf = TestClient(app_inf, client=("203.0.113.20", 50000), base_url="http://localhost")
    assert guest_inf.post(
        "/engine/v1/myelin/install",
        json={},
        headers={"Authorization": "Bearer infer-secret"},
    ).status_code == 403

    # An admin-scoped key is refused as well, with or without Web's share token; percent-encoded paths are checked.
    app_adm = create_app(
        settings=Settings(
            engine_url="http://127.0.0.1:18080",
            api_key="admin-secret",
            extra_args=["--api-keys", str(keys_file)],
        ),
        token="share-tok",
    )
    guest_adm = TestClient(app_adm, client=("203.0.113.20", 50000), base_url="http://localhost")
    assert guest_adm.post(
        "/engine/v1/myelin/%69nstall",
        json={},
        headers={"X-Studio-Token": "share-tok"},
    ).status_code == 403
    assert guest_adm.post(
        "/engine/v1/myelin/install",
        json={},
        headers={"Authorization": "Bearer admin-secret", "X-Studio-Token": "share-tok"},
    ).status_code == 403
    res_adm = guest_adm.post(
        "/engine/v1/myelin/install",
        json={},
        headers={"Authorization": "Bearer admin-secret"},
    )
    assert res_adm.status_code == 403
    assert "this machine only" in res_adm.json()["detail"]
    assert "may call them" not in res_adm.json()["detail"]
    assert forwarded == []
    local_adm = TestClient(app_adm, **LOCAL)
    assert local_adm.post("/engine/v1/myelin/install", json={}, headers={"X-Studio-Token": "share-tok"}).status_code == 200
    assert forwarded == ["v1/myelin/install"]


def test_hive_daemon_stops_when_settings_turn_hive_off(home, monkeypatch) -> None:
    events: list[str] = []
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=True), token=None)
    hive = app.state.myelin_hive
    monkeypatch.setattr(hive._daemon, "start", lambda: events.append("start"))
    monkeypatch.setattr(hive._daemon, "wake", lambda: events.append("wake"))
    monkeypatch.setattr(hive._daemon, "stop", lambda: events.append("stop"))

    local = TestClient(app, **LOCAL)
    assert local.post("/api/myelin/hive/config", json={"auto_pull": True}).status_code == 200
    assert events == ["start", "wake"]
    assert local.put("/api/settings", json={"myelin_hive": False}).status_code == 200
    assert events[-1] == "stop"
    assert local.put("/api/settings", json={"myelin_hive": True}).status_code == 200
    assert events[-2:] == ["start", "wake"]
    assert local.post("/api/myelin/hive/config", json={"auto_pull": False}).status_code == 200
    assert events[-1] == "stop"


def test_guest_cannot_retarget_engine_while_hive_is_on(home, monkeypatch) -> None:
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=True), token=None)
    hive = app.state.myelin_hive
    monkeypatch.setattr(hive._daemon, "start", lambda: None)
    monkeypatch.setattr(hive._daemon, "wake", lambda: None)
    monkeypatch.setattr(hive._daemon, "stop", lambda: None)

    guest = TestClient(app, client=("203.0.113.20", 50000))
    assert guest.put(
        "/api/settings",
        json={"engine_url": "http://203.0.113.9:8080", "remote": True},
    ).status_code == 403
    assert guest.put("/api/settings", json={"api_key": "attacker-key"}).status_code == 403

    local = TestClient(app, **LOCAL)
    assert local.put(
        "/api/settings",
        json={"engine_url": "http://203.0.113.9:8080", "remote": True},
    ).status_code == 200


def test_myelin_subflags_are_refused_in_extra_args_and_stripped_by_safe_extra(home) -> None:
    app = create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token="share-tok")
    guest = TestClient(
        app,
        client=("127.0.0.1", 50000),
        base_url="http://studio.example.ts.net",
        headers={"X-Studio-Token": "share-tok"},
    )
    assert guest.put("/api/settings", json={"myelin": True}).status_code == 403
    flags = {
        "--myelin": {"value": False},
        "--myelin-day0": {"value": False},
        "--myelin-cache-dir": {"value": True},
        "--myelin-no-cache": {"value": False},
        "--allow-myelin-install": {"value": False},
        "--keep-warm": {"value": True},
    }
    for extra in (
        ["--myelin-day0"],
        ["--myelin-cache-dir", "/tmp/myelin-cache"],
        ["--myelin-cache-dir=/tmp/myelin-cache"],
        ["--myelin-no-cache"],
        ["--allow-myelin-install"],
    ):
        r = guest.put("/api/settings", json={"extra_args": extra})
        assert r.status_code == 400 and "set by TensorFold Web" in r.json()["detail"], extra
        with pytest.raises(ValueError, match="set by TensorFold Web"):
            native.check_extra(extra, flags)
    assert app.state.settings.extra_args == []
    kept, dropped = native.safe_extra([
        "--myelin-day0",
        "--myelin-cache-dir",
        "/tmp/myelin-cache",
        "--myelin-cache-dir=/tmp/myelin-cache",
        "--myelin-no-cache",
        "--allow-myelin-install",
        "--keep-warm",
        "5",
    ])
    assert kept == ["--keep-warm", "5"]
    assert dropped == [
        "--myelin-day0",
        "--myelin-cache-dir",
        "--myelin-cache-dir",
        "--myelin-no-cache",
        "--allow-myelin-install",
    ]
    assert native.managed("--no-drafts") is None and native.managed("--myelinish") is None
