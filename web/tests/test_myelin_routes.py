"""Myelin's TensorFold Web routes: Hive off by default, kernel changes from this machine's owner only."""

from __future__ import annotations

from fastapi.testclient import TestClient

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
    keyed = guest.post("/engine/v1/myelin/install", json={}, headers={"Authorization": "Bearer " + "k" * 32})
    assert keyed.status_code == 200
    assert forwarded == ["v1/myelin/status", "v1/myelin/install", "v1/myelin/install"]
