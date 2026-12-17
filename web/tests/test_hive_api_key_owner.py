"""Owner-only engine API-key rotation and share-triggered key minting while Myelin Hive is enabled."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tensorfold_web.server import create_app
from tensorfold_web.settings import Settings

LOCAL = {"client": ("127.0.0.1", 50000), "base_url": "http://localhost"}
GUEST = {"client": ("127.0.0.1", 50000), "base_url": "http://studio.example.ts.net"}
SHARE = {"X-Studio-Token": "share-tok"}


def test_guest_cannot_rotate_or_mint_api_key_while_hive_is_on(home, monkeypatch) -> None:
    app = create_app(
        settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=True, api_key=None),
        token="share-tok",
    )
    hive = app.state.myelin_hive
    monkeypatch.setattr(hive._daemon, "start", lambda: None)
    monkeypatch.setattr(hive._daemon, "wake", lambda: None)
    monkeypatch.setattr(hive._daemon, "stop", lambda: None)

    guest = TestClient(app, **GUEST)
    local = TestClient(app, **LOCAL)

    assert guest.post("/api/settings/api-key", headers=SHARE).status_code == 403
    assert app.state.settings.api_key is None

    assert guest.put("/api/settings", json={"share": True}, headers=SHARE).status_code == 403
    assert app.state.settings.share is False
    assert app.state.settings.api_key is None

    s = app.state.settings
    s.share = True
    try:
        assert guest.put("/api/settings", json={"theme": "dark"}, headers=SHARE).status_code == 200
        assert guest.put("/api/settings", json={"context": 8192}, headers=SHARE).status_code == 403
        assert app.state.settings.api_key is None
    finally:
        s.share = False

    assert local.post("/api/settings/api-key", headers=SHARE).status_code == 200
    owner_key = app.state.settings.api_key
    assert owner_key

    assert guest.post("/api/settings/api-key", headers=SHARE).status_code == 403
    assert app.state.settings.api_key == owner_key

    assert guest.put("/api/settings", json={"share": True}, headers=SHARE).status_code == 200
    assert guest.put("/api/settings", json={"share": False}, headers=SHARE).status_code == 200
    assert app.state.settings.api_key == owner_key


def test_guest_api_key_rotation_and_share_mint_stay_allowed_when_hive_is_off(home) -> None:
    app = create_app(
        settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=False, api_key=None),
        token="share-tok",
    )
    guest = TestClient(app, **GUEST)

    assert guest.put("/api/settings", json={"share": True}, headers=SHARE).status_code == 200
    first_key = app.state.settings.api_key
    assert first_key

    assert guest.post("/api/settings/api-key", headers=SHARE).status_code == 200
    assert app.state.settings.api_key != first_key
