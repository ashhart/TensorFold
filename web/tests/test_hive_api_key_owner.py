"""Unconditional owner-only engine target, sharing, and API-key settings regardless of Hive or ownership state."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tensorfold_web.server import create_app
from tensorfold_web.settings import Settings

LOCAL = {"client": ("127.0.0.1", 50000), "base_url": "http://localhost"}
GUEST = {"client": ("127.0.0.1", 50000), "base_url": "http://studio.example.ts.net"}
REMOTE_PEER = {"client": ("203.0.113.20", 50000), "base_url": "http://localhost"}
SHARE = {"X-Studio-Token": "share-tok"}


def _stub_hive_daemon(app, monkeypatch) -> None:
    hive = app.state.myelin_hive
    monkeypatch.setattr(hive._daemon, "start", lambda: None)
    monkeypatch.setattr(hive._daemon, "wake", lambda: None)
    monkeypatch.setattr(hive._daemon, "stop", lambda: None)


@pytest.mark.parametrize("hive_on", [False, True])
def test_non_owner_cannot_change_engine_target_share_or_api_key(home, monkeypatch, hive_on: bool) -> None:
    app = create_app(
        settings=Settings(
            engine_url="http://127.0.0.1:18080",
            remote=False,
            share=False,
            api_key="owner-secret-key",
            myelin_hive=hive_on,
        ),
        token="share-tok",
    )
    _stub_hive_daemon(app, monkeypatch)
    assert app.state.engine.owned is False

    local = TestClient(app, **LOCAL)
    for guest_kw, extra_headers in (
        (GUEST, SHARE),
        (REMOTE_PEER, SHARE),
        (LOCAL, {**SHARE, "X-Forwarded-For": "203.0.113.5"}),
    ):
        guest = TestClient(app, **guest_kw)
        for payload in (
            {"engine_url": "http://attacker.example:9090"},
            {"remote": True},
            {"api_key": "attacker-key"},
            {"api_key": None},
            {"share": True},
            {"engine_url": "http://attacker.example:9090", "remote": True},
        ):
            r = guest.put("/api/settings", json=payload, headers=extra_headers)
            assert r.status_code == 403, (hive_on, payload, r.status_code)
        assert guest.post("/api/settings/api-key", headers=extra_headers).status_code == 403

    assert app.state.settings.engine_url == "http://127.0.0.1:18080"
    assert app.state.settings.remote is False
    assert app.state.settings.share is False
    assert app.state.settings.api_key == "owner-secret-key"

    # Non-sensitive UI settings remain editable by a share-token guest.
    assert TestClient(app, **GUEST).put("/api/settings", json={"theme": "dark"}, headers=SHARE).status_code == 200
    assert app.state.settings.theme == "dark"

    # Direct loopback owner can still update engine_url, remote, share, and api_key.
    assert local.put("/api/settings", json={"share": True}, headers=SHARE).status_code == 200
    assert local.put("/api/settings", json={"remote": True, "engine_url": "http://127.0.0.1:19090"}, headers=SHARE).status_code == 200
    assert local.put("/api/settings", json={"api_key": "new-owner-key"}, headers=SHARE).status_code == 200
    assert local.post("/api/settings/api-key", headers=SHARE).status_code == 200
    assert app.state.settings.engine_url == "http://127.0.0.1:19090"
    assert app.state.settings.remote is True
    assert app.state.settings.share is True
    assert app.state.settings.api_key != "new-owner-key"


def test_guest_cannot_indirectly_mint_api_key_when_share_is_on_without_key(home, monkeypatch) -> None:
    for hive_on in (False, True):
        app = create_app(
            settings=Settings(
                engine_url="http://127.0.0.1:18080",
                myelin_hive=hive_on,
                share=True,
                api_key=None,
                context=4096,
            ),
            token="share-tok",
        )
        _stub_hive_daemon(app, monkeypatch)
        guest = TestClient(app, **GUEST)
        assert guest.put("/api/settings", json={"theme": "dark"}, headers=SHARE).status_code == 200
        assert guest.put("/api/settings", json={"context": 8192}, headers=SHARE).status_code == 403
        assert app.state.settings.api_key is None
        assert app.state.settings.context == 4096


def test_concurrent_share_transition_blocks_in_flight_guest_key_mint(home, monkeypatch) -> None:
    app = create_app(
        settings=Settings(
            engine_url="http://127.0.0.1:18080",
            myelin_hive=False,
            share=False,
            api_key=None,
            context=4096,
        ),
        token="share-tok",
    )
    _stub_hive_daemon(app, monkeypatch)
    guest = TestClient(app, **GUEST)

    flipped = False
    real_take = app.state.gate.take

    def enable_share_before_lock(who: str) -> None:
        nonlocal flipped
        real_take(who)
        if who == "a settings change" and not flipped:
            flipped = True
            # Share flips on with no key after guest passed pre-check but before eng.target_lock.
            with app.state.engine.target_lock:
                app.state.settings.share = True

    monkeypatch.setattr(app.state.gate, "take", enable_share_before_lock)

    assert guest.put("/api/settings", json={"context": 8192}, headers=SHARE).status_code == 403
    assert app.state.settings.api_key is None
    assert app.state.settings.context == 4096
    assert app.state.gate.holder is None


def test_busy_filtered_guest_put_stays_allowed_when_hive_enables_concurrently(home, monkeypatch) -> None:
    app = create_app(
        settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=False, share=True, api_key=None, context=4096),
        token="share-tok",
    )
    _stub_hive_daemon(app, monkeypatch)
    guest = TestClient(app, **GUEST)
    local = TestClient(app, **LOCAL)

    real_take = app.state.gate.take

    def enable_hive_on_busy(who: str) -> None:
        try:
            real_take(who)
        except Exception:
            assert local.put("/api/settings", json={"myelin_hive": True}, headers=SHARE).status_code == 200
            raise

    monkeypatch.setattr(app.state.gate, "take", enable_hive_on_busy)

    with app.state.gate.hold("comparison"):
        resp = guest.put("/api/settings", json={"theme": "dark"}, headers=SHARE)

    assert resp.status_code == 200
    assert app.state.settings.theme == "dark"
    assert app.state.settings.api_key is None
