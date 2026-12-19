"""Owner-only engine API-key rotation and share-triggered key minting while Myelin Hive is enabled."""

from __future__ import annotations

import threading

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


def _stub_hive_daemon(app, monkeypatch) -> None:
    hive = app.state.myelin_hive
    monkeypatch.setattr(hive._daemon, "start", lambda: None)
    monkeypatch.setattr(hive._daemon, "wake", lambda: None)
    monkeypatch.setattr(hive._daemon, "stop", lambda: None)


def test_concurrent_hive_enable_blocks_in_flight_guest_api_key_rotation(home, monkeypatch) -> None:
    app = create_app(
        settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=False, api_key="initial-key"),
        token="share-tok",
    )
    _stub_hive_daemon(app, monkeypatch)
    guest = TestClient(app, **GUEST)
    local = TestClient(app, **LOCAL)
    initial_gen = app.state.engine.generation

    entered_gate = threading.Event()
    hive_enabled = threading.Event()
    real_take = app.state.gate.take

    def pause_after_take(who: str) -> None:
        real_take(who)
        if who == "a new engine key" and not entered_gate.is_set():
            entered_gate.set()
            assert hive_enabled.wait(timeout=5.0)

    monkeypatch.setattr(app.state.gate, "take", pause_after_take)

    result: dict[str, int] = {}

    def run_guest() -> None:
        result["status"] = guest.post("/api/settings/api-key", headers=SHARE).status_code

    worker = threading.Thread(target=run_guest)
    worker.start()
    assert entered_gate.wait(timeout=5.0)
    # Owner enables Hive concurrently before guest enters eng.target_lock.
    assert local.put("/api/settings", json={"myelin_hive": True}, headers=SHARE).status_code == 200
    hive_enabled.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()

    assert result["status"] == 403
    assert app.state.settings.myelin_hive is True
    assert app.state.settings.api_key == "initial-key"
    assert app.state.engine.generation == initial_gen
    assert app.state.gate.holder is None
    # Owner rotation remains allowed while Hive is on.
    assert local.post("/api/settings/api-key", headers=SHARE).status_code == 200
    assert app.state.settings.api_key != "initial-key"


def test_concurrent_hive_enable_blocks_in_flight_guest_share_key_mint(home, monkeypatch) -> None:
    app = create_app(
        settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=False, share=False, api_key=None),
        token="share-tok",
    )
    _stub_hive_daemon(app, monkeypatch)
    guest = TestClient(app, **GUEST)
    local = TestClient(app, **LOCAL)
    initial_gen = app.state.engine.generation

    entered_gate = threading.Event()
    hive_enabled = threading.Event()
    real_take = app.state.gate.take

    def pause_after_take(who: str) -> None:
        real_take(who)
        if who == "a settings change" and not entered_gate.is_set():
            entered_gate.set()
            assert hive_enabled.wait(timeout=5.0)

    monkeypatch.setattr(app.state.gate, "take", pause_after_take)

    result: dict[str, int] = {}

    def run_guest() -> None:
        result["status"] = guest.put("/api/settings", json={"share": True}, headers=SHARE).status_code

    worker = threading.Thread(target=run_guest)
    worker.start()
    assert entered_gate.wait(timeout=5.0)
    assert local.put("/api/settings", json={"myelin_hive": True}, headers=SHARE).status_code == 200
    hive_enabled.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()

    assert result["status"] == 403
    assert app.state.settings.myelin_hive is True
    assert app.state.settings.share is False
    assert app.state.settings.api_key is None
    assert app.state.engine.generation == initial_gen
    assert app.state.gate.holder is None
    # Owner enabling share still mints a key while Hive is on.
    assert local.put("/api/settings", json={"share": True}, headers=SHARE).status_code == 200
    assert app.state.settings.share is True
    assert app.state.settings.api_key


def test_concurrent_share_transition_blocks_in_flight_guest_key_mint(home, monkeypatch) -> None:
    app = create_app(
        settings=Settings(
            engine_url="http://127.0.0.1:18080",
            myelin_hive=True,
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
        settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=False, share=True, api_key=None),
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
        resp = guest.put("/api/settings", json={"share": True, "theme": "dark"}, headers=SHARE)

    assert resp.status_code == 200
    assert app.state.settings.myelin_hive is True
    assert app.state.settings.theme == "dark"
    assert app.state.settings.api_key is None


def test_concurrent_hive_enable_blocks_in_flight_guest_engine_target_change(home, monkeypatch) -> None:
    app = create_app(
        settings=Settings(engine_url="http://127.0.0.1:18080", myelin_hive=False, api_key=None),
        token="share-tok",
    )
    _stub_hive_daemon(app, monkeypatch)
    guest = TestClient(app, **GUEST)
    local = TestClient(app, **LOCAL)

    entered_gate = threading.Event()
    hive_enabled = threading.Event()
    real_take = app.state.gate.take

    def pause_after_take(who: str) -> None:
        real_take(who)
        if who == "a settings change" and not entered_gate.is_set():
            entered_gate.set()
            assert hive_enabled.wait(timeout=5.0)

    monkeypatch.setattr(app.state.gate, "take", pause_after_take)

    result: dict[str, int] = {}

    def run_guest() -> None:
        result["status"] = guest.put(
            "/api/settings", json={"engine_url": "http://127.0.0.1:19090"}, headers=SHARE
        ).status_code

    worker = threading.Thread(target=run_guest)
    worker.start()
    assert entered_gate.wait(timeout=5.0)
    assert local.put("/api/settings", json={"myelin_hive": True}, headers=SHARE).status_code == 200
    hive_enabled.set()
    worker.join(timeout=5.0)
    assert not worker.is_alive()

    assert result["status"] == 403
    assert app.state.settings.myelin_hive is True
    assert app.state.settings.engine_url == "http://127.0.0.1:18080"
    assert app.state.gate.holder is None
