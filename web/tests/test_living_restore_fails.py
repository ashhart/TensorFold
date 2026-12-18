"""A restore that fails gives a served living copy back to serving instead of leaving the engine stopped."""

from __future__ import annotations

import time

from fastapi.testclient import TestClient
from living_fixtures import _snapshot

from tensorfold_web import living, living_versions
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine, Health
from tensorfold_web.server import create_app

BASE = "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit"


class _Engine(Engine):
    """Serves living:eden until stopped; a start serves again."""

    def __init__(self, s) -> None:
        super().__init__(s)
        self.serving, self.model, self.calls = True, "living:eden", []

    @property
    def owned(self) -> bool:
        return self.serving

    def stop(self, **kw) -> dict:
        self.calls.append("stop")
        self.serving = False
        return {}

    def start(self, model, **kw) -> dict:
        self.calls.append(f"start {model}")
        self.serving, self.model = True, model
        return {}

    def status(self, reader="page") -> Health:
        return Health(ok=self.serving, status="running" if self.serving else "stopped")


def _restore(home, monkeypatch, vid: str | None) -> tuple[dict, _Engine]:
    snap = _snapshot(home)
    monkeypatch.setattr(living, "snapshot_of", lambda _repo: snap)
    living.create("eden", BASE)
    vid = vid or living_versions.save("eden", "kept by hand")["id"]
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=False)
    eng, cat = _Engine(s), Catalog()
    cat.refresh_sizes_async = lambda: None
    app = create_app(settings=s, engine=eng, catalog=cat)
    client = TestClient(app, base_url="http://127.0.0.1")
    assert client.post(f"/api/living/copies/eden/versions/{vid}/restore").status_code == 200
    end = time.time() + 20
    while app.state.chore.get("state") == "running" and time.time() < end:
        time.sleep(0.05)
    return dict(app.state.chore), eng


def test_a_restore_of_a_version_that_is_not_there_serves_the_copy_again(home, monkeypatch):
    chore, eng = _restore(home, monkeypatch, "20260101-000000-abcd")
    assert chore["state"] == "failed"
    assert eng.calls == ["stop", "start living:eden"] and eng.owned


def test_a_restore_that_works_serves_the_copy_again(home, monkeypatch):
    chore, eng = _restore(home, monkeypatch, None)
    assert chore["state"] == "done"
    assert eng.calls == ["stop", "start living:eden"] and eng.owned
