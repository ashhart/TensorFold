"""A start that does not happen leaves the saved settings as they were, even after a living copy's key was saved."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient
from living_fixtures import _snapshot

from tensorfold_web import living
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine, Health
from tensorfold_web.server import create_app

BASE = "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit"
TAKEN = "a server already answers at http://127.0.0.1:8080; stop it or change the address"


class _Taken(Engine):
    def start(self, model, **kw) -> dict:
        raise RuntimeError(TAKEN)

    def health(self, *a, **kw) -> Health:
        return Health(ok=False, status="unreachable")


def _start(home, monkeypatch, body: dict) -> tuple[int, settings_mod.Settings, dict]:
    snap = _snapshot(home)
    monkeypatch.setattr(living, "snapshot_of", lambda _repo: snap)
    monkeypatch.setattr(living, "teachable_here", lambda binary: None)   # a machine whose engine learns
    living.create("eden", BASE)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:8080", remote=False, model="Org/Before", context=4096)
    settings_mod.save(s)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    client = TestClient(create_app(settings=s, engine=_Taken(s), catalog=cat), base_url="http://127.0.0.1")
    r = client.post("/api/engine/start", json=body)
    assert r.json()["detail"] == TAKEN
    return r.status_code, s, json.loads(settings_mod.path().read_text())


def test_a_living_copy_that_does_not_start_saves_none_of_the_start(home, monkeypatch):
    status, s, disk = _start(home, monkeypatch, {"model": "living:eden", "context": 8192})
    assert status == 409 and (s.model, s.context) == ("Org/Before", 4096)
    assert (disk["model"], disk["context"]) == ("Org/Before", 4096)
    assert disk["api_key"] and disk["api_key"] == s.api_key          # the key made for learning is kept


def test_a_model_that_does_not_start_saves_none_of_the_start(home, monkeypatch):
    status, _s, disk = _start(home, monkeypatch, {"model": "Org/Other", "context": 8192})
    assert status == 409 and (disk["model"], disk["context"]) == ("Org/Before", 4096)
