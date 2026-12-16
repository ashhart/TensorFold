"""Checks are saved for a living copy that exists, never kept for a name that a copy may take later."""

from fastapi.testclient import TestClient
from living_fixtures import _snapshot

from tensorfold_web import living
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

BASE = "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit"
QUESTIONS = {"questions": [{"q": "Who is the ghost?"}], "unrelated": ["What is 2 + 2?"]}


def _client() -> TestClient:
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=False)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat))


def test_checks_for_a_copy_that_does_not_exist_are_refused_and_leave_nothing(home, monkeypatch):
    c = _client()
    r = c.put("/api/living/copies/ghost/checks", json=QUESTIONS)
    assert r.status_code == 404 and r.json()["detail"] == "no living copy named ghost"
    assert not (living.root() / ".studio" / "ghost").exists()

    snap = _snapshot(home)
    monkeypatch.setattr(living, "snapshot_of", lambda _repo: snap)
    living.create("ghost", BASE)
    assert c.get("/api/living/copies/ghost/checks").json()["set"]["own"] == []   # a new copy starts with none


def test_checks_for_a_copy_that_exists_are_still_saved(home, monkeypatch):
    snap = _snapshot(home)
    monkeypatch.setattr(living, "snapshot_of", lambda _repo: snap)
    living.create("eden", BASE)
    c = _client()
    r = c.put("/api/living/copies/eden/checks", json=QUESTIONS)
    own = [{"q": "Who is the ghost?", "kind": "own"}]
    assert r.status_code == 200 and r.json()["own"] == own
    assert c.get("/api/living/copies/eden/checks").json()["set"]["own"] == own
    assert c.put("/api/living/copies/eden/checks", json={"questions": "no"}).status_code == 400


def test_a_name_that_is_not_a_copy_name_is_still_a_400(home):
    assert _client().put("/api/living/copies/.hidden/checks", json=QUESTIONS).status_code == 400
