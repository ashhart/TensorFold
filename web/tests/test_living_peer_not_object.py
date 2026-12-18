import json

import httpx
import pytest
from fastapi.testclient import TestClient

from tensorfold_web import fleet
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine, Health
from tensorfold_web.server import create_app


class ServingCopy(Engine):
    """A local engine serving the living copy eden, so /api/living/kl asks the peer."""

    def __init__(self, s):
        super().__init__(s)
        self.model = "living:eden"

    @property
    def owned(self):
        return True

    def status(self, reader="page"):
        return Health(ok=True, status="running")


def app_with_peer(tmp_path, monkeypatch, answers: dict[str, object]):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)

    def peer(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=json.dumps(answers[request.url.path]).encode(),
                              headers={"content-type": "application/json"})

    monkeypatch.setattr(fleet, "client", lambda: httpx.Client(transport=httpx.MockTransport(peer)))
    monkeypatch.setattr(fleet, "test", lambda url, token, **kw: {"ok": True, "checks": [], "machine": {}})
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=False)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    client = TestClient(create_app(settings=s, engine=ServingCopy(s), catalog=cat), raise_server_exceptions=False)
    peer_row = {"url": "http://peer.example:8090", "token": "t" * 32, "name": "peer"}
    pid = client.post("/api/fleet", json=peer_row).json()["id"]
    return client, pid


@pytest.mark.parametrize("living", [["x"], None, "copies", {"copies": ["x"]}, {"copies": {"a": 1}}, {"copies": 3}])
def test_peer_copies_that_are_not_a_list_of_objects_are_a_bad_answer(tmp_path, monkeypatch, living):
    client, pid = app_with_peer(tmp_path, monkeypatch, {"/api/living": living})
    r = client.get(f"/api/living/peer/{pid}")
    if living == {"copies": ["x"]}:                       # a list whose item is not a copy: the item is skipped
        assert r.status_code == 200 and r.json() == {"copies": []}
    else:
        assert r.status_code == 502 and "peer did not answer" in r.json()["detail"]


def test_peer_copies_are_listed_and_items_that_are_not_copies_skipped(tmp_path, monkeypatch):
    copies = [{"name": "eden", "base": "org/m", "bytes": 5, "taught": 2}, {"name": ""}, "x", {"name": "ivy"}]
    client, pid = app_with_peer(tmp_path, monkeypatch, {"/api/living": {"copies": copies}})
    assert client.get(f"/api/living/peer/{pid}").json() == {"copies": [
        {"name": "eden", "base": "org/m", "bytes": 5, "taught": 2},
        {"name": "ivy", "base": None, "bytes": 0, "taught": 0}]}


@pytest.mark.parametrize(("engine", "connect"), [
    (["x"], {}), (None, {}), ("running", {}),
    ({"status": "running", "model": "m"}, ["x"]), ({"status": "running", "model": "m"}, None),
])
def test_kl_against_a_peer_that_answers_no_object_is_a_bad_answer(tmp_path, monkeypatch, engine, connect):
    client, pid = app_with_peer(tmp_path, monkeypatch, {"/api/engine": engine, "/api/connect": connect})
    r = client.post("/api/living/kl", json={"peer": pid})
    assert r.status_code == 502 and "peer did not answer" in r.json()["detail"]


def test_kl_against_a_peer_serving_nothing_is_still_refused_as_before(tmp_path, monkeypatch):
    client, pid = app_with_peer(tmp_path, monkeypatch, {"/api/engine": {"status": "stopped"}, "/api/connect": {}})
    r = client.post("/api/living/kl", json={"peer": pid})
    assert r.status_code == 409 and "serves nothing now" in r.json()["detail"]
