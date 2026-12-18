"""A conversation with a number JSON cannot carry (1e400, NaN) is refused, not stored where no page can open it."""

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

JSON = {"content-type": "application/json"}
USER = '{"role": "user", "content": "hi"}'


def _client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9")
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat), base_url="http://127.0.0.1",
                      raise_server_exceptions=False)


@pytest.mark.parametrize("number", ["1e400", "-1e400", "Infinity", "NaN"])
def test_a_new_conversation_with_a_number_json_cannot_carry_is_refused(tmp_path, monkeypatch, number):
    client = _client(tmp_path, monkeypatch)
    reply = f'{{"role": "assistant", "content": "yo", "stats": {{"tps": {number}, "tokens": 3}}}}'
    r = client.post("/api/conversations", content=f'{{"messages": [{USER}, {reply}]}}', headers=JSON)
    assert r.status_code == 400 and r.json() == {"detail": "numbers in a conversation must be finite"}
    assert client.get("/api/conversations").json()["conversations"] == []


@pytest.mark.parametrize("number", ["1e400", "NaN"])
def test_a_save_with_such_a_number_leaves_the_conversation_readable(tmp_path, monkeypatch, number):
    client = _client(tmp_path, monkeypatch)
    cid = client.post("/api/conversations", json={"messages": [{"role": "user", "content": "hi"}]}).json()["id"]
    r = client.put(f"/api/conversations/{cid}", content=f'{{"rev": 1, "settings": {{"x": {number}}}}}', headers=JSON)
    assert r.status_code == 400
    doc = client.get(f"/api/conversations/{cid}")
    assert doc.status_code == 200 and doc.json()["settings"] == {} and doc.json()["rev"] == 1
    assert client.get(f"/api/conversations/{cid}/export").status_code == 200


def test_finite_numbers_are_still_kept(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    reply = {"role": "assistant", "content": "yo", "stats": {"tps": 160.2, "tokens": 3}}
    cid = client.post("/api/conversations", json={"messages": [{"role": "user", "content": "hi"}, reply]}).json()["id"]
    assert client.get(f"/api/conversations/{cid}").json()["messages"][1]["stats"]["tps"] == 160.2
