"""The engine log route gives the last ``lines`` lines: none for 0, and a negative count is refused."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


def _client(tmp_path, monkeypatch, log: list[str]) -> TestClient:
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    eng, cat = Engine(s), Catalog()
    eng.log.extend(log)
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=eng, catalog=cat))


def test_the_last_lines_of_the_log(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, ["one", "two", "three"])
    assert client.get("/api/engine/logs", params={"lines": 2}).json() == {"lines": ["two", "three"]}
    assert client.get("/api/engine/logs", params={"lines": 9}).json() == {"lines": ["one", "two", "three"]}
    assert client.get("/api/engine/logs").json() == {"lines": ["one", "two", "three"]}


def test_zero_lines_is_none_of_the_log(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, ["one", "two", "three"])
    assert client.get("/api/engine/logs", params={"lines": 0}).json() == {"lines": []}


def test_a_negative_count_is_refused_not_read_from_the_front(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, ["one", "two", "three"])
    assert client.get("/api/engine/logs", params={"lines": -2}).status_code == 422
