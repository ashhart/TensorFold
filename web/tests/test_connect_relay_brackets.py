import pytest
from fastapi.testclient import TestClient

from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

FORM = "relay must be TensorFold Web's own address, http(s)://name[:port]"


def _client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat), raise_server_exceptions=False)


@pytest.mark.parametrize("relay", ["http://[abc", "http://[::1", "https://[box.example]:8443", "http://[1:2]x:80"])
def test_a_relay_with_a_broken_bracketed_name_is_a_400(tmp_path, monkeypatch, relay):
    r = _client(tmp_path, monkeypatch).get("/api/connect", params={"where": "away", "relay": relay})
    assert r.status_code == 400 and r.json()["detail"] == FORM


def test_a_relay_with_an_ipv6_address_is_still_taken(tmp_path, monkeypatch):
    r = _client(tmp_path, monkeypatch).get("/api/connect", params={"where": "away", "relay": "http://[::1]:8090"})
    assert r.status_code == 200 and r.json()["where"] == "away"
