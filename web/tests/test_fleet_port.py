import json

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import fleet
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


def _client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat))


@pytest.mark.parametrize("bad", ["spark.local:8O90", "http://spark.local:abc", "https://mac:99999", "http://mac:0"])
def test_an_address_whose_port_is_not_a_port_is_refused(bad):
    with pytest.raises(ValueError, match="port"):
        fleet.normalize_url(bad)


@pytest.mark.parametrize(("given", "kept"), [("spark.local:8090", "http://spark.local:8090"),
                                             ("https://[fd7a::1]:443/", "https://[fd7a::1]:443"),
                                             ("http://mac", "http://mac")])
def test_good_ports_are_kept(given, kept):
    assert fleet.normalize_url(given) == kept


def test_the_check_answers_a_mistyped_port_with_a_reason_not_a_server_error(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    r = client.post("/api/fleet/test", json={"url": "spark.local:8O90"})
    assert r.status_code == 400 and "port" in r.json()["detail"]
    assert client.post("/api/fleet", json={"url": "spark.local:8O90"}).status_code == 400


def test_a_kept_machine_with_a_broken_port_does_not_hide_the_others(tmp_path, monkeypatch):
    (tmp_path / "fleet.json").write_text(json.dumps({"peers": [
        {"id": "p1", "name": "typo", "url": "http://spark.local:8O90", "token": None, "added": 0}]}))
    client = _client(tmp_path, monkeypatch)
    r = client.get("/api/fleet")
    assert r.status_code == 200
    machines = r.json()["machines"]
    assert machines[0]["self"] and machines[1]["id"] == "p1" and not machines[1]["reachable"]
    assert machines[1]["error"] == "not reachable: InvalidURL"
