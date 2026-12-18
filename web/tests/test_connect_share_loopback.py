from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tensorfold_web import recipes, server_connect, server_http, settings


@pytest.mark.parametrize(("engine_url", "share", "base"), [
    ("http://[::1]:8080", True, "http://box.local:8080"),
    ("http://127.0.0.1:8081", True, "http://box.local:8081"),
    ("http://localhost:8080", True, "http://box.local:8080"),
    ("http://[::1]:8080", False, "http://[::1]:8080"),
    ("http://spark.local:8080", True, "http://spark.local:8080"),
])
def test_a_shared_loopback_engine_is_given_by_this_machines_name(monkeypatch, engine_url, share, base):
    monkeypatch.setattr(server_http, "lan_hostname", lambda: "box.local")
    assert server_http.connect_ctx(engine_url, "m", share=share, api_key=None).base == base


def test_the_shared_recipes_of_an_ipv6_loopback_engine_reach_it_from_other_machines(monkeypatch):
    monkeypatch.setattr(recipes, "served_window", lambda _: 32768)
    monkeypatch.setattr(server_http, "lan_hostname", lambda: "box.local")
    monkeypatch.setattr(server_connect, "lan_hostname", lambda: "box.local")
    engine = SimpleNamespace(last_health=SimpleNamespace(status="running", model="fixture"),
                             key_in_use=lambda: "tf-key", key_pending_restart=lambda: False)
    app = FastAPI()
    server_connect.install(app, engine, settings.Settings(engine_url="http://[::1]:8080", share=True), None)
    with TestClient(app) as client:
        got = client.get("/api/connect").json()
    assert got["lan_url"] == "http://box.local:8080"
    snippets = {row["id"]: row["snippet"] for row in got["snippets"]}
    assert "http://box.local:8080/v1" in snippets["python"]
    assert not [rid for rid, text in snippets.items() if "[::1]" in text]
