"""Opening another TensorFold Web whose link answer is not an object with a code is a 502 that says so, not a 500."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from tensorfold_web import fleet
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


def _open(tmp_path, monkeypatch, link: httpx.Response):
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)

    def peer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/access/link":
            return link
        return httpx.Response(404)
    monkeypatch.setattr(fleet, "client", lambda: httpx.Client(transport=httpx.MockTransport(peer)))
    monkeypatch.setattr(fleet, "test", lambda url, token, **kw: {"ok": True, "checks": [], "machine": {}})
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9", remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    client = TestClient(create_app(settings=s, engine=Engine(s), catalog=cat), raise_server_exceptions=False)
    pid = client.post("/api/fleet", json={"url": "peer.example", "token": "t" * 32, "name": "peer"}).json()["id"]
    return client.post(f"/api/fleet/{pid}/open")


@pytest.mark.parametrize("body", [b'["not", "an object"]', b"null", b'"code"', b'{"code": null}', b'{"code": 7}',
                                  b'{"code": ""}', b"{}"])
def test_a_link_answer_without_a_code_is_a_502(tmp_path, monkeypatch, body):
    r = _open(tmp_path, monkeypatch, httpx.Response(200, content=body, headers={"content-type": "application/json"}))
    assert r.status_code == 502 and r.json()["detail"] == "peer did not make a link: its answer holds no one-time code"


def test_a_link_answer_with_a_code_opens_signed_in(tmp_path, monkeypatch):
    r = _open(tmp_path, monkeypatch, httpx.Response(200, json={"code": "abc123"}))
    assert r.status_code == 200 and r.json() == {"url": "http://peer.example/?code=abc123", "signed_in": True}


def test_a_link_answer_that_is_not_json_is_still_a_502(tmp_path, monkeypatch):
    r = _open(tmp_path, monkeypatch, httpx.Response(200, text="<html>"))
    assert r.status_code == 502 and r.json()["detail"].startswith("peer did not make a link")
