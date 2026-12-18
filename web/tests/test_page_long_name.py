"""A page path with a name too long for the file system is a missing asset or an app route, not a server error."""

import pytest
from fastapi.testclient import TestClient

from tensorfold_web import server_page
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

LONG = "a" * 300


def _client(tmp_path, monkeypatch) -> TestClient:
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    page = tmp_path / "ui"
    page.mkdir()
    (page / "index.html").write_text("<html>app</html>")
    (page / "app.js").write_text("run()")
    monkeypatch.setattr(server_page, "UI_DIST", page.resolve())
    s = settings_mod.Settings(engine_url="http://127.0.0.1:9")
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    return TestClient(create_app(settings=s, engine=Engine(s), catalog=cat), raise_server_exceptions=False)


@pytest.mark.parametrize("path", [f"/{LONG}.js", f"/assets/{LONG}.css", f"/{LONG}/app.js"])
def test_an_asset_with_a_name_too_long_is_not_found(tmp_path, monkeypatch, path):
    r = _client(tmp_path, monkeypatch).get(path)
    assert r.status_code == 404 and r.json() == {"detail": "not found"}


@pytest.mark.parametrize("path", [f"/{LONG}", f"/conversations/{LONG}"])
def test_an_app_route_with_a_name_too_long_is_the_page(tmp_path, monkeypatch, path):
    r = _client(tmp_path, monkeypatch).get(path)
    assert r.status_code == 200 and r.text == "<html>app</html>"


def test_short_names_are_still_served(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert client.get("/app.js").text == "run()"
    assert client.get("/models").text == "<html>app</html>"
    assert client.get("/missing.js").status_code == 404
