import pytest
from fastapi.testclient import TestClient

from tensorfold_web import server_page
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app


def _client(tmp_path, monkeypatch):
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


@pytest.mark.parametrize("path", ["/%00", "/a%00b.js", "/models/%00", "/assets/x%00.css"])
def test_a_page_path_with_a_nul_byte_is_not_found_not_a_server_error(tmp_path, monkeypatch, path):
    r = _client(tmp_path, monkeypatch).get(path)
    assert r.status_code == 404 and r.json() == {"detail": "not found"}


def test_pages_and_assets_are_still_served(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch)
    assert client.get("/app.js").text == "run()"
    assert client.get("/models").text == "<html>app</html>"
    assert client.get("/missing.js").status_code == 404
