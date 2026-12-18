import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from fastapi.testclient import TestClient

from tensorfold_web import recipes
from tensorfold_web import settings as settings_mod
from tensorfold_web.catalog import Catalog
from tensorfold_web.engine import Engine
from tensorfold_web.server import create_app

NO_MODELS = {"object": "list", "data": None}


def _client(models) -> httpx.Client:
    def answer(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=models) if req.url.path == "/v1/models" else httpx.Response(404)
    return httpx.Client(transport=httpx.MockTransport(answer))


@pytest.mark.parametrize("models", [NO_MODELS, [], {"data": [{"object": "model"}, "m"]}])
def test_a_reply_without_model_rows_lists_nothing(models):
    c = recipes.Ctx(base="http://e", key="", model="m", docker_base="http://e")
    with _client(models) as client:
        assert recipes.run_check("models", c, client)["detail"] == "lists nothing"
        assert recipes.run_check("context", c, client)["skipped"] is True


@pytest.fixture
def engine_without_models():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_a):
            pass

        def do_GET(self):
            body = json.dumps({"status": "ok", "model": "m"} if self.path.startswith("/health") else NO_MODELS).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_connect_opens_for_an_engine_serving_no_model(engine_without_models, tmp_path, monkeypatch):
    assert recipes.served_window(recipes.Ctx(base=engine_without_models, key="", model="m",
                                             docker_base=engine_without_models)) is None
    monkeypatch.setattr(settings_mod, "config_dir", lambda: tmp_path)
    s = settings_mod.Settings(engine_url=engine_without_models, remote=True)
    cat = Catalog()
    cat.refresh_sizes_async = lambda: None
    r = TestClient(create_app(settings=s, engine=Engine(s), catalog=cat)).get("/api/connect")
    assert r.status_code == 200 and r.json()["window"] is None and r.json()["snippets"]
