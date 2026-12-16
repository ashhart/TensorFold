"""A /v1/models entry whose id is not text names no model: identify leaves it out instead of passing it on."""

from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from tensorfold_web import engines


def _respond(data: list) -> object:
    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"object": "list", "data": data})
        return httpx.Response(404, json={"detail": "not found"})
    return respond


def _identify(data: list) -> engines.Endpoint:
    client = httpx.Client(transport=httpx.MockTransport(_respond(data)))
    return engines.identify("http://box.example:8080/v1", client=client)


@pytest.mark.parametrize("bad", [7, 1.5, True, ["m"], {"name": "m"}])
def test_an_id_that_is_not_text_is_left_out(bad):
    ep = _identify([{"id": bad, "owned_by": "vllm"}, {"id": "m1", "owned_by": "vllm"}])
    assert ep.error is None and ep.models == ["m1"] and ep.engine == "vLLM"
    assert _identify([{"id": bad}]).models == []


def test_text_ids_are_kept_in_order_as_before():
    ep = _identify([{"id": "m1"}, {"id": ""}, {"id": None}, "m2", {"id": "m3"}])
    assert ep.error is None and ep.models == ["m1", "m3"]


def test_a_bench_run_on_an_engine_listing_a_numeric_id_is_a_400_naming_what_it_serves(home, monkeypatch):
    from tensorfold_web.server import create_app
    from tensorfold_web.settings import Settings

    def client(**_kw) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(_respond([{"id": 7, "owned_by": "vllm"},
                                                                     {"id": "small", "owned_by": "vllm"}])))

    monkeypatch.setattr(engines, "httpx", SimpleNamespace(Client=client, HTTPError=httpx.HTTPError))
    c = TestClient(create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token=None),
                   client=("127.0.0.1", 50000), base_url="http://127.0.0.1", raise_server_exceptions=False)
    target = {"url": "http://other.example:8000", "model": "big"}
    r = c.post("/api/bench/runs", json={"mode": "quick", "target": target})
    assert r.status_code == 400
    assert r.json()["detail"] == "http://other.example:8000 does not serve 'big'; it serves small"
    r = c.post("/api/bench/identify", json={"url": "http://other.example:8000"})
    assert r.status_code == 200 and r.json()["models"] == ["small"]
