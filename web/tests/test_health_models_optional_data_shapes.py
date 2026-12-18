import httpx
import pytest

from tensorfold_web.engine import Engine
from tensorfold_web.engine_metrics import Health, apply_models_body
from tensorfold_web.settings import Settings


@pytest.mark.parametrize("data", [None, 7, True, "model", {"id": "model"}, False])
def test_non_list_models_data_leaves_discovery_unavailable(data):
    health = Health(ok=True, status="running")
    apply_models_body(health, {"data": data})
    assert health.ok and health.model is None and health.model_ids == [] and health.capabilities is None


@pytest.mark.parametrize("bad_id", [7, True, {"name": "model"}, ["model"]])
def test_non_text_model_ids_are_skipped_without_hiding_valid_models(bad_id):
    health = Health(ok=True, status="running")
    apply_models_body(health, {"data": [{"id": bad_id}, {"id": ""}, {"id": "model", "capabilities": {"tools": True}}]})
    assert health.model == "model" and health.model_ids == ["model"]
    assert health.capabilities == {"tools": True}


def test_discovery_does_not_replace_the_health_models_active_id():
    health = Health(ok=True, status="running", model="active")
    apply_models_body(health, {"data": [{"id": "other"}, {"id": "active", "capabilities": {"tools": True}}]})
    assert health.model == "active" and health.capabilities == {"tools": True}


def test_health_poll_keeps_an_explicit_empty_list_when_discovery_is_unavailable():
    def respond(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": None})
        return httpx.Response(404)

    target = Engine(Settings(engine_url="http://localhost", remote=True))
    target._client.close()
    target._client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        got = target.health()
        assert got.ok and got.status == "running" and got.error is None
        assert got.model_ids == []
    finally:
        target._client.close()
