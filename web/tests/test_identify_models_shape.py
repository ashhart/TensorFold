"""A /v1/models answer whose data is not a list is not OpenAI-compatible: identify says so instead of raising."""

import httpx
import pytest

from tensorfold_web import engines

NOT_COMPATIBLE = "/v1/models is not OpenAI-compatible"


def _identify(body: object) -> engines.Endpoint:
    client = httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json=body)))
    return engines.identify("http://box.example:8080/v1", client=client)


@pytest.mark.parametrize("data", [5, True, "m", 1.5, {"id": "m"}])
def test_a_models_list_that_is_not_a_list_is_not_openai_compatible(data):
    ep = _identify({"object": "list", "data": data})
    assert ep.error == NOT_COMPATIBLE and ep.models == [] and ep.engine is None


@pytest.mark.parametrize("data", ["", 0, 0.0, False, {}])
def test_a_falsey_models_list_that_is_not_a_list_is_not_openai_compatible(data):
    ep = _identify({"object": "list", "data": data})
    assert ep.error == NOT_COMPATIBLE and ep.models == [] and ep.engine is None


@pytest.mark.parametrize("body", [[], "list", 0])
def test_a_models_answer_that_is_not_an_object_is_not_openai_compatible(body):
    assert _identify(body).error == NOT_COMPATIBLE


@pytest.mark.parametrize("body", [{"object": "list", "data": []}, {"object": "list"}, {"object": "list", "data": None}])
def test_an_empty_absent_or_null_models_list_still_names_the_server(body):
    ep = _identify(body)
    assert ep.error is None and ep.models == [] and ep.engine == "OpenAI-compatible"


def test_a_models_list_still_names_its_models():
    ep = _identify({"object": "list", "data": [{"id": "m1", "owned_by": "x"}, {"id": ""}, "m2", {"id": "m3"}]})
    assert ep.error is None and ep.models == ["m1", "m3"] and ep.engine == "OpenAI-compatible"
