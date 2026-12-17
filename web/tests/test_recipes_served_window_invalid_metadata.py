import json

import httpx
import pytest

from tensorfold_web import recipes

CTX = recipes.Ctx(base="http://engine.example:8080", key="local", model="m")


def client_for(monkeypatch, models, tokenize):
    seen = []

    def answer(request):
        seen.append(request.url.path)
        body = models if request.url.path == "/v1/models" else tokenize
        return httpx.Response(200, content=json.dumps(body).encode())

    client = httpx.Client(transport=httpx.MockTransport(answer))
    monkeypatch.setattr(recipes.httpx, "Client", lambda **kwargs: client)
    return seen


@pytest.mark.parametrize("body", [None, [], "not an object", 42, True])
def test_non_object_tokenize_reply_leaves_window_unknown(monkeypatch, body):
    seen = client_for(monkeypatch, {"data": [{"id": "m"}]}, body)
    assert recipes.served_window(CTX) is None
    assert seen == ["/v1/models", "/tokenize"]


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan"), [], [8192], {"n": 8192},
                                 True, -1, 8192.5, "not a number"])
@pytest.mark.parametrize("where", ["models", "tokenize"])
def test_invalid_window_metadata_leaves_window_unknown(monkeypatch, value, where):
    row = {"id": "m", **({"context_length": value} if where == "models" else {})}
    client_for(monkeypatch, {"data": [row]}, {"max_model_len": value})
    assert recipes.served_window(CTX) is None


@pytest.mark.parametrize("value", [8192, "8192", 8192.0])
@pytest.mark.parametrize("where", ["models", "tokenize"])
def test_valid_integral_window_metadata_remains_available(monkeypatch, value, where):
    row = {"id": "m", **({"context_length": value} if where == "models" else {})}
    seen = client_for(monkeypatch, {"data": [row]}, {"max_model_len": value})
    assert recipes.served_window(CTX) == 8192
    assert seen == (["/v1/models"] if where == "models" else ["/v1/models", "/tokenize"])


def test_absent_window_is_still_unknown(monkeypatch):
    client_for(monkeypatch, {"data": [{"id": "m"}]}, {})
    assert recipes.served_window(CTX) is None
