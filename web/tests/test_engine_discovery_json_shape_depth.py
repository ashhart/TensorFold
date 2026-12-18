import json

import httpx
import pytest

from tensorfold_web import engines

BASE = "http://engine.example"


def _identify(content, extras=None):
    def handler(request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, content=content)
        value = (extras or {}).get(request.url.path)
        return httpx.Response(200, content=value) if value is not None else httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return engines.identify(BASE, client=client)


@pytest.mark.parametrize("data", [True, 7, "models", {}, {"id": "one"}])
def test_invalid_model_containers_report_a_discovery_error(data):
    endpoint = _identify(json.dumps({"data": data}).encode())
    assert endpoint.error == "/v1/models is not OpenAI-compatible"
    assert endpoint.engine is None and endpoint.models == []


def test_invalid_model_ids_are_filtered_without_losing_valid_models():
    data = [None, True, {"id": 7}, {"id": ["bad"]}, {"id": ""},
            {"id": "valid", "owned_by": "vllm"}]
    endpoint = _identify(json.dumps({"data": data}).encode(), {"/version": b'{"version": "1.0"}'})
    assert endpoint.error is None and endpoint.models == ["valid"]
    assert endpoint.engine == "vLLM" and endpoint.version == "1.0"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
@pytest.mark.parametrize("extra", [0, 1, 1000])
def test_model_response_depth_is_checked_before_decoding(monkeypatch, encoding, extra):
    text = '{"data": [{"id": "valid", "owned_by": "tensorfold"}], "ignored": '
    text += '[' * (127 + extra) + json.dumps('\\"[{}]' * 200) + ']' * (127 + extra) + '}'
    decode = engines.json.loads
    calls = []

    def tracked(value):
        calls.append(value)
        return decode(value)

    monkeypatch.setattr(engines.json, "loads", tracked)
    endpoint = _identify(text.encode(encoding))
    assert (endpoint.error is None) == (extra == 0)
    assert len(calls) == (1 if extra == 0 else 0)
    if extra == 0:
        assert endpoint.models == ["valid"] and endpoint.engine == "TensorFold"


@pytest.mark.parametrize("path,expected", [("/api/version", "Ollama"), ("/props", "llama.cpp"),
                                           ("/get_server_info", "SGLang"), ("/version", "vLLM")])
@pytest.mark.parametrize("extra", [0, 1, 1000])
def test_optional_probe_depth_does_not_abort_discovery(path, expected, extra):
    text = '{"version": "1.0", "build_info": "test", "ignored": '
    text += '[' * (127 + extra) + '0' + ']' * (127 + extra) + '}'
    endpoint = _identify(b'{"data": [{"id": "valid"}]}', {path: text.encode()})
    assert endpoint.error is None and endpoint.models == ["valid"]
    assert endpoint.engine == (expected if extra == 0 else "OpenAI-compatible")


@pytest.mark.parametrize("content", [b"{", b"\xff", b"[]", b"null"])
def test_invalid_model_response_controls(content):
    assert _identify(content).error == "/v1/models is not OpenAI-compatible"
