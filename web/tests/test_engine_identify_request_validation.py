import json

import httpx
import pytest

from tensorfold_web import engines


@pytest.mark.parametrize("url", [None, 42, [], "http://[broken", "https://engine.example:wrong", "https://\ud800/",
                                 "engine.example", "ftp://engine.example", "https:///v1", "https://a b.example",
                                 "https://engine.example\n/v1", "https://user:pass@example.com"])
def test_invalid_engine_addresses_return_errors_without_sending_a_request(url):
    requests = []
    with httpx.Client(transport=httpx.MockTransport(lambda r: requests.append(r) or httpx.Response(200, json={}))) as client:
        result = engines.identify(url, client=client)
        assert result.error and not client.is_closed
    assert requests == []


@pytest.mark.parametrize("key", [True, 42, [], "value\r\nnext", "value\x00", "val\u00e9"])
def test_invalid_header_values_return_errors_without_sending_a_request(key):
    requests = []
    with httpx.Client(transport=httpx.MockTransport(lambda r: requests.append(r) or httpx.Response(200, json={}))) as client:
        assert engines.identify("https://engine.example", key=key, client=client).error
    assert requests == []


@pytest.mark.parametrize("depth", [128, 129, 2048])
@pytest.mark.parametrize("route", ["models", "version"])
def test_identification_json_remains_bounded_before_decoding(depth, route, monkeypatch):
    fields = '"data":[{"id":"sample","owned_by":"vllm"}]' if route == "models" else '"version":"1.2"'
    raw = "{" + fields + ',"future":' + "[" * (depth - 1) + "0" + "]" * (depth - 1) + "}"
    loads = json.loads
    decoded = []
    def tracked(text, *args, **kwargs):
        decoded.append(text)
        return loads(text, *args, **kwargs)
    monkeypatch.setattr(engines.json, "loads", tracked)
    def respond(request):
        if route == "models" or request.url.path == "/version":
            return httpx.Response(200, text=raw)
        return httpx.Response(200, text='{"data":[{"id":"sample","owned_by":"vllm"}]}')
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = engines.identify("https://engine.example", client=client)
    if route == "models":
        assert bool(result.error) == (depth > 128)
    else:
        assert result.models == ["sample"] and result.version == ("1.2" if depth == 128 else None)
    assert (raw in decoded) == (depth == 128)


@pytest.mark.parametrize("url", ["https://engine.example/proxy/v1", "http://127.0.0.1:8080/v1"])
def test_valid_prefixed_addresses_and_quoted_metadata_keep_working(url):
    requests = []
    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"data": [{"id": "sample", "owned_by": "tensorfold"}], "note": '[{\\"' * 1000})
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = engines.identify(url, key="example", client=client)
    assert result.error is None and result.engine == "TensorFold" and result.models == ["sample"]
    assert str(requests[0].url) == url + "/models" and requests[0].headers["Authorization"] == "Bearer example"
