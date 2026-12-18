import json

import httpx
import pytest

from tensorfold_web import bench_sampling


def _memory(health=b"{}", metrics="", models=b"{}"):
    def respond(request):
        content = {"/health": health, "/metrics": metrics.encode(), "/api/ps": models}[request.url.path]
        return httpx.Response(200, content=content)

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        return bench_sampling.engine_memory(client, "http://127.0.0.1:9", {})


@pytest.mark.parametrize("value", [True, False, -1, 0, 0.5, "16", [], {}, float("nan"),
                                  float("inf"), -float("inf"), 10 ** 400, None])
def test_bad_health_reading_uses_next_valid_field(value):
    health = json.dumps({"memory": {"peak": value, "active": 4096}}).encode()
    assert _memory(health) == 4096


@pytest.mark.parametrize("text", ["[]", "[1]", "true", "7", '"text"', "{broken", '{"memory":[1]}'])
def test_bad_health_schema_keeps_metrics_fallback(text):
    assert _memory(text.encode(), "tensorfold:process_footprint_bytes 8192\n") == 8192


@pytest.mark.parametrize("value", [True, False, -1, 0, "16", None, float("inf"), 10 ** 400])
def test_bad_model_size_is_not_added(value):
    models = json.dumps({"models": [{"size": value}, {"size": 4096}, None, 3, []]}).encode()
    assert _memory(models=models) == 4096


@pytest.mark.parametrize("value", ["-1", "0", "NaN", "+Inf", "1e999"])
def test_bad_metric_keeps_model_fallback(value):
    assert _memory(metrics=f"tensorfold:process_footprint_bytes {value}\n",
                   models=b'{"models":[{"size":4096}]}') == 4096


@pytest.mark.parametrize("endpoint", ["health", "models"])
@pytest.mark.parametrize("depth", [128, 129, 2048])
def test_memory_json_depth_is_checked_before_decode(monkeypatch, endpoint, depth):
    prefix = '"memory":{"peak":4096},' if endpoint == "health" else '"models":[{"size":4096}],'
    text = '{' + prefix + '"extension":' + '[' * (depth - 1) + '0' + ']' * (depth - 1) + '}'
    loads = json.loads
    seen = []

    def decode(raw, *args, **kwargs):
        if "extension" in str(raw):
            assert depth <= 128, "overdeep memory response reached decoder"
            seen.append(raw)
        return loads(raw, *args, **kwargs)

    monkeypatch.setattr(bench_sampling.json, "loads", decode)
    result = _memory(**{endpoint: text.encode()})
    assert result == (4096 if depth <= 128 else None)
    assert len(seen) == (1 if depth <= 128 else 0)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-32"])
def test_memory_json_quoted_delimiters_and_encodings(encoding):
    text = json.dumps({"memory": {"peak": 4096.9}, "extension": '[]{}\\\"' * 256})
    assert _memory(health=text.encode(encoding)) == 4096
