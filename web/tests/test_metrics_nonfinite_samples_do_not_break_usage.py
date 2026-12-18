import json

import httpx
import pytest

from tensorfold_web import engine, engine_metrics, settings


@pytest.mark.parametrize("value", ["NaN", "+Inf", "-Inf", "1e400"])
@pytest.mark.parametrize("name", ["generation_tokens_total", "prompt_tokens_cached_total", "process_footprint_bytes"])
def test_nonfinite_samples_are_unavailable_while_finite_samples_survive(name, value):
    text = f"tensorfold:{name} {value}\ntensorfold:requests_running 2\n"
    assert engine_metrics.parse_metrics(text) == {"requests_running": 2.0}


def test_unavailable_memory_does_not_hide_valid_usage_or_break_json():
    def respond(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model": "model"})
        if request.url.path == "/metrics":
            return httpx.Response(200, text="tensorfold:process_footprint_bytes NaN\n"
                                  "tensorfold:generation_tokens_total 9\ntensorfold:prompt_tokens_total 13\n")
        return httpx.Response(404)

    target = engine.Engine(settings.Settings(engine_url="http://example.com", remote=True))
    target._client.close()
    target._client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        health = target.health()
        assert health.totals == {"completion": 9, "prompt": 13, "cached": 0, "requests": 0}
        assert health.memory is None
        json.dumps(health.to_dict(), allow_nan=False)
    finally:
        target._client.close()
