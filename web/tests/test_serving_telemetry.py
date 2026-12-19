"""Tests for speculative acceptance, prefix-cache reuse, and per-phase queue telemetry."""

import json
import math

import httpx
import pytest

from tensorfold_web import engine as engine_mod
from tensorfold_web.engine_metrics import parse_health
from tensorfold_web.serving_telemetry import (
    MAX_QUEUE_COUNT,
    MAX_SAFE_COUNT,
    MAX_TOKENS_PER_ROUND,
    parse_prometheus_metrics,
    parse_serving_telemetry,
    streams_from_phase_queue,
)
from tensorfold_web.settings import Settings

FULL_METRICS_TEXT = (
    "# HELP tensorfold:requests_prefilling Requests actively prefilling.\n"
    "# TYPE tensorfold:requests_prefilling gauge\n"
    "tensorfold:requests_prefilling 2\n"
    "# HELP tensorfold:requests_decoding Requests actively decoding.\n"
    "# TYPE tensorfold:requests_decoding gauge\n"
    "tensorfold:requests_decoding 5\n"
    "tensorfold:requests_running 7\n"
    "tensorfold:requests_waiting 1\n"
    "tensorfold:generation_tokens_total 680\n"
    "tensorfold:decode_rounds_total 200\n"
    "tensorfold:mtp_drafted_total 600\n"
    "tensorfold:mtp_accepted_total 480\n"
    "tensorfold:prompt_tokens_total 16000\n"
    "tensorfold:prompt_tokens_cached_total 12000\n"
    "tensorfold:prompt_cache_states 4\n"
    "tensorfold:prompt_cache_bytes 536870912\n"
    "tensorfold:prompt_cache_budget_bytes 4294967296\n"
)


def test_parse_full_prometheus_metrics_text():
    parsed = parse_serving_telemetry(metrics_text=FULL_METRICS_TEXT)
    assert parsed is not None
    spec = parsed["speculative"]
    assert spec["tokens_per_round"] == pytest.approx(3.4)
    assert spec["accepted_per_round"] == pytest.approx(2.4)
    assert spec["acceptance_ratio"] == pytest.approx(0.8)
    assert spec["acceptance_pct"] == pytest.approx(80.0)
    assert spec["accepted_tokens"] == 480
    assert spec["drafted_tokens"] == 600
    assert spec["decode_rounds"] == 200
    assert spec["generated_tokens"] == 680

    cache = parsed["prefix_cache"]
    assert cache["hit_ratio"] == pytest.approx(0.75)
    assert cache["hit_pct"] == pytest.approx(75.0)
    assert cache["cached_tokens"] == 12000
    assert cache["prompt_tokens"] == 16000
    assert cache["computed_tokens"] == 4000
    assert cache["retained_states"] == 4
    assert cache["retained_bytes"] == 536870912
    assert cache["budget_bytes"] == 4294967296

    pq = parsed["phase_queue"]
    assert pq["requests_prefilling"] == 2
    assert pq["requests_decoding"] == 5
    assert pq["requests_waiting"] == 1
    assert pq["requests_running"] == 7
    assert pq["active_total"] == 7
    assert streams_from_phase_queue(parsed) == {"decoding": 5, "prefilling": 2, "paused": 0}
    json.dumps(parsed, allow_nan=False)


def test_parse_scheduler_tokens_and_unprefixed_prometheus_metrics():
    text = (
        'tensorfold:scheduler_tokens_total{mode="prefill_cache"} 9000\n'
        'tensorfold:scheduler_tokens_total{mode="prefill_compute"} 3000\n'
        "requests_prefilling 1\n"
        "requests_decoding 3\n"
        "mtp_accepted_total 150\n"
        "mtp_drafted_total 200\n"
        "decode_rounds_total 50\n"
    )
    parsed = parse_serving_telemetry(metrics_text=text)
    assert parsed is not None
    assert parsed["prefix_cache"]["hit_ratio"] == pytest.approx(0.75)
    assert parsed["prefix_cache"]["cached_tokens"] == 9000
    assert parsed["prefix_cache"]["computed_tokens"] == 3000
    assert parsed["prefix_cache"]["prompt_tokens"] == 12000
    assert parsed["speculative"]["tokens_per_round"] == pytest.approx(4.0)
    assert parsed["speculative"]["accepted_per_round"] == pytest.approx(3.0)
    assert parsed["speculative"]["acceptance_ratio"] == pytest.approx(0.75)
    assert parsed["phase_queue"]["requests_prefilling"] == 1
    assert parsed["phase_queue"]["requests_decoding"] == 3


def test_parse_status_and_nested_json_payloads():
    status_body = {
        "speculative": {"tokens_per_round": 2.75, "acceptance_rate": 0.625, "rounds": 80, "accepted": 140, "drafted": 224},
        "prefill_reuse": {"prefill_cache": 8192, "prefill_compute": 2048, "ratio": 0.8},
        "prompt_cache": {"states": 6, "bytes": 1024 * 1024, "budget_bytes": 8 * 1024 * 1024},
        "streams": {"filling": 3, "decoding": 4, "paused": 1},
        "requests_waiting": 2,
    }
    parsed = parse_serving_telemetry(status_body)
    assert parsed is not None
    assert parsed["speculative"]["tokens_per_round"] == pytest.approx(2.75)
    assert parsed["speculative"]["acceptance_ratio"] == pytest.approx(0.625)
    assert parsed["prefix_cache"]["hit_ratio"] == pytest.approx(0.8)
    assert parsed["prefix_cache"]["retained_states"] == 6
    assert parsed["phase_queue"]["requests_prefilling"] == 3
    assert parsed["phase_queue"]["requests_decoding"] == 4
    assert parsed["phase_queue"]["requests_paused"] == 1
    assert parsed["phase_queue"]["requests_waiting"] == 2
    assert parsed["phase_queue"]["active_total"] == 8

    lookup_only = parse_serving_telemetry({"prompt_cache": {"hits": 9, "misses": 3}})
    assert lookup_only is not None
    assert lookup_only["prefix_cache"]["hit_ratio"] == pytest.approx(0.75)


def test_zero_division_returns_none_fail_closed():
    zeros = {
        "generation_tokens_total": 0,
        "decode_rounds_total": 0,
        "mtp_drafted_total": 0,
        "mtp_accepted_total": 0,
        "prompt_tokens_total": 0,
        "prompt_tokens_cached_total": 0,
        "requests_prefilling": 0,
        "requests_decoding": 0,
        "requests_waiting": 0,
    }
    parsed = parse_serving_telemetry(zeros)
    assert parsed is not None
    assert parsed["speculative"]["tokens_per_round"] is None
    assert parsed["speculative"]["accepted_per_round"] is None
    assert parsed["speculative"]["acceptance_ratio"] is None
    assert parsed["speculative"]["acceptance_pct"] is None
    assert parsed["prefix_cache"]["hit_ratio"] is None
    assert parsed["prefix_cache"]["hit_pct"] is None
    assert parsed["phase_queue"]["requests_prefilling"] == 0
    assert parsed["phase_queue"]["requests_decoding"] == 0
    assert parsed["phase_queue"]["active_total"] == 0

    zero_lookups = parse_serving_telemetry({"prompt_cache": {"hits": 0, "misses": 0}})
    assert zero_lookups is not None
    assert zero_lookups["prefix_cache"]["hit_ratio"] is None

    zero_reuse = parse_serving_telemetry({"prefill_reuse": {"prefill_cache": 0, "prefill_compute": 0}})
    assert zero_reuse is not None
    assert zero_reuse["prefix_cache"]["hit_ratio"] is None


def test_missing_null_and_legacy_inputs_degrade_gracefully():
    for empty in (None, "", "bad", [], 42, {}, {"status": "ok", "model": "Legacy-7B"}):
        assert parse_serving_telemetry(empty) is None
    assert parse_prometheus_metrics(None) == {}
    assert parse_prometheus_metrics("") == {}

    partial = parse_serving_telemetry({"requests_prefilling": 2, "requests_decoding": None})
    assert partial is not None
    assert partial["speculative"] is None
    assert partial["prefix_cache"] is None
    assert partial["phase_queue"]["requests_prefilling"] == 2
    assert partial["phase_queue"]["requests_decoding"] is None
    assert partial["phase_queue"]["active_total"] is None


@pytest.mark.parametrize(
    "bad",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        -1,
        -0.01,
        10**400,
        MAX_SAFE_COUNT + 1,
        True,
        False,
        "12",
        {},
        [],
    ],
)
def test_nonfinite_negative_huge_and_wrong_type_fail_closed(bad):
    hostile = {
        "spec_tokens_per_round": bad,
        "spec_accept_ratio": bad,
        "prefix_cache_hit_ratio": bad,
        "requests_prefilling": bad,
        "requests_decoding": 4,
    }
    parsed = parse_serving_telemetry(hostile)
    assert parsed is not None
    assert parsed["speculative"]["tokens_per_round"] is None
    assert parsed["speculative"]["acceptance_ratio"] is None
    assert parsed["prefix_cache"]["hit_ratio"] is None
    assert parsed["phase_queue"]["requests_prefilling"] is None
    assert parsed["phase_queue"]["requests_decoding"] == 4
    json.dumps(parsed, allow_nan=False)


def test_out_of_range_and_inconsistent_ratios_fail_closed():
    weird = parse_serving_telemetry(
        {
            "spec_tokens_per_round": MAX_TOKENS_PER_ROUND + 0.1,
            "spec_accept_ratio": 1.05,
            "prefix_cache_hit_pct": 100.5,
            "requests_prefilling": MAX_QUEUE_COUNT + 1,
            "requests_decoding": 2.5,
        }
    )
    assert weird is not None
    assert weird["speculative"]["tokens_per_round"] is None
    assert weird["speculative"]["acceptance_ratio"] is None
    assert weird["prefix_cache"]["hit_ratio"] is None
    assert weird["phase_queue"]["requests_prefilling"] is None
    assert weird["phase_queue"]["requests_decoding"] is None

    skewed = parse_serving_telemetry(
        {
            "mtp_accepted_total": 500,
            "mtp_drafted_total": 400,
            "prompt_tokens_cached_total": 2000,
            "prompt_tokens_total": 1000,
            "generation_tokens_total": 50000,
            "decode_rounds_total": 1,
        }
    )
    assert skewed is not None
    assert skewed["speculative"]["acceptance_ratio"] is None
    assert skewed["speculative"]["tokens_per_round"] is None
    assert skewed["prefix_cache"]["hit_ratio"] is None
    assert skewed["prefix_cache"]["computed_tokens"] is None


def test_corrupted_prometheus_samples_fail_closed_without_hiding_valid_siblings():
    corrupt_metrics = (
        "tensorfold:requests_prefilling NaN\n"
        "tensorfold:requests_decoding 3\n"
        "tensorfold:requests_waiting -4\n"
        "tensorfold:mtp_drafted_total +Inf\n"
        "tensorfold:mtp_accepted_total 10\n"
        "tensorfold:prompt_tokens_total 1e308\n"
        "tensorfold:prompt_tokens_cached_total 500\n"
    )
    parsed = parse_serving_telemetry(
        raw={"streams": {"prefilling": 9, "decoding": 9}},
        metrics_text=corrupt_metrics,
    )
    assert parsed is not None
    assert parsed["phase_queue"]["requests_prefilling"] is None
    assert parsed["phase_queue"]["requests_decoding"] == 3
    assert parsed["phase_queue"]["requests_waiting"] is None
    assert parsed["speculative"]["acceptance_ratio"] is None
    assert parsed["prefix_cache"]["hit_ratio"] is None
    json.dumps(parsed, allow_nan=False)


def test_engine_health_and_api_engine_expose_serving_telemetry(home, monkeypatch):
    from fastapi.testclient import TestClient

    from tensorfold_web.server import create_app

    def respond(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok", "model": "Qwen3-32B-TFQ"})
        if request.url.path == "/metrics":
            return httpx.Response(200, text=FULL_METRICS_TEXT)
        return httpx.Response(404)

    eng = engine_mod.Engine(Settings(engine_url="http://127.0.0.1:18080", remote=True))
    eng._client.close()
    eng._client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        health = eng.health()
        assert health.ok is True
        assert health.streams == {"decoding": 5, "prefilling": 2, "paused": 0}
        assert health.serving_telemetry is not None
        assert health.serving_telemetry["speculative"]["tokens_per_round"] == pytest.approx(3.4)
        assert health.serving_telemetry["prefix_cache"]["hit_ratio"] == pytest.approx(0.75)
        assert health.serving_telemetry["phase_queue"]["requests_prefilling"] == 2
        assert health.serving_telemetry["phase_queue"]["requests_decoding"] == 5
        json.dumps(health.to_dict(), allow_nan=False)
    finally:
        eng._client.close()

    def keyed_respond(request):
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if request.url.path == "/metrics":
            return httpx.Response(200, text=FULL_METRICS_TEXT)
        return httpx.Response(404)

    keyed_eng = engine_mod.Engine(Settings(engine_url="http://127.0.0.1:18080", remote=True, api_key="test-token"))
    keyed_eng._client.close()
    keyed_eng._client = httpx.Client(transport=httpx.MockTransport(keyed_respond))
    try:
        kh = keyed_eng.health()
        assert kh.source == "metrics"
        assert kh.streams == {"decoding": 5, "prefilling": 2, "paused": 0}
        assert kh.serving_telemetry["speculative"]["tokens_per_round"] == pytest.approx(3.4)
    finally:
        keyed_eng._client.close()

    api_payload = {
        "status": "ok",
        "model": "Qwen3-32B-TFQ",
        "requests_prefilling": 2,
        "requests_decoding": 5,
        "requests_waiting": 1,
        "generation_tokens_total": 680,
        "decode_rounds_total": 200,
        "mtp_drafted_total": 600,
        "mtp_accepted_total": 480,
        "prompt_tokens_total": 16000,
        "prompt_tokens_cached_total": 12000,
    }

    def _fake_status(self, _reader="page"):
        h = parse_health(api_payload)
        h.generation = self.target()[0]
        return h

    monkeypatch.setattr(engine_mod.Engine, "status", _fake_status)
    client = TestClient(
        create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token=None),
        client=("127.0.0.1", 50000),
        base_url="http://127.0.0.1",
    )
    resp = client.get("/api/engine")
    assert resp.status_code == 200
    body = resp.json()
    assert body["serving_telemetry"]["speculative"]["tokens_per_round"] == pytest.approx(3.4)
    assert body["serving_telemetry"]["prefix_cache"]["hit_pct"] == pytest.approx(75.0)
    assert body["serving_telemetry"]["phase_queue"]["requests_prefilling"] == 2
    assert body["serving_telemetry"]["phase_queue"]["requests_decoding"] == 5


def test_prometheus_label_boundaries_empty_braces_multiseries_hex_and_neg_zero():
    spoofed = 'tensorfold:scheduler_tokens_total{decode_mode="prefill_cache"} 9000\n'
    assert parse_serving_telemetry(metrics_text=spoofed) is None

    multi = (
        'tensorfold:scheduler_tokens_total{decode_mode="prefill_cache",mode="prefill_compute"} 1000\n'
        'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_cache"} 1000\n'
        'tensorfold:scheduler_tokens_total{lane="1",mode="prefill_cache"} 2000\n'
        "tensorfold:requests_prefilling{} 5\n"
        "tensorfold:requests_decoding{ } 2\n"
    )
    parsed = parse_serving_telemetry(metrics_text=multi)
    assert parsed is not None
    assert parsed["prefix_cache"]["cached_tokens"] == 3000
    assert parsed["prefix_cache"]["computed_tokens"] == 1000
    assert parsed["prefix_cache"]["prompt_tokens"] == 4000
    assert parsed["prefix_cache"]["hit_ratio"] == pytest.approx(0.75)
    assert parsed["phase_queue"]["requests_prefilling"] == 5
    assert parsed["phase_queue"]["requests_decoding"] == 2

    poisoned_after = (
        'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_cache"} 1000\n'
        'tensorfold:scheduler_tokens_total{lane="1",mode="prefill_cache"} NaN\n'
        'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_compute"} 500\n'
    )
    p_after = parse_serving_telemetry(metrics_text=poisoned_after)
    assert p_after is not None
    assert p_after["prefix_cache"]["cached_tokens"] is None
    assert p_after["prefix_cache"]["hit_ratio"] is None

    poisoned_before = (
        'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_cache"} -5\n'
        'tensorfold:scheduler_tokens_total{lane="1",mode="prefill_cache"} 1000\n'
        'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_compute"} 500\n'
    )
    p_before = parse_serving_telemetry(metrics_text=poisoned_before)
    assert p_before is not None
    assert p_before["prefix_cache"]["cached_tokens"] is None
    assert p_before["prefix_cache"]["hit_ratio"] is None

    overflow = (
        f'tensorfold:scheduler_tokens_total{{lane="0",mode="prefill_cache"}} {MAX_SAFE_COUNT}\n'
        'tensorfold:scheduler_tokens_total{lane="1",mode="prefill_cache"} 1\n'
        'tensorfold:scheduler_tokens_total{lane="0",mode="prefill_compute"} 10\n'
    )
    p_ovf = parse_serving_telemetry(metrics_text=overflow)
    assert p_ovf is not None
    assert p_ovf["prefix_cache"]["cached_tokens"] is None
    assert p_ovf["prefix_cache"]["hit_ratio"] is None

    non_decimal = (
        "tensorfold:requests_prefilling 0x10\n"
        "tensorfold:requests_decoding 0b101\n"
        "tensorfold:requests_waiting 1_000\n"
    )
    p_hex = parse_serving_telemetry(metrics_text=non_decimal)
    assert p_hex is not None
    assert p_hex["phase_queue"]["requests_prefilling"] is None
    assert p_hex["phase_queue"]["requests_decoding"] is None
    assert p_hex["phase_queue"]["requests_waiting"] is None

    neg_zero = parse_serving_telemetry(
        {"spec_tokens_per_round": float("-0.0"), "spec_accept_ratio": float("-0.0")}
    )
    assert neg_zero is not None
    assert math.copysign(1.0, neg_zero["speculative"]["tokens_per_round"]) == 1.0
    assert math.copysign(1.0, neg_zero["speculative"]["acceptance_ratio"]) == 1.0
    assert "-0.0" not in json.dumps(neg_zero, allow_nan=False)


def test_engine_health_to_dict_keeps_fail_closed_nulls_with_stale_streams():
    corrupt_metrics = (
        "tensorfold:requests_prefilling NaN\n"
        "tensorfold:requests_decoding 3\n"
        "tensorfold:mtp_accepted_total 500\n"
        "tensorfold:mtp_drafted_total 400\n"
    )

    def respond(request):
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={"status": "ok", "model": "Qwen3-32B", "streams": {"prefilling": 9, "decoding": 9}},
            )
        if request.url.path == "/metrics":
            return httpx.Response(200, text=corrupt_metrics)
        return httpx.Response(404)

    eng = engine_mod.Engine(Settings(engine_url="http://127.0.0.1:18080", remote=True))
    eng._client.close()
    eng._client = httpx.Client(transport=httpx.MockTransport(respond))
    try:
        shown = eng.health().to_dict()
        assert shown["streams"] == {"decoding": 9, "prefilling": 9, "paused": 0}
        assert shown["draft_acceptance"] == 1.0
        st = shown["serving_telemetry"]
        assert st["phase_queue"]["requests_prefilling"] is None
        assert st["phase_queue"]["requests_decoding"] == 3
        assert st["speculative"]["acceptance_ratio"] is None
        assert st["speculative"]["accepted_tokens"] == 500
        assert st["speculative"]["drafted_tokens"] == 400
    finally:
        eng._client.close()
