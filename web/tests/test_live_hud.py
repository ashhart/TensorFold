"""Tests for live split-TTFT, 3-tier memory residency, and fail-closed exactness HUD parsing."""

import json

from tensorfold_web.engine_metrics import parse_health
from tensorfold_web.live_hud import normalize_quant_format, parse_live_hud

GIB = 1024**3


def _full_flat_payload():
    return {
        "model": "Qwen3-32B-TFQ",
        "quant_format": "TFQ4",
        "cache_restore_ms": 12.5,
        "prefill_compute_ms": 62.5,
        "queue_wait_ms": 25.0,
        "cached_tokens": 12000,
        "computed_tokens": 4000,
        "vram_bytes": 18 * GIB,
        "vram_budget_bytes": 24 * GIB,
        "ram_bytes": 32 * GIB,
        "ram_budget_bytes": 64 * GIB,
        "nvme_bytes": 48 * GIB,
        "nvme_budget_bytes": 128 * GIB,
        "exactness_sealed": True,
        "auto_tune_speedup_pct": 18.4,
        "decode_tok_s": 142.3,
        "spec_accept_ratio": 0.78,
    }


def _full_native_tier_hud():
    return {
        "schema_version": 1,
        "model": "DeepSeek-V4.1",
        "quant_format": "FP8",
        "ttft": {
            "queue_wait_ns": 5_000_000,
            "cache_restore_ns": 15_000_000,
            "prefill_compute_ns": 80_000_000,
            "first_decode_ns": 2_000_000,
            "cached_tokens": 16384,
            "computed_tokens": 4096,
            "cache_hit_pct": 80.0,
        },
        "residency": {
            "vram_used_bytes": 20 * GIB,
            "vram_cap_bytes": 24 * GIB,
            "ram_used_bytes": 40 * GIB,
            "ram_cap_bytes": 64 * GIB,
            "nvme_used_bytes": 12 * GIB,
            "nvme_cap_bytes": 256 * GIB,
            "vram_hits": 900,
            "ram_hits": 80,
            "nvme_hits": 20,
        },
        "decode": {"tok_s": 96.4, "spec_accept_ratio": 0.65},
        "exactness": {"status": "bit_exact_default", "sealed": True, "profile_prefix": None},
        "auto_tune": {"speedup_ratio": 1.15, "verified": True},
    }


def test_parse_live_hud_flat_and_nested_payloads():
    flat = parse_live_hud(_full_flat_payload())
    assert flat is not None
    assert flat["quant_format"] == "TFQ"
    assert flat["ttft"]["cache_restore_ms"] == 12.5
    assert flat["ttft"]["prefill_compute_ms"] == 62.5
    assert flat["ttft"]["queue_wait_ms"] == 25.0
    assert flat["ttft"]["total_ttft_ms"] == 100.0
    assert flat["ttft"]["cache_hit_pct"] == 75.0
    assert flat["residency"]["vram_headroom_bytes"] == 6 * GIB
    assert flat["residency"]["ram_headroom_bytes"] == 32 * GIB
    assert flat["residency"]["nvme_headroom_bytes"] == 80 * GIB
    assert flat["exactness"]["exactness_sealed"] is True
    assert flat["exactness"]["auto_tune_speedup_pct"] == 18.4
    assert flat["exactness"]["auto_tune_refused"] is False
    assert flat["decode_tok_s"] == 142.3

    nested = parse_live_hud({"tier_hud": _full_native_tier_hud()})
    assert nested is not None
    assert nested["ttft"]["cache_restore_ms"] == 15.0
    assert nested["ttft"]["prefill_compute_ms"] == 80.0
    assert nested["ttft"]["queue_wait_ms"] == 5.0
    assert nested["ttft"]["total_ttft_ms"] == 102.0
    assert nested["residency"]["vram_headroom_bytes"] == 4 * GIB
    assert nested["exactness"]["exactness_sealed"] is True
    assert round(nested["exactness"]["auto_tune_speedup_pct"], 1) == 15.0
    assert nested["decode_tok_s"] == 96.4
    json.dumps(nested, allow_nan=False)


def test_parse_live_hud_legacy_and_partial_fallbacks():
    for bare in (None, "bad", [], {}, {"status": "ok", "model": "Legacy-7B"}):
        assert parse_live_hud(bare) is None

    bare_health = parse_health({"status": "ok", "model": "Legacy-7B"})
    assert bare_health.ok is True
    assert bare_health.live_hud is None

    ttft_only = parse_live_hud({"cache_restore_ms": 2.0, "prefill_compute_ms": 8.0, "queue_wait_ms": 0.0})
    assert ttft_only is not None
    assert ttft_only["ttft"]["total_ttft_ms"] == 10.0
    assert ttft_only["residency"] is None
    assert ttft_only["exactness"] is None


def test_parse_live_hud_fail_closed_unsealed_auto_tune_refusal():
    refused_cases = [
        {**_full_flat_payload(), "exactness_sealed": False},
        {"cache_restore_ms": 5.0, "auto_tune_speedup_pct": 21.0},
        {**_full_flat_payload(), "exactness_sealed": "true"},
        {**_full_flat_payload(), "exactness_sealed": 1},
        {**_full_flat_payload(), "exactness": {"status": "opt_in_guarded", "profile_prefix": "DEADBEEF"}},
        {"exactness": {"status": "bit_exact_default"}, "auto_tune_speedup_pct": 14.0},
        {**_full_flat_payload(), "auto_tune": {"speedup_pct": 18.4, "verified": False}},
        {**_full_flat_payload(), "auto_tune": {"speedup_pct": 18.4, "verified": "false"}},
        {**_full_flat_payload(), "auto_tune": {"speedup_pct": 18.4, "verified": "true"}},
        {**_full_flat_payload(), "auto_tune": {"speedup_pct": 18.4, "verified": 0}},
        {**_full_flat_payload(), "auto_tune": {"speedup_pct": 18.4, "verified": 1}},
        {**_full_flat_payload(), "auto_tune": {"speedup_pct": 18.4, "verified": None}},
        {**_full_flat_payload(), "auto_tune": {"speedup_pct": 18.4, "verified": {}}},
        {**_full_flat_payload(), "verified": "false"},
        {**_full_flat_payload(), "verified": 0},
        {**_full_flat_payload(), "verified": None},
        {**_full_flat_payload(), "auto_tune_verified": "true"},
        {**_full_flat_payload(), "exactness": {"status": "failed", "sealed": True}},
        {**_full_flat_payload(), "exactness": {"status": "mismatch", "sealed": True}},
        {**_full_flat_payload(), "exactness": {"status": "error", "sealed": True}},
        {**_full_flat_payload(), "exactness": {"status": "invalid", "sealed": True}},
        {**_full_flat_payload(), "exactness": {"status": "drift", "sealed": True}},
        {**_full_flat_payload(), "exactness": {"status": "poisoned", "sealed": True}},
        {**_full_flat_payload(), "exactness": {"status": "rejected", "sealed": True}},
        {**_full_flat_payload(), "exactness": {"status": "unrecognized_state", "sealed": True}},
        {**_full_flat_payload(), "exactness": {"status": 123, "sealed": True}},
        {"exactness_sealed": True, "exactness": {"status": None}, "auto_tune": {"speedup_pct": 10, "verified": True}},
    ]
    for payload in refused_cases:
        parsed = parse_live_hud(payload)
        assert parsed is not None
        assert parsed["exactness"]["auto_tune_speedup_pct"] is None
        assert parsed["exactness"]["auto_tune_refused"] is True
        at = payload.get("auto_tune")
        has_bad_verified = (
            (isinstance(at, dict) and "verified" in at and at.get("verified") is not True)
            or ("verified" in payload and payload["verified"] is not True)
            or ("auto_tune_verified" in payload and payload["auto_tune_verified"] is not True)
        )
        if not has_bad_verified:
            assert parsed["exactness"]["exactness_sealed"] is False
        if isinstance(payload.get("exactness"), dict) and payload["exactness"].get("status") != "bit_exact_default":
            assert parsed["exactness"]["bit_exact"] is False


def test_parse_live_hud_derived_overflow_and_tfq_variant_normalization():
    overflow_payload = {
        "quant_format": "TFQ6",
        "cache_restore_ms": 1e308,
        "prefill_compute_ms": 1e308,
        "queue_wait_ms": 1e308,
        "first_decode_ms": 1e308,
        "exactness_sealed": True,
        "auto_tune": {"speedup_ratio": 1e308, "verified": True},
    }
    parsed = parse_live_hud(overflow_payload)
    assert parsed is not None
    assert parsed["quant_format"] == "TFQ"
    assert parsed["ttft"]["total_ttft_ms"] < float("inf")
    assert parsed["exactness"]["auto_tune_speedup_pct"] is None
    json.dumps(parsed, allow_nan=False)

    for variant in ("TFQ3", "TFQ4", "TFQ5", "TFQ6", "TFP6", "tfq4", "tfp6-mlx"):
        assert normalize_quant_format(variant) == "TFQ"
    assert normalize_quant_format("FP8") == "FP8"
    assert normalize_quant_format("BF16") == "BF16"
    assert normalize_quant_format("TFQ") == "TFQ"


def test_parse_live_hud_clamps_overflow_nan_inf_and_negatives():
    huge = 10**400
    hostile = {
        "cache_restore_ms": huge,
        "prefill_compute_ms": float("nan"),
        "queue_wait_ms": -12.5,
        "first_decode_ms": float("inf"),
        "vram_bytes": huge,
        "vram_budget_bytes": -5,
        "ram_bytes": 40 * GIB,
        "ram_budget_bytes": 32 * GIB,
        "nvme_bytes": float("nan"),
        "nvme_budget_bytes": huge,
        "exactness_sealed": True,
        "auto_tune_speedup_pct": float("inf"),
        "exactness": {"profile_prefix": "<script>alert(1)</script>"},
        "decode_tok_s": float("-inf"),
    }
    h = parse_health({"status": "ok", "model": "Stress-1B", "live_hud": hostile})
    assert h.ok is True
    assert h.live_hud is not None
    assert h.live_hud["ttft"]["cache_restore_ms"] == 0.0
    assert h.live_hud["ttft"]["prefill_compute_ms"] == 0.0
    assert h.live_hud["ttft"]["queue_wait_ms"] == 0.0
    assert h.live_hud["residency"]["vram_bytes"] == 0
    assert h.live_hud["residency"]["ram_headroom_bytes"] == 0
    assert h.live_hud["exactness"]["profile_prefix"] is None
    assert h.live_hud["exactness"]["auto_tune_speedup_pct"] is None
    assert h.live_hud["decode_tok_s"] == 0.0
    json.dumps(h.to_dict(), allow_nan=False)


def test_api_engine_exposes_normalized_live_hud(home, monkeypatch):
    from fastapi.testclient import TestClient

    from tensorfold_web import engine as engine_mod
    from tensorfold_web.server import create_app
    from tensorfold_web.settings import Settings

    payload = {
        "status": "ok",
        "model": "Qwen3-32B-TFQ",
        "live": {"decode_tokens_per_second": 142.3},
        "live_hud": _full_flat_payload(),
    }

    def _fake_status(self, _reader="page"):
        h = parse_health(payload)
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
    assert body["live_hud"]["ttft"]["total_ttft_ms"] == 100.0
    assert body["live_hud"]["residency"]["vram_headroom_bytes"] == 6 * GIB
    assert body["live_hud"]["exactness"]["exactness_sealed"] is True
    assert body["live_hud"]["exactness"]["auto_tune_speedup_pct"] == 18.4
