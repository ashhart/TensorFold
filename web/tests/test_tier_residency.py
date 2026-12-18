"""Tests for tiered expert residency status parsing, overflow safety, and fit cards."""

import json

from tensorfold_web.engine_metrics import parse_health
from tensorfold_web.tier_residency import build_fit_headline, format_context, parse_tier_residency


def _sample_payload():
    return {
        "schema": 1,
        "active": True,
        "model": "DeepSeek-V4.1-TFQ",
        "context_tokens": 131072,
        "tiers": {
            "vram_hot_pct": 28,
            "ram_warm_pct": 52,
            "ssd_cold_pct": 20,
            "vram_hot_experts": 72,
            "ram_warm_experts": 133,
            "ssd_cold_experts": 51,
            "total_experts": 256,
            "vram_bytes": 24 * 1024**3,
            "ram_bytes": 44 * 1024**3,
            "ssd_bytes": 17 * 1024**3,
        },
        "telemetry": {
            "vram_hits": 800,
            "ram_hits": 150,
            "ssd_hits": 50,
            "promotions": 42,
            "evictions": 38,
            "bytes_moved": 512 * 1024**2,
            "promotions_per_sec": 4.2,
        },
        "engram_ssd": {
            "offloaded": True,
            "table_bytes": 16 * 1024**3,
            "headroom_bytes": 6 * 1024**3,
            "threshold_bytes": 24 * 1024**3,
            "page_bytes": 16384,
            "direct_io": True,
            "lookups": 1200,
            "bytes_read": 19_660_800,
            "reason": "host_headroom_below_resident_threshold",
        },
        "hw_probe": {
            "ram_bw_gbps": 68.4,
            "nvme_bw_gbps": 6.2,
            "probe_bytes": 4 * 1024**2,
            "probed": True,
            "nvme_direct_io": True,
            "timed_out": False,
        },
        "fit_card": {
            "rating": "M",
            "fits": True,
            "bw_limited": False,
            "est_cold_slab_ms": 161.2,
            "gpu_gb": 24,
            "ram_gb": 64,
            "context_tokens": 131072,
        },
        "hetero_gpus": [
            {
                "rank": 0,
                "device_index": 0,
                "name": "RTX 5090",
                "vram_bytes": 32 * 1024**3,
                "headroom_bytes": 2 * 1024**3,
                "pcie_bw_gbps": 63.0,
                "expert_slots": 70,
                "expert_start": 0,
                "expert_count": 48,
                "layer_start": 0,
                "layer_count": 32,
                "kv_bytes": 6 * 1024**3,
            },
            {
                "rank": 1,
                "device_index": 1,
                "name": "RTX 4090",
                "vram_bytes": 24 * 1024**3,
                "headroom_bytes": 2 * 1024**3,
                "pcie_bw_gbps": 31.5,
                "expert_slots": 48,
                "expert_start": 48,
                "expert_count": 24,
                "layer_start": 32,
                "layer_count": 32,
                "kv_bytes": 4 * 1024**3,
            },
        ],
    }


def test_parse_tier_residency_computes_rates_and_headline():
    parsed = parse_tier_residency(_sample_payload())
    assert parsed is not None
    assert parsed["active"] is True
    assert parsed["tiers"]["vram_hot_pct"] == 28
    assert parsed["tiers"]["ram_warm_pct"] == 52
    assert parsed["tiers"]["ssd_cold_pct"] == 20
    assert parsed["telemetry"]["vram_hit_rate"] == 0.8
    assert parsed["telemetry"]["ram_hit_rate"] == 0.15
    assert parsed["telemetry"]["ssd_hit_rate"] == 0.05
    assert parsed["engram_ssd"]["offloaded"] is True
    assert parsed["hw_probe"]["nvme_direct_io"] is True
    assert parsed["hw_probe"]["timed_out"] is False
    assert parsed["fit_card"]["rating"] == "M"
    assert parsed["fit_card"]["bw_limited"] is False
    assert parsed["fit_card"]["headline"] == (
        "Fits 24 GB GPU + 64 GB RAM at 128K ctx — Hot VRAM: 28% experts, Warm RAM: 52%, Cold NVMe: 20%"
    )
    assert len(parsed["hetero_gpus"]) == 2


def test_parse_health_forwards_tier_residency_and_stays_json_safe():
    h = parse_health({"status": "ok", "model": "DeepSeek-V4.1-TFQ", "tier_residency": _sample_payload()})
    assert h.tier_residency is not None
    assert h.tier_residency["fit_card"]["rating"] == "M"
    encoded = json.dumps(h.to_dict(), allow_nan=False)
    assert "Hot VRAM: 28% experts" in encoded

    bare = parse_health({"status": "ok"})
    assert bare.tier_residency is None


def test_t02_1_oversized_integers_never_overflow_or_break_health_parsing():
    huge = 10**400
    payload = _sample_payload()
    payload["context_tokens"] = huge
    payload["tiers"]["vram_hot_experts"] = huge
    payload["tiers"]["vram_bytes"] = huge
    payload["telemetry"]["vram_hits"] = huge
    payload["telemetry"]["promotions_per_sec"] = huge
    payload["telemetry"]["vram_hit_rate"] = huge
    payload["telemetry"]["ram_hit_rate"] = -huge
    payload["hw_probe"]["ram_bw_gbps"] = huge
    payload["hw_probe"]["nvme_bw_gbps"] = -huge
    payload["fit_card"]["gpu_gb"] = huge
    payload["fit_card"]["est_cold_slab_ms"] = huge
    payload["hetero_gpus"][0]["vram_bytes"] = huge
    payload["hetero_gpus"][0]["pcie_bw_gbps"] = huge

    h = parse_health({"status": "ok", "model": "DeepSeek-V4.1-TFQ", "tier_residency": payload})
    assert h.ok is True
    assert h.status == "running"
    assert h.model == "DeepSeek-V4.1-TFQ"
    assert h.tier_residency is not None
    assert h.tier_residency["context_tokens"] == 0
    assert h.tier_residency["tiers"]["vram_hot_experts"] == 0
    assert h.tier_residency["telemetry"]["promotions_per_sec"] == 0.0
    assert h.tier_residency["hw_probe"]["ram_bw_gbps"] == 0.0
    assert h.tier_residency["fit_card"]["gpu_gb"] == 0
    assert h.tier_residency["hetero_gpus"][0]["pcie_bw_gbps"] == 0.0
    json.dumps(h.to_dict(), allow_nan=False)


def test_parse_tier_residency_rejects_malformed_and_sanitizes_nonfinite():
    assert parse_tier_residency(None) is None
    assert parse_tier_residency("bad") is None
    assert parse_tier_residency({"active": True}) is None
    assert parse_tier_residency({"active": "yes", "tiers": {}}) is None

    inactive = parse_tier_residency({"active": False})
    assert inactive is not None and inactive["active"] is False

    bad_nums = _sample_payload()
    bad_nums["telemetry"]["promotions_per_sec"] = float("nan")
    bad_nums["telemetry"]["vram_hit_rate"] = float("inf")
    bad_nums["hw_probe"]["ram_bw_gbps"] = -5.0
    bad_nums["fit_card"]["rating"] = "INVALID"
    cleaned = parse_tier_residency(bad_nums)
    assert cleaned is not None
    assert cleaned["telemetry"]["promotions_per_sec"] == 0.0
    assert cleaned["telemetry"]["vram_hit_rate"] == 0.8
    assert cleaned["hw_probe"]["ram_bw_gbps"] == 0.0
    assert cleaned["fit_card"]["rating"] == "S"
    json.dumps(cleaned, allow_nan=False)


def test_format_context_and_headline_helpers():
    assert format_context(131072) == "128K"
    assert format_context(1048576) == "1M"
    assert format_context(10000) == "10000"
    line = build_fit_headline(
        fits=False, gpu_gb=8, ram_gb=16, context_tokens=32768,
        vram_hot_pct=0, ram_warm_pct=15, ssd_cold_pct=85,
    )
    assert line == "Exceeds 8 GB GPU + 16 GB RAM at 32K ctx — Hot VRAM: 0% experts, Warm RAM: 15%, Cold NVMe: 85%"


def test_api_engine_exposes_tier_residency_from_health(home, monkeypatch):
    from fastapi.testclient import TestClient

    from tensorfold_web import engine as engine_mod
    from tensorfold_web.server import create_app
    from tensorfold_web.settings import Settings

    payload = {"status": "ok", "model": "DeepSeek-V4.1-TFQ", "tier_residency": _sample_payload()}

    def _fake_status(self, _reader="page"):
        h = parse_health(payload)
        h.generation = self.target()[0]
        return h

    monkeypatch.setattr(engine_mod.Engine, "status", _fake_status)
    client = TestClient(create_app(settings=Settings(engine_url="http://127.0.0.1:18080"), token=None),
                        client=("127.0.0.1", 50000), base_url="http://127.0.0.1")
    resp = client.get("/api/engine")
    assert resp.status_code == 200
    body = resp.json()
    assert body["tier_residency"]["active"] is True
    assert body["tier_residency"]["engram_ssd"]["offloaded"] is True
    assert body["tier_residency"]["fit_card"]["rating"] == "M"
