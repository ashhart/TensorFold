"""Validation and plain-English fit formatting for tiered expert residency telemetry."""

from __future__ import annotations

import math

RATINGS = frozenset({"XS", "S", "M", "L"})
MAX_SAFE_INT = (1 << 64) - 1
MAX_SAFE_INT_FLOAT = float(MAX_SAFE_INT)


def _nonneg_int(val: object, default: int = 0) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val if 0 <= val <= MAX_SAFE_INT else default
    if isinstance(val, float):
        if not math.isfinite(val) or val < 0.0 or val > MAX_SAFE_INT_FLOAT:
            return default
        return int(val)
    return default


def _nonneg_float(val: object, default: float = 0.0) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return default
    try:
        num = float(val)
    except (OverflowError, ValueError, TypeError):
        return default
    if not math.isfinite(num) or num < 0.0:
        return default
    return num


def _unit_rate(val: object, fallback: float) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return fallback
    try:
        num = float(val)
    except (OverflowError, ValueError, TypeError):
        return fallback
    if not math.isfinite(num):
        return fallback
    return min(1.0, max(0.0, num))


def _pct(val: object) -> int:
    return min(100, _nonneg_int(val, 0))


def _text(val: object, default: str = "") -> str:
    return val.strip() if isinstance(val, str) else default


def format_context(tokens: int) -> str:
    """Formats a token context length as a compact label like 128K or 1M."""
    if tokens >= 1024 * 1024 and tokens % (1024 * 1024) == 0:
        return f"{tokens // (1024 * 1024)}M"
    if tokens >= 1024 and tokens % 1024 == 0:
        return f"{tokens // 1024}K"
    return str(max(0, tokens))


def build_fit_headline(
    *,
    fits: bool,
    gpu_gb: int,
    ram_gb: int,
    context_tokens: int,
    vram_hot_pct: int,
    ram_warm_pct: int,
    ssd_cold_pct: int,
) -> str:
    """Formats the plain-English hardware fit headline shared with the native engine."""
    verb = "Fits" if fits else "Exceeds"
    ctx = format_context(context_tokens)
    return (
        f"{verb} {gpu_gb} GB GPU + {ram_gb} GB RAM at {ctx} ctx"
        f" — Hot VRAM: {vram_hot_pct}% experts, Warm RAM: {ram_warm_pct}%, Cold NVMe: {ssd_cold_pct}%"
    )


def _parse_tiers(raw: object) -> dict[str, int] | None:
    if not isinstance(raw, dict):
        return None
    v_exp = _nonneg_int(raw.get("vram_hot_experts"))
    r_exp = _nonneg_int(raw.get("ram_warm_experts"))
    s_exp = _nonneg_int(raw.get("ssd_cold_experts"))
    total = _nonneg_int(raw.get("total_experts"), v_exp + r_exp + s_exp)
    return {
        "vram_hot_pct": _pct(raw.get("vram_hot_pct")),
        "ram_warm_pct": _pct(raw.get("ram_warm_pct")),
        "ssd_cold_pct": _pct(raw.get("ssd_cold_pct")),
        "vram_hot_experts": v_exp,
        "ram_warm_experts": r_exp,
        "ssd_cold_experts": s_exp,
        "total_experts": total,
        "vram_bytes": _nonneg_int(raw.get("vram_bytes")),
        "ram_bytes": _nonneg_int(raw.get("ram_bytes")),
        "ssd_bytes": _nonneg_int(raw.get("ssd_bytes")),
    }


def _parse_telemetry(raw: object) -> dict[str, int | float]:
    src = raw if isinstance(raw, dict) else {}
    v_hits = _nonneg_int(src.get("vram_hits"))
    r_hits = _nonneg_int(src.get("ram_hits"))
    s_hits = _nonneg_int(src.get("ssd_hits"))
    total = v_hits + r_hits + s_hits
    v_fb = (v_hits / total) if total else 0.0
    r_fb = (r_hits / total) if total else 0.0
    s_fb = (s_hits / total) if total else 0.0
    return {
        "vram_hits": v_hits,
        "ram_hits": r_hits,
        "ssd_hits": s_hits,
        "promotions": _nonneg_int(src.get("promotions")),
        "evictions": _nonneg_int(src.get("evictions")),
        "bytes_moved": _nonneg_int(src.get("bytes_moved")),
        "promotions_per_sec": _nonneg_float(src.get("promotions_per_sec")),
        "vram_hit_rate": _unit_rate(src.get("vram_hit_rate"), v_fb),
        "ram_hit_rate": _unit_rate(src.get("ram_hit_rate"), r_fb),
        "ssd_hit_rate": _unit_rate(src.get("ssd_hit_rate"), s_fb),
    }


def _parse_engram(raw: object) -> dict[str, object]:
    src = raw if isinstance(raw, dict) else {}
    return {
        "offloaded": bool(src.get("offloaded", False)),
        "table_bytes": _nonneg_int(src.get("table_bytes")),
        "headroom_bytes": _nonneg_int(src.get("headroom_bytes")),
        "threshold_bytes": _nonneg_int(src.get("threshold_bytes")),
        "page_bytes": _nonneg_int(src.get("page_bytes"), 4096),
        "direct_io": bool(src.get("direct_io", False)),
        "lookups": _nonneg_int(src.get("lookups")),
        "bytes_read": _nonneg_int(src.get("bytes_read")),
        "reason": _text(src.get("reason"), "not_reported"),
    }


def _parse_probe(raw: object) -> dict[str, object]:
    src = raw if isinstance(raw, dict) else {}
    return {
        "ram_bw_gbps": _nonneg_float(src.get("ram_bw_gbps")),
        "nvme_bw_gbps": _nonneg_float(src.get("nvme_bw_gbps")),
        "probe_bytes": _nonneg_int(src.get("probe_bytes")),
        "probed": bool(src.get("probed", False)),
        "nvme_direct_io": bool(src.get("nvme_direct_io", False)),
        "timed_out": bool(src.get("timed_out", False)),
    }


def _parse_fit_card(raw: object, tiers: dict[str, int], context_tokens: int) -> dict[str, object] | None:
    if not isinstance(raw, dict):
        return None
    rating = _text(raw.get("rating"), "S").upper()
    if rating not in RATINGS:
        rating = "S"
    fits = bool(raw.get("fits", True))
    gpu_gb = _nonneg_int(raw.get("gpu_gb"))
    ram_gb = _nonneg_int(raw.get("ram_gb"))
    ctx = _nonneg_int(raw.get("context_tokens"), context_tokens)
    v_pct = _pct(raw.get("vram_hot_pct") if "vram_hot_pct" in raw else tiers["vram_hot_pct"])
    r_pct = _pct(raw.get("ram_warm_pct") if "ram_warm_pct" in raw else tiers["ram_warm_pct"])
    s_pct = _pct(raw.get("ssd_cold_pct") if "ssd_cold_pct" in raw else tiers["ssd_cold_pct"])
    headline = _text(raw.get("headline")) or build_fit_headline(
        fits=fits, gpu_gb=gpu_gb, ram_gb=ram_gb, context_tokens=ctx,
        vram_hot_pct=v_pct, ram_warm_pct=r_pct, ssd_cold_pct=s_pct,
    )
    return {
        "rating": rating,
        "fits": fits,
        "bw_limited": bool(raw.get("bw_limited", False)),
        "est_cold_slab_ms": _nonneg_float(raw.get("est_cold_slab_ms")),
        "headline": headline,
        "summary": _text(raw.get("summary")),
        "gpu_gb": gpu_gb,
        "ram_gb": ram_gb,
        "context_tokens": ctx,
        "vram_hot_pct": v_pct,
        "ram_warm_pct": r_pct,
        "ssd_cold_pct": s_pct,
    }


def _parse_hetero_gpus(raw: object) -> list[dict[str, object]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, object]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        out.append({
            "rank": _nonneg_int(item.get("rank"), len(out)),
            "device_index": _nonneg_int(item.get("device_index"), len(out)),
            "name": _text(item.get("name"), f"GPU {len(out)}"),
            "vram_bytes": _nonneg_int(item.get("vram_bytes")),
            "headroom_bytes": _nonneg_int(item.get("headroom_bytes")),
            "pcie_bw_gbps": _nonneg_float(item.get("pcie_bw_gbps")),
            "expert_slots": _nonneg_int(item.get("expert_slots")),
            "expert_start": _nonneg_int(item.get("expert_start")),
            "expert_count": _nonneg_int(item.get("expert_count")),
            "layer_start": _nonneg_int(item.get("layer_start")),
            "layer_count": _nonneg_int(item.get("layer_count")),
            "kv_bytes": _nonneg_int(item.get("kv_bytes")),
        })
    return out


def parse_tier_residency(raw: object) -> dict[str, object] | None:
    """Validates and normalizes a tier_residency status object from the engine."""
    if not isinstance(raw, dict):
        return None
    active = raw.get("active")
    if not isinstance(active, bool):
        return None
    tiers = _parse_tiers(raw.get("tiers"))
    if active and tiers is None:
        return None
    safe_tiers = tiers or {
        "vram_hot_pct": 0, "ram_warm_pct": 0, "ssd_cold_pct": 0,
        "vram_hot_experts": 0, "ram_warm_experts": 0, "ssd_cold_experts": 0,
        "total_experts": 0, "vram_bytes": 0, "ram_bytes": 0, "ssd_bytes": 0,
    }
    ctx = _nonneg_int(raw.get("context_tokens"))
    return {
        "schema": _nonneg_int(raw.get("schema"), 1),
        "active": active,
        "model": _text(raw.get("model")),
        "context_tokens": ctx,
        "tiers": safe_tiers,
        "telemetry": _parse_telemetry(raw.get("telemetry")),
        "engram_ssd": _parse_engram(raw.get("engram_ssd")),
        "hw_probe": _parse_probe(raw.get("hw_probe")),
        "fit_card": _parse_fit_card(raw.get("fit_card"), safe_tiers, ctx),
        "hetero_gpus": _parse_hetero_gpus(raw.get("hetero_gpus")),
    }
