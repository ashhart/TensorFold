"""Overflow-safe validation and normalization for live split-TTFT, 3-tier residency, and exactness telemetry."""

from __future__ import annotations

import math
import re
import sys

MAX_SAFE_INT = (1 << 64) - 1
MAX_SAFE_INT_FLOAT = float(MAX_SAFE_INT)
NS_PER_MS = 1_000_000.0
HEX_PREFIX_RE = re.compile(r"^[0-9a-fA-F]{8}$")
TFQ_VARIANT_RE = re.compile(r"^tf[qp]\d+", re.IGNORECASE)
SEALED_STATUSES = frozenset({"", "bit_exact_default", "bit_exact", "sealed", "verified"})
BIT_EXACT_STATUSES = frozenset({"bit_exact_default", "bit_exact"})
TTFT_KEYS = (
    "cache_restore_ms",
    "prefill_compute_ms",
    "queue_wait_ms",
    "first_decode_ms",
    "total_ttft_ms",
    "cache_restore_ns",
    "prefill_compute_ns",
    "queue_wait_ns",
    "first_decode_ns",
    "total_ttft_ns",
)
RESIDENCY_KEYS = (
    "vram_bytes",
    "vram_used_bytes",
    "vram_budget_bytes",
    "vram_cap_bytes",
    "vram_headroom_bytes",
    "ram_bytes",
    "ram_used_bytes",
    "ram_budget_bytes",
    "ram_cap_bytes",
    "ram_headroom_bytes",
    "nvme_bytes",
    "nvme_used_bytes",
    "nvme_budget_bytes",
    "nvme_cap_bytes",
    "nvme_headroom_bytes",
    "ssd_bytes",
    "ssd_budget_bytes",
    "ssd_cap_bytes",
)
EXACTNESS_KEYS = ("exactness", "exactness_sealed", "auto_tune", "auto_tune_speedup_pct", "auto_tune_gain_pct")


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


def _opt_nonneg_float(val: object) -> float | None:
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        num = float(val)
    except (OverflowError, ValueError, TypeError):
        return 0.0
    if not math.isfinite(num):
        return 0.0
    return max(0.0, num)


def _opt_nonneg_int(val: object) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if 0 <= val <= MAX_SAFE_INT else 0
    if isinstance(val, float):
        if not math.isfinite(val) or val <= 0.0 or val > MAX_SAFE_INT_FLOAT:
            return 0
        return int(val)
    return None


def _finite_nonneg(val: float, fallback: float = 0.0) -> float:
    return val if math.isfinite(val) and val >= 0.0 else fallback


def _text(val: object, limit: int = 128) -> str:
    return val.strip()[:limit] if isinstance(val, str) else ""


def normalize_quant_format(val: object) -> str:
    """Normalizes numbered TFQ/TFP variant labels to the public TFQ format name."""
    text = _text(val, 32)
    return "TFQ" if TFQ_VARIANT_RE.match(text) else text


def _ms_value(src: dict[str, object], ms_key: str, ns_key: str) -> float | None:
    if ms_key in src and src[ms_key] is not None:
        return _opt_nonneg_float(src[ms_key])
    if ns_key in src and src[ns_key] is not None:
        ns = _opt_nonneg_float(src[ns_key])
        return None if ns is None else _finite_nonneg(ns / NS_PER_MS)
    return None


def _parse_ttft(src: dict[str, object]) -> dict[str, object] | None:
    ttft_obj = src.get("ttft")
    node = ttft_obj if isinstance(ttft_obj, dict) else src
    if not isinstance(node, dict):
        return None
    cache_ms = _ms_value(node, "cache_restore_ms", "cache_restore_ns")
    prefill_ms = _ms_value(node, "prefill_compute_ms", "prefill_compute_ns")
    queue_ms = _ms_value(node, "queue_wait_ms", "queue_wait_ns")
    decode_ms = _ms_value(node, "first_decode_ms", "first_decode_ns")
    total_ms_raw = _ms_value(node, "total_ttft_ms", "total_ttft_ns")
    if cache_ms is None and prefill_ms is None and queue_ms is None:
        return None
    c_val = _finite_nonneg(cache_ms or 0.0)
    p_val = _finite_nonneg(prefill_ms or 0.0)
    q_val = _finite_nonneg(queue_ms or 0.0)
    d_val = _finite_nonneg(decode_ms or 0.0)
    parts_sum = c_val + p_val + q_val + d_val
    safe_sum = parts_sum if math.isfinite(parts_sum) else sys.float_info.max
    total_ms = _finite_nonneg(max(_finite_nonneg(total_ms_raw or 0.0), safe_sum), sys.float_info.max)
    cached_tokens = _nonneg_int(node.get("cached_tokens"))
    computed_tokens = _nonneg_int(node.get("computed_tokens"))
    total_tokens = cached_tokens + computed_tokens
    hit_pct_raw = _opt_nonneg_float(node.get("cache_hit_pct"))
    if hit_pct_raw is not None:
        cache_hit_pct = min(100.0, _finite_nonneg(hit_pct_raw))
    elif total_tokens > 0:
        cache_hit_pct = min(100.0, _finite_nonneg((cached_tokens * 100.0) / total_tokens))
    else:
        cache_hit_pct = 0.0
    return {
        "cache_restore_ms": c_val,
        "prefill_compute_ms": p_val,
        "queue_wait_ms": q_val,
        "first_decode_ms": d_val,
        "total_ttft_ms": total_ms,
        "cached_tokens": cached_tokens,
        "computed_tokens": computed_tokens,
        "cache_hit_pct": cache_hit_pct,
        "dominant_phase": _text(node.get("dominant_phase"), 32),
    }


def _tier_entry(node: dict[str, object], used_keys: tuple[str, ...], budget_keys: tuple[str, ...], headroom_key: str) -> tuple[bool, dict[str, int]]:
    used: int | None = None
    budget: int | None = None
    for k in used_keys:
        if k in node and node[k] is not None:
            used = _opt_nonneg_int(node[k])
            if used is not None:
                break
    for k in budget_keys:
        if k in node and node[k] is not None:
            budget = _opt_nonneg_int(node[k])
            if budget is not None:
                break
    headroom_in = _opt_nonneg_int(node[headroom_key]) if headroom_key in node else None
    present = used is not None or budget is not None or headroom_in is not None
    u_val = used or 0
    b_val = budget if budget is not None else ((u_val + headroom_in) if headroom_in is not None else 0)
    b_val = min(b_val, MAX_SAFE_INT)
    h_val = max(0, b_val - u_val) if b_val > 0 else (headroom_in or 0)
    return present, {"used_bytes": u_val, "budget_bytes": b_val, "headroom_bytes": h_val}


def _parse_residency(src: dict[str, object]) -> dict[str, object] | None:
    res_obj = src.get("residency")
    node = res_obj if isinstance(res_obj, dict) else src
    if not isinstance(node, dict):
        return None
    v_ok, vram = _tier_entry(node, ("vram_used_bytes", "vram_bytes"), ("vram_budget_bytes", "vram_cap_bytes"), "vram_headroom_bytes")
    r_ok, ram = _tier_entry(node, ("ram_used_bytes", "ram_bytes"), ("ram_budget_bytes", "ram_cap_bytes"), "ram_headroom_bytes")
    n_ok, nvme = _tier_entry(
        node,
        ("nvme_used_bytes", "nvme_bytes", "ssd_bytes"),
        ("nvme_budget_bytes", "nvme_cap_bytes", "ssd_budget_bytes", "ssd_cap_bytes"),
        "nvme_headroom_bytes",
    )
    if not (v_ok or r_ok or n_ok):
        return None
    return {
        "vram_bytes": vram["used_bytes"],
        "vram_budget_bytes": vram["budget_bytes"],
        "vram_headroom_bytes": vram["headroom_bytes"],
        "ram_bytes": ram["used_bytes"],
        "ram_budget_bytes": ram["budget_bytes"],
        "ram_headroom_bytes": ram["headroom_bytes"],
        "nvme_bytes": nvme["used_bytes"],
        "nvme_budget_bytes": nvme["budget_bytes"],
        "nvme_headroom_bytes": nvme["headroom_bytes"],
        "vram_hits": _nonneg_int(node.get("vram_hits")),
        "ram_hits": _nonneg_int(node.get("ram_hits")),
        "nvme_hits": _nonneg_int(node.get("nvme_hits")),
    }


def _parse_exactness(src: dict[str, object]) -> dict[str, object] | None:
    ex_obj = src.get("exactness") if isinstance(src.get("exactness"), dict) else {}
    at_obj = src.get("auto_tune") if isinstance(src.get("auto_tune"), dict) else {}
    has_signal = any(k in src for k in EXACTNESS_KEYS) or bool(ex_obj) or bool(at_obj)
    if not has_signal:
        return None
    raw_status_obj = ex_obj.get("status")
    malformed_status = "status" in ex_obj and not isinstance(raw_status_obj, str)
    raw_status = "unsealed" if malformed_status else _text(raw_status_obj, 32).lower()
    raw_prefix = _text(ex_obj.get("profile_prefix"), 16)
    prefix = raw_prefix.lower() if HEX_PREFIX_RE.match(raw_prefix) else None
    explicit_keys = [
        v for container, key in ((src, "exactness_sealed"), (ex_obj, "sealed"), (ex_obj, "exactness_sealed"))
        if key in container
        for v in (container[key],)
    ]
    # Fail closed via allowlist: only verified/exact or absent status may seal when explicit booleans are True.
    status_allowed = (not malformed_status) and (raw_status in SEALED_STATUSES)
    sealed = status_allowed and bool(explicit_keys) and all(v is True for v in explicit_keys)
    bit_exact_display = sealed or (not malformed_status and not explicit_keys and raw_status in BIT_EXACT_STATUSES)
    speedup_raw = None
    for candidate in (
        src.get("auto_tune_speedup_pct"),
        src.get("auto_tune_gain_pct"),
        at_obj.get("speedup_pct"),
        at_obj.get("gain_pct"),
    ):
        if candidate is not None:
            parsed = _opt_nonneg_float(candidate)
            speedup_raw = parsed if parsed is not None and math.isfinite(parsed) else None
            break
    if speedup_raw is None and at_obj.get("speedup_ratio") is not None:
        ratio = _opt_nonneg_float(at_obj.get("speedup_ratio"))
        if ratio is not None and math.isfinite(ratio) and ratio > 1.0:
            derived = (ratio - 1.0) * 100.0
            if math.isfinite(derived) and derived > 0.0:
                speedup_raw = derived
    verified_ok = (
        ("verified" not in at_obj or at_obj["verified"] is True)
        and ("verified" not in src or src["verified"] is True)
        and ("auto_tune_verified" not in src or src["auto_tune_verified"] is True)
    )
    has_positive_speedup = speedup_raw is not None and math.isfinite(speedup_raw) and speedup_raw > 0.0
    auto_tune_verified = sealed and verified_ok and has_positive_speedup
    return {
        "exactness_sealed": sealed,
        "bit_exact": bit_exact_display,
        "status": raw_status or ("bit_exact_default" if sealed else ("unsealed" if explicit_keys else "unknown")),
        "profile_prefix": prefix,
        "auto_tune_speedup_pct": speedup_raw if auto_tune_verified else None,
        "auto_tune_refused": bool(has_positive_speedup and not auto_tune_verified),
    }


def _parse_decode(src: dict[str, object], fallback_tps: float | None) -> tuple[float | None, float | None]:
    dec = src.get("decode") if isinstance(src.get("decode"), dict) else {}
    tps = None
    for candidate in (dec.get("tok_s"), src.get("decode_tok_s"), src.get("decode_tps"), fallback_tps):
        if candidate is not None:
            parsed = _opt_nonneg_float(candidate)
            if parsed is not None:
                tps = parsed
                break
    spec_raw = dec.get("spec_accept_ratio") if "spec_accept_ratio" in dec else src.get("spec_accept_ratio")
    spec = None
    if spec_raw is not None:
        parsed_spec = _opt_nonneg_float(spec_raw)
        if parsed_spec is not None:
            spec = min(1.0, parsed_spec)
    return tps, spec


def parse_live_hud(raw: object, *, decode_tps: float | None = None) -> dict[str, object] | None:
    """Validates and normalizes live split-TTFT, 3-tier residency, and exactness telemetry from /health."""
    if not isinstance(raw, dict):
        return None
    node = raw
    for key in ("live_hud", "tier_hud", "hud"):
        candidate = raw.get(key)
        if isinstance(candidate, dict):
            node = candidate
            break
    ttft = _parse_ttft(node)
    residency = _parse_residency(node)
    exactness = _parse_exactness(node)
    if ttft is None and residency is None and exactness is None:
        return None
    live_tps, spec_ratio = _parse_decode(node, decode_tps)
    return {
        "schema_version": _nonneg_int(node.get("schema_version"), 1),
        "model": _text(node.get("model") or raw.get("model"), 128),
        "quant_format": normalize_quant_format(node.get("quant_format")),
        "ttft": ttft,
        "residency": residency,
        "exactness": exactness,
        "decode_tok_s": live_tps,
        "spec_accept_ratio": spec_ratio,
    }
