"""Fail-closed parsing for speculative acceptance, prefix-cache reuse, and per-phase queue telemetry."""

from __future__ import annotations

import math
import re
from typing import Any

MAX_SAFE_COUNT = (1 << 53) - 1
MAX_QUEUE_COUNT = 1_000_000_000
MAX_TOKENS_PER_ROUND = 1024.0

_INVALID = object()
_SAMPLE_RE = re.compile(
    r"^(?:tensorfold:)?([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?[ \t]+(\S+)(?:[ \t]+[+-]?\d+)?[ \t]*$"
)
_MODE_LABEL_RE = re.compile(r'(?:^|[{,\s])mode="([^"]+)"')
_PROM_FLOAT_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_SCHEDULER_MODES = {
    "prefill_cache": "scheduler_prefill_cache_tokens_total",
    "prefill_compute": "scheduler_prefill_compute_tokens_total",
    "decode": "scheduler_decode_tokens_total",
}


def _strict_nonneg_float(val: object, *, max_val: float = float(MAX_SAFE_COUNT)) -> float | None:
    if val is None or val is _INVALID or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        num = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(num) or num < 0.0 or num > max_val:
        return None
    return 0.0 if num == 0.0 else num


def _strict_nonneg_int(val: object, *, max_val: int = MAX_SAFE_COUNT) -> int | None:
    if val is None or val is _INVALID or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val if 0 <= val <= max_val else None
    if isinstance(val, float):
        if not math.isfinite(val) or val < 0.0 or val > max_val or not val.is_integer():
            return None
        return int(val)
    return None


def _parse_queue_count(val: object) -> int | None:
    return _strict_nonneg_int(val, max_val=MAX_QUEUE_COUNT)


def _parse_tokens_per_round(val: object) -> float | None:
    return _strict_nonneg_float(val, max_val=MAX_TOKENS_PER_ROUND)


def _strict_ratio(val: object) -> float | None:
    return _strict_nonneg_float(val, max_val=1.0)


def _strict_pct_as_ratio(val: object) -> float | None:
    pct = _strict_nonneg_float(val, max_val=100.0)
    return None if pct is None else pct / 100.0


def _safe_ratio(numerator: int | None, denominator: int | None) -> float | None:
    if numerator is None or denominator is None or denominator <= 0 or numerator > denominator:
        return None
    ratio = numerator / denominator
    return ratio if math.isfinite(ratio) and 0.0 <= ratio <= 1.0 else None


def _safe_tok_per_round(tokens: int | None, rounds: int | None) -> float | None:
    if tokens is None or rounds is None or rounds <= 0:
        return None
    val = tokens / rounds
    return val if math.isfinite(val) and 0.0 <= val <= MAX_TOKENS_PER_ROUND else None


def _pick(groups: tuple[tuple[dict[str, Any], tuple[str, ...]], ...], parser: Any) -> tuple[bool, Any]:
    saw = False
    for src, keys in groups:
        for key in keys:
            if key not in src:
                continue
            raw = src[key]
            if raw is None:
                saw = True
                continue
            if raw is _INVALID:
                return True, None
            return True, parser(raw)
    return saw, None


def parse_prometheus_metrics(text: object) -> dict[str, Any]:
    """Parses Prometheus exposition text into validated numbers, keeping invalid markers fail-closed."""
    if not isinstance(text, str) or not text:
        return {}
    out: dict[str, Any] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _SAMPLE_RE.match(stripped)
        if match is None:
            continue
        name, labels, raw_val = match.groups()
        has_labels = bool(labels and labels[1:-1].strip())
        target = name
        if has_labels:
            if name != "scheduler_tokens_total":
                continue
            mode_match = _MODE_LABEL_RE.search(labels)
            if mode_match is None or mode_match.group(1) not in _SCHEDULER_MODES:
                continue
            target = _SCHEDULER_MODES[mode_match.group(1)]
        if _PROM_FLOAT_RE.match(raw_val) is None:
            out[target] = _INVALID
            continue
        try:
            num = float(raw_val)
        except ValueError:
            out[target] = _INVALID
            continue
        if not math.isfinite(num) or num < 0.0 or num > MAX_SAFE_COUNT:
            out[target] = _INVALID
            continue
        num = 0.0 if num == 0.0 else num
        if has_labels:
            prev = out.get(target)
            if prev is _INVALID or not num.is_integer():
                out[target] = _INVALID
            elif isinstance(prev, (int, float)):
                out[target] = _INVALID if num > MAX_SAFE_COUNT - prev else prev + num
            else:
                out[target] = num
        else:
            out[target] = num
    return out


def _as_dict(val: object) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _merge_metrics(metrics: dict[str, Any] | None, metrics_text: str | None) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if isinstance(metrics, dict):
        for k, v in metrics.items():
            if isinstance(k, str):
                merged[k] = v
    if isinstance(metrics_text, str) and metrics_text:
        merged.update(parse_prometheus_metrics(metrics_text))
    return merged


def _parse_speculative(root: dict[str, Any], m: dict[str, Any]) -> dict[str, object] | None:
    spec = _as_dict(root.get("speculative"))
    dec = _as_dict(root.get("decode"))
    acc_saw, accepted = _pick(
        (
            (spec, ("accepted_tokens", "accepted")),
            (root, ("mtp_accepted_total", "spec_decode_num_accepted_tokens_total")),
            (root, ("accepted_total", "spec_accepted_tokens")),
            (m, ("mtp_accepted_total", "spec_decode_num_accepted_tokens_total")),
        ),
        _strict_nonneg_int,
    )
    drf_saw, drafted = _pick(
        (
            (spec, ("drafted_tokens", "drafted")),
            (root, ("mtp_drafted_total", "spec_decode_num_draft_tokens_total")),
            (root, ("drafted_total", "spec_drafted_tokens")),
            (m, ("mtp_drafted_total", "spec_decode_num_draft_tokens_total")),
        ),
        _strict_nonneg_int,
    )
    rnd_saw, rounds = _pick(
        (
            (spec, ("decode_rounds", "rounds")),
            (root, ("decode_rounds_total", "spec_decode_rounds_total", "spec_rounds_total")),
            (root, ("draft_rounds_total", "decode_rounds")),
            (m, ("decode_rounds_total", "spec_decode_rounds_total", "spec_rounds_total")),
            (m, ("draft_rounds_total",)),
        ),
        _strict_nonneg_int,
    )
    gen_saw, generated = _pick(
        (
            (spec, ("generated_tokens", "completion_tokens")),
            (root, ("generation_tokens_total", "completion_tokens_total")),
            (m, ("generation_tokens_total", "completion_tokens_total")),
        ),
        _strict_nonneg_int,
    )
    tpr_saw, explicit_tpr = _pick(
        (
            (spec, ("tokens_per_round", "spec_tokens_per_round")),
            (dec, ("tokens_per_round",)),
            (root, ("spec_tokens_per_round", "spec_accept_tokens_per_round", "accepted_tokens_per_round")),
            (root, ("tokens_per_round", "spec_tok_per_round")),
            (m, ("spec_tokens_per_round", "spec_accept_tokens_per_round")),
            (m, ("spec_decode_tokens_per_round", "tokens_per_round")),
        ),
        _parse_tokens_per_round,
    )
    ratio_saw, explicit_ratio = _pick(
        (
            (spec, ("acceptance_ratio", "acceptance_rate")),
            (dec, ("spec_accept_ratio",)),
            (root, ("spec_accept_ratio", "spec_acceptance_ratio", "draft_acceptance", "acceptance_rate")),
            (m, ("spec_accept_ratio", "spec_acceptance_ratio")),
        ),
        _strict_ratio,
    )
    pct_saw, explicit_pct_ratio = _pick(
        (
            (spec, ("acceptance_pct",)),
            (root, ("spec_accept_pct", "spec_acceptance_pct")),
            (m, ("spec_accept_pct",)),
        ),
        _strict_pct_as_ratio,
    )
    if not (acc_saw or drf_saw or rnd_saw or tpr_saw or ratio_saw or pct_saw):
        return None
    if tpr_saw:
        tok_per_round = explicit_tpr
    elif gen_saw:
        tok_per_round = _safe_tok_per_round(generated, rounds)
    elif accepted is not None and rounds is not None and rounds > 0:
        derived = 1.0 + (accepted / rounds)
        tok_per_round = derived if math.isfinite(derived) and derived <= MAX_TOKENS_PER_ROUND else None
    else:
        tok_per_round = None
    accepted_per_round = _safe_tok_per_round(accepted, rounds)
    if ratio_saw:
        acceptance_ratio = explicit_ratio
    elif pct_saw:
        acceptance_ratio = explicit_pct_ratio
    else:
        acceptance_ratio = _safe_ratio(accepted, drafted)
    return {
        "tokens_per_round": tok_per_round,
        "accepted_per_round": accepted_per_round,
        "acceptance_ratio": acceptance_ratio,
        "acceptance_pct": (acceptance_ratio * 100.0) if acceptance_ratio is not None else None,
        "accepted_tokens": accepted,
        "drafted_tokens": drafted,
        "decode_rounds": rounds,
        "generated_tokens": generated,
    }


def _parse_prefix_cache(
    root: dict[str, Any], m: dict[str, Any], load: dict[str, Any]
) -> dict[str, object] | None:
    pc = _as_dict(root.get("prefix_cache"))
    reuse = _as_dict(root.get("prefill_reuse"))
    prompt_cache = _as_dict(root.get("prompt_cache"))
    load_tok = _as_dict(load.get("tokens"))
    ratio_saw, explicit_ratio = _pick(
        (
            (pc, ("hit_ratio", "ratio")),
            (reuse, ("ratio",)),
            (root, ("prefix_cache_hit_ratio", "prefix_cache_reuse_ratio")),
            (m, ("prefix_cache_hit_ratio", "prefix_cache_reuse_ratio")),
        ),
        _strict_ratio,
    )
    pct_saw, explicit_pct_ratio = _pick(
        (
            (pc, ("hit_pct",)),
            (root, ("prefix_cache_hit_pct", "prompt_cache_hit_pct")),
            (m, ("prefix_cache_hit_pct",)),
        ),
        _strict_pct_as_ratio,
    )
    cached_saw, cached_tok = _pick(
        (
            (pc, ("cached_tokens", "hits_tokens")),
            (prompt_cache, ("restored",)),
            (root, ("prompt_tokens_cached_total", "prefix_cache_hits_total", "cached_tokens_total")),
            (m, ("prompt_tokens_cached_total", "prefix_cache_hits_total")),
        ),
        _strict_nonneg_int,
    )
    _prompt_saw, prompt_tok = _pick(
        (
            (pc, ("prompt_tokens", "queries_tokens")),
            (prompt_cache, ("prompt",)),
            (root, ("prompt_tokens_total", "prefix_cache_queries_total")),
            (m, ("prompt_tokens_total", "prefix_cache_queries_total")),
        ),
        _strict_nonneg_int,
    )
    sc_saw, sched_cache = _pick(
        ((reuse, ("prefill_cache",)), (m, ("scheduler_prefill_cache_tokens_total",)), (load_tok, ("prefill_cache",))),
        _strict_nonneg_int,
    )
    sp_saw, sched_comp = _pick(
        (
            (reuse, ("prefill_compute",)),
            (m, ("scheduler_prefill_compute_tokens_total",)),
            (load_tok, ("prefill_compute",)),
        ),
        _strict_nonneg_int,
    )
    hits_saw, lookup_hits = _pick(((prompt_cache, ("hits",)), (pc, ("hits",))), _strict_nonneg_int)
    miss_saw, lookup_misses = _pick(((prompt_cache, ("misses",)), (pc, ("misses",))), _strict_nonneg_int)
    states_saw, states = _pick(
        (
            (pc, ("retained_states",)),
            (prompt_cache, ("states",)),
            (root, ("prompt_cache_states", "kept_prompts")),
            (m, ("prompt_cache_states",)),
        ),
        _strict_nonneg_int,
    )
    bytes_saw, held_bytes = _pick(
        (
            (pc, ("retained_bytes",)),
            (prompt_cache, ("bytes",)),
            (root, ("prompt_cache_bytes",)),
            (m, ("prompt_cache_bytes",)),
        ),
        _strict_nonneg_int,
    )
    budget_saw, budget_bytes = _pick(
        (
            (pc, ("budget_bytes",)),
            (prompt_cache, ("budget_bytes",)),
            (root, ("prompt_cache_budget_bytes",)),
            (m, ("prompt_cache_budget_bytes",)),
        ),
        _strict_nonneg_int,
    )
    has_signal = (
        ratio_saw
        or pct_saw
        or cached_saw
        or (sc_saw and sp_saw)
        or (hits_saw and miss_saw)
        or states_saw
        or bytes_saw
        or budget_saw
    )
    if not has_signal:
        return None
    computed_tok: int | None = None
    eff_cached, eff_prompt = cached_tok, prompt_tok
    if cached_saw:
        if cached_tok is not None and prompt_tok is not None and cached_tok <= prompt_tok:
            computed_tok = prompt_tok - cached_tok
    elif sc_saw or sp_saw:
        eff_cached, computed_tok = sched_cache, sched_comp
        if sched_cache is not None and sched_comp is not None and sched_cache + sched_comp <= MAX_SAFE_COUNT:
            eff_prompt = sched_cache + sched_comp
        else:
            eff_prompt = None
    if ratio_saw:
        hit_ratio = explicit_ratio
    elif pct_saw:
        hit_ratio = explicit_pct_ratio
    elif cached_saw or (sc_saw and sp_saw):
        hit_ratio = _safe_ratio(eff_cached, eff_prompt)
    elif hits_saw and miss_saw and lookup_hits is not None and lookup_misses is not None:
        total_lookups = lookup_hits + lookup_misses
        hit_ratio = _safe_ratio(lookup_hits, total_lookups if total_lookups <= MAX_SAFE_COUNT else None)
    else:
        hit_ratio = None
    return {
        "hit_ratio": hit_ratio,
        "hit_pct": (hit_ratio * 100.0) if hit_ratio is not None else None,
        "cached_tokens": eff_cached,
        "prompt_tokens": eff_prompt,
        "computed_tokens": computed_tok,
        "retained_states": states,
        "retained_bytes": held_bytes,
        "budget_bytes": budget_bytes,
    }


def _parse_phase_queue(
    root: dict[str, Any], m: dict[str, Any], load: dict[str, Any]
) -> dict[str, object] | None:
    pq = _as_dict(root.get("phase_queue")) or _as_dict(root.get("queue"))
    streams = _as_dict(root.get("streams"))
    live = _as_dict(root.get("live"))
    pre_saw, prefilling = _pick(
        (
            (pq, ("requests_prefilling", "prefilling")),
            (root, ("requests_prefilling", "num_requests_prefilling")),
            (m, ("requests_prefilling", "num_requests_prefilling")),
            (live, ("requests_prefilling", "prefilling")),
            (streams, ("prefilling", "filling")),
        ),
        _parse_queue_count,
    )
    dec_saw, decoding = _pick(
        (
            (pq, ("requests_decoding", "decoding")),
            (root, ("requests_decoding", "num_requests_decoding")),
            (m, ("requests_decoding", "num_requests_decoding")),
            (live, ("requests_decoding", "decoding")),
            (streams, ("decoding",)),
        ),
        _parse_queue_count,
    )
    wait_saw, waiting = _pick(
        (
            (pq, ("requests_waiting", "waiting")),
            (root, ("requests_waiting", "num_requests_waiting")),
            (m, ("requests_waiting", "num_requests_waiting")),
            (live, ("waiting",)),
            (load, ("waiting",)),
        ),
        _parse_queue_count,
    )
    pause_saw, paused = _pick(
        (
            (pq, ("requests_paused", "paused")),
            (root, ("requests_paused",)),
            (m, ("requests_paused",)),
            (streams, ("paused",)),
        ),
        _parse_queue_count,
    )
    run_saw, running = _pick(
        (
            (pq, ("requests_running", "running")),
            (root, ("requests_running", "num_requests_running")),
            (m, ("requests_running", "num_requests_running")),
            (load, ("running",)),
        ),
        _parse_queue_count,
    )
    if not (pre_saw or dec_saw or wait_saw or pause_saw or run_saw):
        return None
    if prefilling is not None and decoding is not None:
        active_total: int | None = prefilling + decoding + (paused or 0)
    elif running is not None:
        active_total = running
    else:
        active_total = None
    return {
        "requests_prefilling": prefilling,
        "requests_decoding": decoding,
        "requests_waiting": waiting,
        "requests_paused": paused,
        "requests_running": running,
        "active_total": active_total,
    }


def parse_serving_telemetry(
    raw: object = None,
    *,
    metrics: dict[str, Any] | None = None,
    metrics_text: str | None = None,
    load: object = None,
) -> dict[str, object] | None:
    """Normalizes speculative acceptance, prefix-cache hit ratio, and per-phase queue gauges fail-closed."""
    obj = _as_dict(raw)
    root = _as_dict(obj.get("serving_telemetry")) or obj
    m = _merge_metrics(metrics, metrics_text)
    ld = _as_dict(load)
    speculative = _parse_speculative(root, m)
    prefix_cache = _parse_prefix_cache(root, m, ld)
    phase_queue = _parse_phase_queue(root, m, ld)
    if speculative is None and prefix_cache is None and phase_queue is None:
        return None
    return {
        "speculative": speculative,
        "prefix_cache": prefix_cache,
        "phase_queue": phase_queue,
    }


def streams_from_phase_queue(telemetry: dict[str, object] | None) -> dict[str, int] | None:
    """Derives legacy Health.streams counts when per-phase prefilling/decoding gauges are available."""
    if not isinstance(telemetry, dict):
        return None
    pq = telemetry.get("phase_queue")
    if not isinstance(pq, dict):
        return None
    pre = pq.get("requests_prefilling")
    dec = pq.get("requests_decoding")
    if pre is None and dec is None:
        return None
    paused = pq.get("requests_paused")
    return {
        "decoding": int(dec) if isinstance(dec, int) else 0,
        "prefilling": int(pre) if isinstance(pre, int) else 0,
        "paused": int(paused) if isinstance(paused, int) else 0,
    }
