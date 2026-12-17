"""Deterministic arrival schedules and joint client-observed latency SLOs with explicit unknown evidence."""
import math
import random
import re

from bench_metrics import rank
from bulk_json import MAX_DEPTH, digest

IDENTITY_FIELDS = ("checkpoint", "tokenizer", "template", "precision", "hardware", "ranks")
SLO_FIELDS = ("ttft_ms", "tpot_ms", "e2e_ms")
_HEX64 = re.compile(r"[0-9a-f]{64}")
_MAX_CONFIG_DEPTH = min(MAX_DEPTH, 128) - 1


def _finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _nonneg(value):
    return _finite(value) and value >= 0


def _pos(value):
    return _finite(value) and value > 0


def _valid_limits(limits):
    if not isinstance(limits, dict) or any(k not in SLO_FIELDS for k in limits):
        raise ValueError("SLO thresholds must name ttft_ms, tpot_ms or e2e_ms")
    if all(v is None for v in limits.values()):
        raise ValueError("at least one SLO threshold is required")
    if any(v is not None and not _pos(v) for v in limits.values()):
        raise ValueError("SLO thresholds must be finite and positive")


def _check_tree_depth(root, max_level: int = _MAX_CONFIG_DEPTH):
    stack = [(root, 0, False)]
    active = set()
    while stack:
        node, level, leaving = stack.pop()
        if leaving:
            active.discard(id(node))
            continue
        if level > max_level:
            raise ValueError("JSON nesting limit")
        if isinstance(node, (dict, list, tuple)):
            node_id = id(node)
            if node_id in active:
                raise ValueError("cyclic structure in config")
            active.add(node_id)
            stack.append((node, level, True))
            if isinstance(node, dict):
                for key, val in node.items():
                    stack.append((val, level + 1, False))
                    stack.append((key, level + 1, False))
            else:
                for item in node:
                    stack.append((item, level + 1, False))


def _rate(total, elapsed):
    try:
        value = total / elapsed
    except OverflowError:
        raise ValueError("elapsed workload time overflows rate") from None
    if not math.isfinite(value):
        raise ValueError("elapsed workload time overflows rate")
    return value


def identity(value):
    if not isinstance(value, dict) or any(k not in value for k in IDENTITY_FIELDS):
        raise ValueError("identity must name checkpoint, tokenizer, template, precision, hardware and ranks")
    for field in IDENTITY_FIELDS[:-1]:
        text = value[field]
        if not isinstance(text, str) or not text.strip() or any(ord(c) < 32 or ord(c) == 127 for c in text):
            raise ValueError("identity declarations must be nonempty; ranks must be a positive integer")
        try:
            text.encode("utf-8", errors="strict")
        except UnicodeEncodeError as exc:
            raise ValueError("identity declarations must be valid UTF-8") from exc
    if type(value["ranks"]) is not int or not 1 <= value["ranks"] <= 1024:
        raise ValueError("identity declarations must be nonempty; ranks must be a positive integer")
    return value


def schedule(count, mode="fixed", rate=1.0, seed=0, explicit=None):
    if type(count) is not int or not 1 <= count <= 100_000:
        raise ValueError("request count must be 1..100000")
    if mode == "explicit":
        offsets = explicit
        if not isinstance(offsets, list) or len(offsets) != count:
            raise ValueError("explicit arrivals must match input length")
    elif mode in ("fixed", "poisson"):
        if not _pos(rate) or rate > 1_000_000:
            raise ValueError("arrival rate must be finite and 0 < rate <= 1000000")
        if type(seed) is not int:
            raise ValueError("seed must be an integer")
        rng, offsets = random.Random(seed), [0.0]
        for i in range(1, count):
            nxt = i / rate if mode == "fixed" else offsets[-1] + rng.expovariate(rate)
            if not _nonneg(nxt) or nxt > 86400:
                raise ValueError("arrivals must be finite, ordered, nonnegative and within 24 hours")
            offsets.append(nxt)
    else:
        raise ValueError("unknown arrival mode")
    if any(not _nonneg(v) or v > 86400 for v in offsets) \
            or any(b < a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("arrivals must be finite, ordered, nonnegative and within 24 hours")
    return [float(v) for v in offsets]


def thresholds(ttft=None, tpot=None, e2e=None):
    values = {"ttft_ms": ttft, "tpot_ms": tpot, "e2e_ms": e2e}
    _valid_limits(values)
    return values


def eligible(row):
    return isinstance(row, dict) and row.get("complete") is True and row.get("error") is None \
        and row.get("completion") in ("finished", "truncated") \
        and type(row.get("tokens")) is int and row["tokens"] > 0 \
        and _nonneg(row.get("ttft_ms"))


def passes(row, limits):
    _valid_limits(limits)
    if not eligible(row):
        return False
    return all(v is None or (_nonneg(row.get(k)) and row[k] <= v)
               for k, v in limits.items())


def summarize(rows, elapsed, limits, interrupted=False):
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not _pos(elapsed):
        raise ValueError("elapsed workload time must be positive")
    if type(interrupted) is not bool:
        raise ValueError("interrupted must be a boolean")
    _valid_limits(limits)
    succeeded = [row for row in rows if eligible(row)]
    if any(not _finite(row["tokens"]) for row in succeeded):
        raise ValueError("token count overflows float")
    qualified = [row for row in rows if passes(row, limits)]
    latencies = {}
    for metric in ("ttft_ms", "tpot_ms", "e2e_ms", "dispatch_lag_ms"):
        values = sorted(row[metric] for row in succeeded if _nonneg(row.get(metric)))
        latencies[metric] = {"count": len(values), "p50": rank(values, 0.5), "p95": rank(values, 0.95),
                             "p99": rank(values, 0.99), "max": max(values) if values else None}
    return {"offered": len(rows), "completed_with_evidence": len(succeeded),
            "failed_or_unverified": len(rows) - len(succeeded),
            "overloaded": sum(isinstance(row, dict) and row.get("error") == "client_overload" for row in rows),
            "slo_passed": len(qualified), "slo_fraction": len(qualified) / len(rows) if rows else 0,
            "elapsed_s": elapsed, "interrupted": interrupted,
            "request_goodput_per_s": None if interrupted else _rate(len(qualified), elapsed),
            "token_goodput_per_s": None if interrupted else _rate(sum(row["tokens"] for row in qualified), elapsed),
            "completed_tokens_per_s": None if interrupted else _rate(sum(row["tokens"] for row in succeeded), elapsed),
            "latencies": latencies}


def workload_key(input_sha, offsets, config):
    if not isinstance(input_sha, str) or not _HEX64.fullmatch(input_sha):
        raise ValueError("input_sha must be a 64-character lowercase hex digest")
    if not isinstance(offsets, list) or not offsets:
        raise ValueError("offsets must be a nonempty list")
    schedule(len(offsets), "explicit", explicit=offsets)
    if not isinstance(config, dict):
        raise ValueError("config must be a dict")
    _check_tree_depth(config)
    return digest({"input_sha256": input_sha, "arrivals_s": offsets, "config": config})
