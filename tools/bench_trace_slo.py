"""Deterministic arrival schedules and joint client-observed latency SLOs with explicit unknown evidence."""
import math
import random

from bench_metrics import rank
from bulk_json import digest

IDENTITY_FIELDS = ("checkpoint", "tokenizer", "template", "precision", "hardware", "ranks")


def identity(value):
    if not isinstance(value, dict) or any(k not in value for k in IDENTITY_FIELDS):
        raise ValueError("identity must name checkpoint, tokenizer, template, precision, hardware and ranks")
    if any(not isinstance(value[k], str) or not value[k].strip() for k in IDENTITY_FIELDS[:-1]) \
            or type(value["ranks"]) is not int or not 1 <= value["ranks"] <= 1024:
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
        if type(rate) not in (int, float) or not math.isfinite(rate) or not 0 < rate <= 1_000_000:
            raise ValueError("arrival rate must be finite and 0 < rate <= 1000000")
        rng, offsets = random.Random(seed), [0.0]
        for i in range(1, count):
            offsets.append(i / rate if mode == "fixed" else offsets[-1] + rng.expovariate(rate))
    else:
        raise ValueError("unknown arrival mode")
    if any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 86400 for v in offsets) \
            or any(b < a for a, b in zip(offsets, offsets[1:])):
        raise ValueError("arrivals must be finite, ordered, nonnegative and within 24 hours")
    return [float(v) for v in offsets]


def thresholds(ttft=None, tpot=None, e2e=None):
    values = {"ttft_ms": ttft, "tpot_ms": tpot, "e2e_ms": e2e}
    if all(v is None for v in values.values()):
        raise ValueError("at least one SLO threshold is required")
    if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v) or v <= 0)
           for v in values.values()):
        raise ValueError("SLO thresholds must be finite and positive")
    return values


def eligible(row):
    return row.get("complete") is True and row.get("error") is None \
        and row.get("completion") in ("finished", "truncated") \
        and type(row.get("tokens")) is int and row["tokens"] > 0 \
        and type(row.get("ttft_ms")) in (int, float) and math.isfinite(row["ttft_ms"]) and row["ttft_ms"] >= 0


def passes(row, limits):
    if not eligible(row):
        return False
    return all(v is None or type(row.get(k)) in (int, float) and math.isfinite(row[k]) and 0 <= row[k] <= v
               for k, v in limits.items())


def summarize(rows, elapsed, limits, interrupted=False):
    if type(elapsed) not in (int, float) or not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError("elapsed workload time must be positive")
    succeeded = [row for row in rows if eligible(row)]
    qualified = [row for row in rows if passes(row, limits)]
    latencies = {}
    for metric in ("ttft_ms", "tpot_ms", "e2e_ms", "dispatch_lag_ms"):
        values = sorted(row[metric] for row in succeeded
                        if type(row.get(metric)) in (int, float) and math.isfinite(row[metric]))
        latencies[metric] = {"count": len(values), "p50": rank(values, 0.5), "p95": rank(values, 0.95),
                             "p99": rank(values, 0.99), "max": max(values) if values else None}
    return {"offered": len(rows), "completed_with_evidence": len(succeeded),
            "failed_or_unverified": len(rows) - len(succeeded),
            "overloaded": sum(row.get("error") == "client_overload" for row in rows),
            "slo_passed": len(qualified), "slo_fraction": len(qualified) / len(rows) if rows else 0,
            "elapsed_s": elapsed, "interrupted": interrupted,
            "request_goodput_per_s": None if interrupted else len(qualified) / elapsed,
            "token_goodput_per_s": None if interrupted else sum(row["tokens"] for row in qualified) / elapsed,
            "completed_tokens_per_s": None if interrupted else sum(row["tokens"] for row in succeeded) / elapsed,
            "latencies": latencies}


def workload_key(input_sha, offsets, config):
    return digest({"input_sha256": input_sha, "arrivals_s": offsets, "config": config})
