"""Prompt/TTFT rate, ITL, TPOT and round gaps from streamed chunk arrivals; docs/cache-benchmarks.md defines each."""
import math
import statistics
import sys

from bench_evidence import count

# Old receipt keys still written beside their replacements, so readers of older receipts keep working.
DEPRECATED = {"prefill_tps": "prompt_ttft_tps", "aggregate_prefill_tps": "aggregate_prompt_ttft_tps"}
NOTE = {old: f"deprecated: same value as {new}; prompt tokens over client TTFT, not the engine's prefill time"
        for old, new in DEPRECATED.items()}


def rank(sorted_values: list[float], q: float) -> float | None:
    """Nearest-rank percentile of an ascending list (None for an empty one)."""
    if not sorted_values:
        return None
    return sorted_values[max(0, math.ceil(len(sorted_values) * q) - 1)]


def arrivals(run: dict) -> list[float] | None:
    """A reply's output chunk arrivals (every output kind); older run dicts without them give their text pieces."""
    if not isinstance(run, dict):
        return None
    if "output_times" in run:
        times = run["output_times"]
        return times if isinstance(times, (list, tuple)) else None
    pieces = run.get("pieces")
    if pieces is None:
        return []
    if not isinstance(pieces, (list, tuple)):
        return None
    out = []
    for piece in pieces:
        if not isinstance(piece, (list, tuple)) or not piece:
            return None
        out.append(piece[0])
    return out


# A timing value is an int or float (not bool) within float range; NaN, infinity and larger ints are refused.
def _finite(value) -> bool:
    return type(value) in (int, float) and abs(value) <= sys.float_info.max


def _ratio(num, den) -> float | None:
    if not _finite(num) or not _finite(den) or den <= 0:
        return None
    try:
        value = num / den
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _mean(values: list[float]) -> float | None:
    if not values or any(not _finite(v) for v in values):
        return None
    try:
        value = statistics.fmean(values)
    except (OverflowError, statistics.StatisticsError):
        return None
    return value if math.isfinite(value) else None


def _sum_div(values: list[float], den) -> float | None:
    if not values or not _finite(den) or den <= 0 or any(not _finite(v) for v in values):
        return None
    try:
        total = math.fsum(v / den for v in values)
    except OverflowError:
        return None
    return total if math.isfinite(total) else None


def samples(run: dict) -> tuple[list[float], bool] | None:
    """A reply's chunk gaps in ms and whether each chunk is known to hold one token; None when unmatched."""
    if not isinstance(run, dict) or run.get("complete") is not True:
        return None
    times, n = arrivals(run), count(run.get("tokens"))
    if times is None or n is None or n < 2 or len(times) < 2 or len(times) > n:
        return None
    if any(not _finite(t) for t in times) or any(b < a for a, b in zip(times, times[1:])):
        return None
    gaps = [(b - a) * 1000 for a, b in zip(times, times[1:])]
    if any(not _finite(g) for g in gaps):
        return None
    return gaps, len(times) == n


def summary(itl: list[float], gaps: list[float], tokens: int, chunks: int, spans: int) -> dict:
    """Token ITL/TPOT (ms; known only where every chunk held one token), chunk-level round gaps and estimates."""
    itl, gaps = sorted(itl), sorted(gaps)
    itl_mean = _mean(itl)
    return {"itl_mean_ms": itl_mean, "itl_p50_ms": rank(itl, 0.5),
            "itl_p95_ms": rank(itl, 0.95), "tpot_ms": itl_mean,
            "chunk_tpot_estimate_ms": _sum_div(gaps, spans) if gaps and spans else None,
            "round_gap_p50_ms": rank(gaps, 0.5), "round_gap_p95_ms": rank(gaps, 0.95),
            "round_gap_mean_ms": _mean(gaps),
            "tokens_per_chunk": _ratio(tokens, chunks) if chunks else None}


def prompt_ttft_tps(run: dict) -> float | None:
    """prompt_tokens / client TTFT of a cold request (not engine prefill time); None for a reused or unverified one."""
    if not isinstance(run, dict) or run.get("cache_state") != "cold":
        return None
    prompt, ttft = count(run.get("prompt_tokens")), run.get("ttft_s")
    if not prompt:
        return None
    return _ratio(prompt, ttft)


def request(run: dict) -> dict:
    """One request's figures (None where its stream does not support them)."""
    rate = prompt_ttft_tps(run)
    out = {"prompt_ttft_tps": rate, "prefill_tps": rate, "token_timing": None, **summary([], [], 0, 0, 0)}
    got = samples(run)
    if got is not None:
        gaps, per_token = got
        out.update(token_timing="token" if per_token else "chunk",
                   **summary(gaps if per_token else [], gaps, run["tokens"], len(gaps) + 1, run["tokens"] - 1))
    return out


def pooled(runs: list[dict]) -> dict:
    """Every measurable stream's samples together (token ITL from one-token-a-chunk streams), and the aggregate rate."""
    runs = runs if isinstance(runs, (list, tuple)) else []
    itl, gaps, tokens, chunks, spans, timed, token_timed = [], [], 0, 0, 0, 0, 0
    for r in runs:
        got = samples(r)
        if got is None:
            continue
        itl += got[0] if got[1] else []
        gaps += got[0]
        tokens += r["tokens"]
        chunks += len(got[0]) + 1
        spans += r["tokens"] - 1
        timed += 1
        token_timed += got[1]
    out = {"streams_timed": timed, "streams_token_timed": token_timed, **summary(itl, gaps, tokens, chunks, spans),
           "aggregate_prompt_ttft_tps": None}
    cold = [r for r in runs if prompt_ttft_tps(r) is not None and _finite(r.get("first"))
            and _finite(r.get("sent"))]
    if cold and len(cold) == len(runs):
        span = max(r["first"] for r in cold) - min(r["sent"] for r in cold)
        out["aggregate_prompt_ttft_tps"] = _ratio(sum(r["prompt_tokens"] for r in cold), span)
    out["aggregate_prefill_tps"] = out["aggregate_prompt_ttft_tps"]
    return out
