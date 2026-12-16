"""Full-workload throughput and observed SSE timing without inferring token times from text chunks."""
import math

from bench_evidence import count


def timestamp(value):
    """Only finite, nonnegative numeric timestamps can define an interval."""
    if type(value) not in (int, float):
        return False
    try:
        return value >= 0 and math.isfinite(value)
    except OverflowError:
        return False


def interval(run):
    """A completed request's full client interval, including prefill and final usage delivery."""
    if not isinstance(run, dict):
        return None
    start, end = run.get("sent"), run.get("completed")
    if run.get("complete") is not True or run.get("error"):
        return None
    if not timestamp(start) or not timestamp(end) or end <= start:
        return None
    elapsed = end - start
    if not timestamp(elapsed) or elapsed <= 0:
        return None
    return start, end


def workload(runs):
    """All output tokens over the entire makespan; partial or unverified workloads have no rate."""
    if not isinstance(runs, (list, tuple)):
        raise ValueError("runs must be a sequence")
    valid = [r for r in runs if interval(r) is not None and (count(r.get("tokens")) or 0) > 0]
    out = {"requested_requests": len(runs), "timed_requests": len(valid), "makespan_s": None,
           "end_to_end_tps": None, "timing_valid": False}
    if not runs or len(valid) != len(runs):
        return out
    elapsed = max(r["completed"] for r in runs) - min(r["sent"] for r in runs)
    if not timestamp(elapsed) or elapsed <= 0:
        return out
    try:
        tps = sum(r["tokens"] for r in runs) / elapsed
    except OverflowError:
        return out
    if not timestamp(tps):
        return out
    out.update(makespan_s=elapsed, end_to_end_tps=tps, timing_valid=True)
    return out


def request(run):
    """Observe chunk gaps and request-relative arrival times; a chunk may contain several tokens."""
    out = {"elapsed_s": None, "chunk_offsets_s": None, "chunk_gaps_ms": None}
    bounds = interval(run)
    if bounds is None:
        return out
    start, end = bounds
    out["elapsed_s"] = end - start
    pieces = run.get("pieces")
    if pieces is None:
        pieces = []
    elif not isinstance(pieces, (list, tuple)):
        return out
    arrivals = []
    for piece in pieces:
        if not isinstance(piece, (tuple, list)) or len(piece) != 2:
            return out
        at = piece[0]
        if not timestamp(at) or not start <= at <= end or (arrivals and at < arrivals[-1]):
            return out
        arrivals.append(at)
    out["chunk_offsets_s"] = [at - start for at in arrivals]
    if len(arrivals) < 2:
        return out
    gaps = []
    for left, right in zip(arrivals, arrivals[1:]):
        gap = (right - left) * 1000
        if not timestamp(gap):
            return out
        gaps.append(gap)
    gaps.sort()
    out["chunk_gaps_ms"] = {"count": len(gaps),
                            "p50": gaps[math.ceil(len(gaps) * 0.5) - 1],
                            "p95": gaps[math.ceil(len(gaps) * 0.95) - 1], "max": gaps[-1]}
    return out
