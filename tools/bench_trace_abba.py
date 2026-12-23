#!/usr/bin/env python3
"""Verify a matched ABBA trace and report SLO goodput alongside total completed throughput."""

import argparse
import hashlib
from pathlib import Path
import sys

from bench_trace import read_small
from bench_trace_compare import _preflight_output, _write_exclusive_atomic, compare, read
from bench_trace_slo import IDENTITY_FIELDS
from bulk_json import digest, dumps

ARMS = ("baseline_first", "candidate_first", "candidate_second", "baseline_second")
METRICS = ("completed_tokens_per_s", "token_goodput_per_s", "request_goodput_per_s", "slo_fraction")


def assert_distinct(paths):
    identities = {(info.st_dev, info.st_ino) for info in (path.stat() for path in paths)}
    if len(identities) != len(paths):
        raise ValueError("each run must have its own retained artifact")


def cache_observation(trace):
    values = []
    for row in trace["rows"]:
        cached, prompt = row.get("cached_tokens"), row.get("prompt_tokens")
        if type(cached) is int and type(prompt) is int and 0 <= cached <= prompt:
            values.append(cached)
    return {"reported_requests": len(values), "cache_hits": sum(value > 0 for value in values),
            "max_cached_tokens": max(values, default=None)}


def marker_observation(log, marker):
    hasher = hashlib.sha256()
    hits = 0
    with log.open("rb") as handle:
        for line in handle:
            hasher.update(line)
            hits += marker in line
    if hits == 0:
        raise ValueError("required runtime marker is absent from a candidate log")
    return {"log_sha256": hasher.hexdigest(), "matching_lines": hits}


def summarize(traces, expected_workload_sha256):
    if not isinstance(expected_workload_sha256, str):
        raise ValueError("expected workload receipt must contain its fingerprint")
    if any(trace["summary"]["failed_or_unverified"] for trace in traces):
        raise ValueError("ABBA requires complete, verified requests in every arm")
    a1, b1, b2, a2 = traces
    cross = [(a1, b1), (a2, b2), (a1, a2)]
    verdicts = [compare(left, right, require_tokens=True, require_reply=True,
                        expected_workload_sha256=expected_workload_sha256) for left, right in cross]
    metrics = {}
    for name in METRICS:
        a = [a1["summary"][name], a2["summary"][name]]
        b = [b1["summary"][name], b2["summary"][name]]
        metrics[name] = {"baseline": a, "candidate": b, "baseline_spread": abs(a[0] - a[1]),
                         "candidate_spread": abs(b[0] - b[1]),
                         "paired_ratios": [verdict["metrics"][name]["ratio"] for verdict in verdicts[:2]],
                         "candidate_range_above_baseline": min(b) > max(a),
                         "candidate_range_below_baseline": max(b) < min(a)}
    return {"schema": "tensorfold.trace_abba.v1", "workload_sha256": expected_workload_sha256,
            "identity": {name: a1["identity"][name] for name in IDENTITY_FIELDS},
            "arms": {arm: {"trace_sha256": digest(trace), "cache": cache_observation(trace),
                           "summary": trace["summary"]} for arm, trace in zip(ARMS, traces, strict=True)},
            "exact_requests_per_comparison": [verdict["reply_equality"]["equal"] for verdict in verdicts],
            "metrics": metrics,
            "limitations": ["observed repeat spreads are descriptive",
                            "configuration and hardware identity are declarations",
                            "response parity does not measure internal logits or cache bytes"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expected_workload", type=Path, help="pre-run workload fingerprint as a JSON string")
    parser.add_argument("traces", type=Path, nargs=4, metavar="TRACE", help="chronological A1 B1 B2 A2 trace files")
    parser.add_argument("--candidate-cache-at-least", type=int, metavar="TOKENS",
                        help="require at least one request at or above this reused-token count in each candidate arm")
    parser.add_argument("--candidate-logs", type=Path, nargs=2, metavar=("B1_LOG", "B2_LOG"))
    parser.add_argument("--require-candidate-marker", help="literal runtime event required in each candidate log")
    parser.add_argument("--output", type=Path, help="write to a new JSON file instead of stdout")
    args = parser.parse_args(argv)
    if bool(args.candidate_logs) != bool(args.require_candidate_marker):
        parser.error("--candidate-logs and --require-candidate-marker must be supplied together")
    if args.candidate_cache_at_least is not None and args.candidate_cache_at_least < 1:
        parser.error("--candidate-cache-at-least must be positive")

    try:
        logs = args.candidate_logs or []
        assert_distinct(args.traces + logs)
        if args.output:
            _preflight_output(args.output, [args.expected_workload, *args.traces, *logs])
        traces = [read(path) for path in args.traces]
        report = summarize(traces, read_small(args.expected_workload))
        if args.candidate_cache_at_least is not None:
            for arm in ARMS[1:3]:
                maximum = report["arms"][arm]["cache"]["max_cached_tokens"]
                if maximum is None or maximum < args.candidate_cache_at_least:
                    raise ValueError(f"{arm} did not reach the required cache reuse")
            report["candidate_cache_at_least"] = args.candidate_cache_at_least
        if logs:
            marker = args.require_candidate_marker.encode()
            report["candidate_marker"] = {"literal": args.require_candidate_marker,
                                          "per_log": [marker_observation(log, marker) for log in logs]}
        raw = dumps(report) + b"\n"
        if args.output:
            _write_exclusive_atomic(args.output, raw)
        else:
            sys.stdout.buffer.write(raw)
        return 0
    except (OSError, ValueError, OverflowError, RecursionError, TypeError, KeyError) as error:
        print(f"ABBA comparison refused: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
