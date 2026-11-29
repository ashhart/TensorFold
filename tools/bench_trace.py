#!/usr/bin/env python3
"""Replay fixed, Poisson or explicit request arrivals and retain every overload, failure and joint-SLO result."""
import argparse
import hashlib
import os
import signal
import sys
import threading
from pathlib import Path

from bench_auth import read_api_key
from bench_trace_run import run, validate
from bench_trace_slo import identity, schedule, summarize, thresholds, workload_key
from bulk_http import Client
from bulk_json import dumps, loads, origin
from bulk_store import Plan

CLIENT_FILES = ("bench_trace.py", "bench_trace_run.py", "bench_trace_slo.py", "bulk_http.py", "bulk_json.py",
                "bulk_store.py", "bench_stream.py", "bench_evidence.py", "bench_metrics.py")


def client_hash():
    h = hashlib.sha256()
    for name in CLIENT_FILES:
        h.update(name.encode() + b"\0" + Path(__file__).with_name(name).read_bytes() + b"\0")
    return h.hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base_url")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--identity", type=Path, required=True)
    p.add_argument("--arrival", choices=("fixed", "poisson", "explicit"), default="fixed")
    p.add_argument("--arrivals", type=Path)
    p.add_argument("--rate", type=float, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-inflight", type=int, default=8)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--max-response-bytes", type=int, default=2 * 1024 * 1024)
    p.add_argument("--ttft-ms", type=float)
    p.add_argument("--tpot-ms", type=float)
    p.add_argument("--e2e-ms", type=float)
    p.add_argument("--api-key-env")
    return p


def read_small(path):
    with path.open("rb") as f:
        raw = f.read(4 * 1024 * 1024 + 1)
    if len(raw) > 4 * 1024 * 1024:
        raise ValueError("configuration exceeds 4 MiB")
    return loads(raw)


def main(argv=None):
    p, plan, client, output = parser(), None, None, None
    args = p.parse_args(argv)
    key = read_api_key(p, args.api_key_env)
    old_handlers = {}
    try:
        base = origin(args.base_url)
        limits = thresholds(args.ttft_ms, args.tpot_ms, args.e2e_ms)
        declared = identity(read_small(args.identity))
        if not 1 <= args.max_inflight <= 64 or (args.arrival == "explicit") != (args.arrivals is not None):
            raise ValueError("invalid concurrency or arrivals selection")
        plan = Plan(args.input, args.output.resolve().parent)
        validate(plan)
        offsets = schedule(plan.count, args.arrival, args.rate, args.seed,
                           read_small(args.arrivals) if args.arrivals else None)
        output = args.output.open("xb")
        client = Client(base, key, timeout=args.timeout, max_bytes=args.max_response_bytes)
        stop = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, lambda *_: stop.set())
        config = {"max_inflight": args.max_inflight, "timeout_s": args.timeout,
                  "max_response_bytes": args.max_response_bytes, "slo": limits, "client_sha256": client_hash()}
        rows, elapsed, interrupted = run(client, plan, offsets, args.max_inflight, stop)
        report = {"schema": "tensorfold.trace.v1", "origin": base, "identity": declared,
                  "identity_evidence": "user_declaration_not_server_attestation", "input_sha256": plan.sha256,
                  "workload_sha256": workload_key(plan.sha256, offsets, config), "arrivals_s": offsets,
                  "config": config, "rows": rows, "summary": summarize(rows, elapsed, limits, interrupted)}
        output.write(dumps(report) + b"\n")
        output.flush()
        os.fsync(output.fileno())
        print(f"offered={len(rows)} slo_passed={report['summary']['slo_passed']} "
              f"failed_or_unverified={report['summary']['failed_or_unverified']} interrupted={interrupted}")
        return 130 if interrupted else 1 if report["summary"]["failed_or_unverified"] else 0
    except (ValueError, OSError, UnicodeError, RecursionError) as exc:
        print(f"trace failed: {type(exc).__name__}; check input, identity, bounds and endpoint", file=sys.stderr)
        return 2
    finally:
        for sig, old in old_handlers.items():
            signal.signal(sig, old)
        if client is not None:
            client.cancel()
        if output is not None:
            output.close()
        if plan is not None:
            plan.close()


if __name__ == "__main__":
    sys.exit(main())
