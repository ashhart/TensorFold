#!/usr/bin/env python3
"""Run OpenAI-style JSONL through a local or explicitly selected server, with bounded concurrency and verified resume."""
import argparse
import concurrent.futures
import sys
import time
from pathlib import Path

from bench_auth import read_api_key
from bulk_http import Client
from bulk_json import origin
from bulk_store import Ledger, Plan


def execute(client, item):
    started = time.perf_counter()
    try:
        return client.post(item["url"], item["body"]), None, time.perf_counter() - started
    except Exception as exc:
        return None, {"code": type(exc).__name__, "message": "request failed; no automatic retry"}, \
            time.perf_counter() - started


def run(plan, ledger, client, concurrency):
    """Keep at most concurrency outstanding results, including completions waiting for an earlier row."""
    if not 1 <= concurrency <= 64:
        raise ValueError("concurrency must be 1..64")
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=concurrency)
    pending, next_submit = {}, ledger.count
    try:
        while ledger.count < plan.count:
            while next_submit < min(plan.count, ledger.count + concurrency):
                _, item = plan.row(next_submit)
                pending[next_submit] = pool.submit(execute, client, item)
                next_submit += 1
            index = ledger.count
            response, error, elapsed = pending.pop(index).result()
            ledger.append(index, response, error, elapsed)
    except BaseException:
        client.cancel()
        for future in pending.values():
            future.cancel()
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base_url")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--timeout", type=float, default=120)
    p.add_argument("--max-response-bytes", type=int, default=2 * 1024 * 1024)
    p.add_argument("--api-key-env")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--repair-tail", action="store_true")
    return p


def main(argv=None):
    p, plan, ledger, client = parser(), None, None, None
    args = p.parse_args(argv)
    key = read_api_key(p, args.api_key_env)
    try:
        if not 1 <= args.concurrency <= 64 or args.repair_tail and not args.resume:
            raise ValueError("concurrency must be 1..64; repair-tail requires resume")
        base = origin(args.base_url)
        plan = Plan(args.input, args.output.resolve().parent)
        if plan.count and not args.resume:
            client = Client(base, key, timeout=args.timeout, max_bytes=args.max_response_bytes)
        ledger = Ledger(args.output, plan, base, key, args.max_response_bytes, args.resume, args.repair_tail)
        resumed = ledger.count
        if resumed < plan.count:
            client = client or Client(base, key, timeout=args.timeout, max_bytes=args.max_response_bytes)
            run(plan, ledger, client, args.concurrency)
        print(f"committed={ledger.count} resumed={resumed} failed={ledger.failed}")
        return int(ledger.failed > 0)
    except KeyboardInterrupt:
        print("interrupted; only the committed prefix is resumable", file=sys.stderr)
        return 130
    except (OSError, ValueError, UnicodeError, RecursionError) as exc:
        print(f"bulk failed: {type(exc).__name__}; validate input, output binding and bounds", file=sys.stderr)
        return 2
    finally:
        if client is not None:
            client.cancel()
        if ledger is not None:
            ledger.close()
        if plan is not None:
            plan.close()


if __name__ == "__main__":
    sys.exit(main())
