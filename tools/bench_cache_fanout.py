from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import argparse
import json
import math
from pathlib import Path
import statistics
import tempfile
import threading
import time
import bench_cache_pool as bench
import bench_burst_client as c
import cache_pool

_UINT32_LIMIT = 1 << 32


def _finite_nonneg(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    try:
        out = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows float") from exc
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return out


def _nonneg_int(value, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def _valid_uint32_list(values, name: str) -> list[int]:
    if not isinstance(values, list) or any(type(v) is not int or v < 0 or v >= _UINT32_LIMIT for v in values):
        raise ValueError(f"{name} must be a list of uint32 integers")
    return values


def _valid_variant(value: str) -> str:
    if type(value) is not str or not value.strip() or any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        raise ValueError("variant must be a non-empty string without control characters")
    return value


def _safe_median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[mid]
    lo, hi = ordered[mid - 1], ordered[mid]
    return lo + (hi - lo) / 2.0


def value(i):
    return (73 * i + 11) % 899 + 100


CODE = "Answer from this Python module. Output the integer only.\n\n" + "".join(
    f"STAGE_{i:03d} = {value(i)}\n" for i in range(120))
QUESTIONS = (17, 43, 75, 96)


def ask(state, index, barrier):
    index = _nonneg_int(index, "index")
    msg = [{"role": "system", "content": CODE},
           {"role": "user", "content": f"What value does STAGE_{index:03d} have? Just the number."}]
    body = json.dumps(dict(model="test4b", messages=msg, max_tokens=12, temperature=0, stream=True,
                           return_token_ids=True, stream_options=dict(tensorfold_token_stream_version=1,
                                                                    include_usage=True)),
                      allow_nan=False).encode()
    barrier.wait(timeout=15)
    start = time.monotonic()
    raw = c.exchange(state[1], "/v1/chat/completions", body, lambda stream: c.parse(stream, start))
    elapsed = _finite_nonneg(time.monotonic() - start, "elapsed")
    if not isinstance(raw, dict):
        raise ValueError("exchange result must be a dictionary")
    result = dict(raw)
    text = result.pop("text", None)
    if type(text) is not str:
        raise ValueError("reply text must be a string")
    ids = _valid_uint32_list(result.get("ids"), "ids")
    return dict(event="reply", index=index, correct=text.strip() == str(value(index)), seconds=elapsed,
                token_sha256=c.digest(json.dumps(ids, allow_nan=False).encode()), text_sha256=c.digest(text.encode()),
                request_sha=c.digest(body), **result)


def bench_group(servers, name, phase, simultaneous):
    if type(simultaneous) is not bool:
        raise ValueError("simultaneous must be a boolean")
    count = len(QUESTIONS) if simultaneous else 1
    barrier = threading.Barrier(count)
    start = time.monotonic()
    with ThreadPoolExecutor(count) as pool:
        result = list(pool.map(lambda i: ask(servers[name], i, barrier), QUESTIONS))
    wall = _finite_nonneg(time.monotonic() - start, "wall")
    if not result:
        raise ValueError("bench_group produced no results")
    first_vals = []
    prompts = []
    cached = []
    correct_count = 0
    for row in result:
        if not isinstance(row, dict):
            raise ValueError("group row must be a dictionary")
        if type(row.get("correct")) is not bool:
            raise ValueError("group row correct flag must be a boolean")
        correct_count += int(row["correct"])
        first_vals.append(_finite_nonneg(row.get("first"), "first"))
        usage = row.get("usage")
        if not isinstance(usage, dict):
            raise ValueError("group row usage must be a dictionary")
        prompts.append(_nonneg_int(usage.get("prompt_tokens"), "prompt_tokens"))
        details = usage.get("prompt_tokens_details")
        if not isinstance(details, dict):
            raise ValueError("group row prompt_tokens_details must be a dictionary")
        cached.append(_nonneg_int(details.get("cached_tokens"), "cached_tokens"))
        bench.record(server=name, phase=f"{phase}-{row['index']}", **row)
    median_first = _safe_median(first_vals)
    if not math.isfinite(median_first):
        median_first = statistics.median(first_vals)
    bench.record(event="group", server=name, phase=phase, seconds=wall, correct=correct_count,
                 median_first=median_first, worst_first=max(first_vals),
                 prompt=prompts, cached=cached)


def exercise(args, root):
    pool = root / "pool" if args.shared else None
    if pool:
        cache_pool.initialize(pool, 192, 64, 16)
    bench.record(event="setup", binary=bench.fingerprint(args.exe), variants=args.variants, shared=args.shared,
                 rounds=args.rounds, workload="fanout", serial=args.serial, first_mib=None if pool else args.first_mib,
                 total_mib=192 if pool else args.fixed_total_mib)
    with ExitStack() as stack:
        servers = {name: stack.enter_context(bench.server(args, root, pool, name, variant))
                   for name, variant in zip(("a", "b"), args.variants)}
        for name, state in servers.items():
            bench.ready(state, name)
        bench.sample(pool, "opened", 128)
        for i in range(args.rounds):
            for name in servers:
                phase = f"{i}-{name}"
                bench_group(servers, name, phase, not args.serial)
                time.sleep(0.4)
                bench.sample(pool, phase)
    bench.sample(pool, "closed", 0)


def main(argv: list[str] | None = None):
    cli = argparse.ArgumentParser(description="Four simultaneous exact code lookups on each local Gemma variant")
    cli.add_argument("exe", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("logs", type=Path)
    cli.add_argument("--shared", action="store_true")
    cli.add_argument("--serial", action="store_true")
    cli.add_argument("--variants", nargs=2, default=["bit217", "bit245"])
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--fixed-total-mib", type=int, default=192)
    cli.add_argument("--first-mib", type=int, default=112)
    args = cli.parse_args(argv)
    if args.rounds < 1 or not 0 < args.first_mib < args.fixed_total_mib:
        cli.error("Use positive budgets and at least one round")
    if args.shared and (args.fixed_total_mib != 192 or args.first_mib != 112):
        cli.error("Fixed shares only apply without --shared")
    try:
        args.variants = [_valid_variant(v) for v in args.variants]
    except ValueError as exc:
        cli.error(str(exc))
    if not args.exe.is_file():
        cli.error(f"server binary not found: {args.exe}")
    if not args.model.is_dir():
        cli.error(f"model directory not found: {args.model}")
    if args.shared and not cache_pool.supported():
        cli.error(cache_pool.UNSUPPORTED)
    args.logs.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="tffan-") as tmp:
        exercise(args, Path(tmp))


if __name__ == "__main__":
    main()
