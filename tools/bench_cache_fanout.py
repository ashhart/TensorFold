from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import argparse
from pathlib import Path
import json
import statistics
import tempfile
import threading
import time
import bench_cache_pool as bench
import bench_burst_client as c
import cache_pool


def value(i):
    return (73 * i + 11) % 899 + 100


CODE = "Answer from this Python module. Output the integer only.\n\n" + "".join(
    f"STAGE_{i:03d} = {value(i)}\n" for i in range(120))
QUESTIONS = (17, 43, 75, 96)


def ask(state, index, barrier):
    msg = [{"role": "system", "content": CODE},
           {"role": "user", "content": f"What value does STAGE_{index:03d} have? Just the number."}]
    body = json.dumps(dict(model="test4b", messages=msg, max_tokens=12, temperature=0, stream=True,
                           return_token_ids=True, stream_options=dict(tensorfold_token_stream_version=1,
                                                                    include_usage=True))).encode()
    barrier.wait(timeout=15)
    start = time.monotonic()
    result = c.exchange(state[1], "/v1/chat/completions", body, lambda stream: c.parse(stream, start))
    elapsed = time.monotonic() - start
    text = result.pop("text")
    return dict(event="reply", index=index, correct=text.strip() == str(value(index)), seconds=elapsed,
                token_sha256=c.digest(json.dumps(result["ids"]).encode()), text_sha256=c.digest(text.encode()),
                request_sha=c.digest(body), **result)


def bench_group(servers, name, phase, simultaneous):
    count = len(QUESTIONS) if simultaneous else 1
    barrier = threading.Barrier(count)
    start = time.monotonic()
    with ThreadPoolExecutor(count) as pool:
        result = list(pool.map(lambda i: ask(servers[name], i, barrier), QUESTIONS))
    wall = time.monotonic() - start
    for row in result:
        bench.record(server=name, phase=f"{phase}-{row['index']}", **row)
    bench.record(event="group", server=name, phase=phase, seconds=wall, correct=sum(x["correct"] for x in result),
                 median_first=statistics.median(x["first"] for x in result), worst_first=max(x["first"] for x in result),
                 prompt=[x["usage"]["prompt_tokens"] for x in result],
                 cached=[x["usage"]["prompt_tokens_details"]["cached_tokens"] for x in result])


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


if __name__ == "__main__":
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
    args = cli.parse_args()
    if args.rounds < 1 or not 0 < args.first_mib < args.fixed_total_mib:
        cli.error("Use positive budgets and at least one round")
    if args.shared and (args.fixed_total_mib != 192 or args.first_mib != 112):
        cli.error("Fixed shares only apply without --shared")
    args.logs.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="tffan-", dir="/tmp") as tmp:
        exercise(args, Path(tmp))
