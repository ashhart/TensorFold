import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import time

import bench_burst_client as client
import bench_cache_pool as bench
import cache_pool


def competing(a, b):
    msg = {"role": "user", "content": "List every integer from 100 to 300 in order, separated by commas."}
    body = json.dumps(dict(model="test4b", messages=[msg], max_tokens=96, temperature=0,
                           stream=True, return_token_ids=True,
                           stream_options=dict(tensorfold_token_stream_version=1, include_usage=True))).encode()
    start = time.monotonic()
    arrivals = []
    pending = None

    def timed(response):
        nonlocal pending
        for line in response:
            if line.startswith(b"data: {"):
                chunk = json.loads(line[6:])
                if chunk.get("object") == "tensorfold.token.chunk" and chunk["token_ids"]:
                    arrivals.append(time.monotonic())
                    if chunk["offset"] + len(chunk["token_ids"]) >= 5 and pending is None:
                        pending = workers.submit(bench.request, b, "b", "contender")
            yield line

    with ThreadPoolExecutor(1) as workers:
        result = client.exchange(a[1], "/v1/chat/completions", body,
                                 lambda response: client.parse(timed(response), start))
        elapsed = time.monotonic() - start
        if pending is None or len(arrivals) < 6:
            raise ValueError("Stream ended before the second request joined")
        ids = result["ids"]
        bench.record(event="reply", phase="active", server="a", seconds=elapsed, ids=ids,
                     usage=result["usage"], first=result["first"], finish=result["finish"],
                     worst_gap=max(y-x for x, y in zip(arrivals, arrivals[1:])), request_sha=client.digest(body),
                     token_sha256=client.digest(json.dumps(ids).encode()),
                     text_sha256=client.digest(result["text"].encode()))
        pending.result()


def stress(args, root):
    pool = root / "pool" if args.shared else None
    if pool:
        cache_pool.initialize(pool, 192, 64, 16)
    bench.record(event="setup", binary=bench.fingerprint(args.exe), variants=args.variants, shared=args.shared,
                 total_mib=192)
    with ExitStack() as stack:
        def launch(name, index):
            return stack.enter_context(bench.server(args, root, pool, name, args.variants[index]))

        a, b = launch("a", 0), launch("b", 1)
        bench.ready(a, "a")
        bench.ready(b, "b")
        bench.sample(pool, "opened", 128)
        bench.request(a, "a", "first")
        time.sleep(0.4)
        competing(a, b)
        bench.request(a, "a", "protected")
        time.sleep(0.4)
        bench.sample(pool, "before-exit")
        a[0].kill()
        a[0].wait(timeout=30)
        a[1].unlink(missing_ok=True)
        bench.sample(pool, "after-exit", 64)
        a = launch("a", 0)
        bench.ready(a, "reopened")
        bench.sample(pool, "restarted", 128)
        bench.request(a, "a", "restored")
        bench.request(a, "a", "changed", bench.LEDGER.replace("item 1 has 7 units.", "item 1 has 8 units."))
        bench.request(b, "b", "after-recovery")
    bench.sample(pool, "closed", 0)


def main():
    cli = argparse.ArgumentParser(description="Exercise contention and kill only a disposable child server")
    cli.add_argument("exe", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("logs", type=Path)
    cli.add_argument("--shared", action="store_true")
    cli.add_argument("--variants", nargs=2, default=["bit217", "bit245"])
    args = cli.parse_args()
    args.logs.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="tfstress-", dir="/tmp") as tmp:
        stress(args, Path(tmp))


if __name__ == "__main__":
    main()
