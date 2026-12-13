import argparse
import concurrent.futures
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import threading
import time

import bench_burst_client as client


def fingerprint(path):
    sha = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


@contextmanager
def server(args, root, store, log):
    path = root / "burst.sock"
    cmd = [str(args.exe.resolve()), "serve", str(args.model.resolve()), "--unix-socket", str(path),
           "--name", "burst", "--parallel", str(args.lanes), "--context", str(args.context),
           "--temperature", "0", "--no-thinking", "--no-drafts"]
    if args.variant:
        cmd.extend(["--variant", args.variant])
    if args.backend:
        cmd.extend(["--backend", args.backend])
    if store is None:
        cmd.extend(["--prompt-cache-gib", "0", "--spill-gib", "0"])
    else:
        cmd.extend(["--prompt-cache-gib", str(args.cache), "--learn-conversations",
                    "--learn-dir", str(store), "--learn-gib", str(args.disk),
                    "--learn-daily-gib", str(2*args.disk)])
    start = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    try:
        while proc.poll() is None and time.monotonic() - start < args.startup:
            try:
                client.exchange(path, "/health", receive=lambda r: r.read(), timeout=2)
            except (OSError, TimeoutError):
                time.sleep(0.1)
                continue
            break
        else:
            raise RuntimeError("Server startup failed, see the run log")
        yield path, time.monotonic()-start
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(45)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise
        path.unlink(missing_ok=True)


def verify(control, group):
    ref = control["replies"]
    if not ref or len(ref) != len(group["replies"]):
        raise ValueError("Missing agents")
    for baseline, reply in zip(ref, group["replies"]):
        for key in ("item", "request_sha", "reply_sha", "ids", "finish"):
            if baseline[key] != reply[key]:
                raise ValueError(f"{group['phase']} changed {key} on item {reply['item']}")
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "completion_tokens_details"):
            if baseline["usage"].get(key) != reply["usage"].get(key):
                raise ValueError(f"Changed usage {key}")
        if baseline["usage"]["prompt_tokens_details"]["cached_tokens"]:
            raise ValueError("Control unexpectedly reused state")


def capture(path, args, items, trial, phase, startup=0):
    paid = client.preload(path, items[0], args.rows) if phase == "prepared" else None
    count = 1 if phase == "control" else len(items)
    barrier = threading.Barrier(count)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        replies = list(pool.map(lambda item: client.measure(path, item, args.rows, barrier), items))
    wall = time.monotonic() - start
    group = dict(phase=phase, trial=trial, startup=startup, wall=wall, preload=paid, replies=replies)
    hits = [r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in replies]
    first = statistics.median(r["first"] for r in replies)
    setup = paid["seconds"] if paid else 0
    print(phase, "reused", hits, "median first %.3fs, group %.3fs, preparation %.3fs" % (first, wall, setup), flush=True)
    return group


def run(args, root, log, output):
    def record(obj):
        print(json.dumps(obj, allow_nan=False), file=output, flush=True)

    items = [11, 47, 53, 82] if args.agents == 4 and args.rows == 90 else [
        ((2*i+1)*args.rows)//(2*args.agents) for i in range(args.agents)]
    record(dict(executable=fingerprint(args.exe), model=args.model.name, revision=args.revision, backend=args.backend,
                variant=args.variant, context=args.context, lanes=args.lanes, items=items, rows=args.rows,
                trials=args.trials, cache_gib=args.cache, disk_gib=args.disk))
    with server(args, root, None, log) as (path, startup):
        control = capture(path, args, items, 0, "control", startup)
        record(control)
        verify(control, control)
    for i in range(args.trials):
        with tempfile.TemporaryDirectory(dir=root) as folder:
            store = Path(folder)
            phases = ["reopened", "prepared"] if i % 2 == 0 else ["prepared", "reopened"]
            for phase in ["simultaneous", *phases]:
                with server(args, root, store, log) as (path, startup):
                    for label in ([phase, "repeat"] if phase == "simultaneous" else [phase]):
                        group = capture(path, args, items, i+1, label, startup)
                        record(group)
                        verify(control, group)
                        if label in ("prepared", "reopened") and not all(
                            r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in group["replies"]
                        ):
                            raise ValueError(f"{label} failed to resume an agent")


def main():
    p = argparse.ArgumentParser(description="Check exact replies across concurrent agent launches and process restarts")
    p.add_argument("exe", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--backend")
    p.add_argument("--variant")
    p.add_argument("--lanes", type=int, default=2)
    p.add_argument("--context", type=int, default=4096)
    p.add_argument("--rows", type=int, default=90)
    p.add_argument("--agents", type=int, default=4)
    p.add_argument("--trials", type=int, default=3)
    p.add_argument("--cache", type=float, default=1)
    p.add_argument("--disk", type=float, default=1)
    p.add_argument("--startup", type=int, default=180)
    args = p.parse_args()
    if not 2 <= args.agents <= min(128, args.rows) or min(args.lanes, args.context, args.trials, args.startup) < 1:
        p.error("Need 2–128 distinct agents, enough rows and positive limits")
    if not 0 < args.cache < 2**16 or not 0 < args.disk < 2**16:
        p.error("A finite positive cache and disk budget are required")
    args.out.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="tfb-", dir="/tmp") as d:
        with (args.out/"run.log").open("xb") as log, (args.out/"groups.jsonl").open("x") as output:
            run(args, Path(d), log, output)


if __name__ == "__main__":
    main()
