import argparse
import concurrent.futures
import hashlib
import json
import math
import statistics
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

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


def _whole(value, message):
    if type(value) is not int or value < 0:
        raise ValueError(message)
    return value


def _finite_nonneg(value, message):
    if type(value) not in (int, float):
        raise ValueError(message)
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not math.isfinite(numeric) or numeric < 0:
        raise ValueError(message)
    return numeric


def _same_typed(left, right):
    stack = [(left, right)]
    while stack:
        a, b = stack.pop()
        if type(a) is not type(b):
            return False
        if isinstance(a, dict):
            if a.keys() != b.keys():
                return False
            for k in a:
                stack.append((a[k], b[k]))
        elif isinstance(a, list):
            if len(a) != len(b):
                return False
            stack.extend(zip(a, b))
        elif a != b:
            return False
    return True


def _cached_tokens(reply, message):
    if type(reply) is not dict:
        raise ValueError(message)
    usage = reply.get("usage")
    if type(usage) is not dict:
        raise ValueError(message)
    details = usage.get("prompt_tokens_details")
    if type(details) is not dict or "cached_tokens" not in details:
        raise ValueError(message)
    return _whole(details["cached_tokens"], message)


def verify(control, group):
    if type(control) is not dict or type(group) is not dict:
        raise ValueError("Invalid burst group")
    phase = group.get("phase")
    if not isinstance(phase, str) or not phase:
        raise ValueError("Missing burst phase")
    ref = control.get("replies")
    replies = group.get("replies")
    if not isinstance(ref, list) or not isinstance(replies, list) or not ref or len(ref) != len(replies):
        raise ValueError("Missing agents")
    for baseline, reply in zip(ref, replies):
        if type(baseline) is not dict or type(reply) is not dict:
            raise ValueError("Invalid reply entry")
        for key in ("item", "request_sha", "reply_sha", "ids", "finish"):
            if key not in baseline or key not in reply:
                raise ValueError(f"Missing reply field {key}")
            if not _same_typed(baseline[key], reply[key]):
                raise ValueError(f"{phase} changed {key} on item {reply['item']}")
        base_usage = baseline.get("usage")
        reply_usage = reply.get("usage")
        if type(base_usage) is not dict or type(reply_usage) is not dict:
            raise ValueError("Missing usage accounting")
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            base_val = _whole(base_usage.get(key), f"Invalid usage {key}")
            reply_val = _whole(reply_usage.get(key), f"Invalid usage {key}")
            if base_val != reply_val:
                raise ValueError(f"Changed usage {key}")
        if not _same_typed(base_usage.get("completion_tokens_details"), reply_usage.get("completion_tokens_details")):
            raise ValueError("Changed usage completion_tokens_details")
        if _cached_tokens(baseline, "Invalid control cached_tokens") != 0:
            raise ValueError("Control unexpectedly reused state")
        _cached_tokens(reply, "Invalid reply cached_tokens")


def capture(path, args, items, trial, phase, startup=0):
    if not isinstance(items, list) or not items:
        raise ValueError("Missing benchmark items")
    paid = client.preload(path, items[0], args.rows) if phase == "prepared" else None
    if paid is not None:
        if type(paid) is not dict:
            raise ValueError("Invalid preload result")
        setup = _finite_nonneg(paid.get("seconds"), "Invalid preload duration")
    else:
        setup = 0
    count = 1 if phase == "control" else len(items)
    barrier = threading.Barrier(count)
    start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(count) as pool:
        replies = list(pool.map(lambda item: client.measure(path, item, args.rows, barrier), items))
    wall = time.monotonic() - start
    group = {"phase": phase, "trial": trial, "startup": startup, "wall": wall, "preload": paid, "replies": replies}
    hits = [_cached_tokens(r, "Invalid reply cached_tokens") for r in replies]
    firsts = [_finite_nonneg(r.get("first"), "Invalid first-token latency") for r in replies]
    first = statistics.median(firsts)
    print(phase, "reused", hits, f"median first {first:.3f}s, group {wall:.3f}s, preparation {setup:.3f}s", flush=True)
    return group


def run(args, root, log, output):
    def record(obj):
        print(json.dumps(obj, allow_nan=False), file=output, flush=True)

    items = [11, 47, 53, 82] if args.agents == 4 and args.rows == 90 else [
        ((2*i+1)*args.rows)//(2*args.agents) for i in range(args.agents)]
    record({"executable": fingerprint(args.exe), "model": args.model.name, "revision": args.revision,
            "backend": args.backend, "variant": args.variant, "context": args.context, "lanes": args.lanes,
            "items": items, "rows": args.rows, "trials": args.trials, "cache_gib": args.cache, "disk_gib": args.disk})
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
                            _cached_tokens(r, "Invalid reply cached_tokens") > 0 for r in group["replies"]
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
    if not args.revision.strip():
        p.error("A non-empty revision is required")
    if not 2 <= args.agents <= min(128, args.rows) or min(args.lanes, args.context, args.trials, args.startup) < 1:
        p.error("Need 2–128 distinct agents, enough rows and positive limits")
    if not 0 < args.cache < 2**16 or not 0 < args.disk < 2**16:
        p.error("A finite positive cache and disk budget are required")
    args.out.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="tfb-", dir="/tmp") as d, \
            (args.out/"run.log").open("xb") as log, (args.out/"groups.jsonl").open("x") as output:
        run(args, Path(d), log, output)


if __name__ == "__main__":
    main()
