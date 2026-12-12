import argparse
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import bench_burst_client as client
from bench_burst import fingerprint
import cache_pool

POOL = "TENSORFOLD_GEMMA_CACHE_POOL"
LEDGER = ("Here is the complete ledger.\n" + "".join(f"item {i} has {i*7} units.\n" for i in range(124))
          + "What is the item number for 42 units? Explain briefly.")


def record(**fields):
    print(json.dumps(fields), flush=True)


@contextmanager
def server(args, root, pool, name, variant):
    sock = root / f"{name}.sock"
    store = root / f"store-{name}"
    store.mkdir(mode=0o700, exist_ok=True)
    env = dict(os.environ, TMPDIR=str(root))
    env.pop(POOL, None)
    if pool:
        env[POOL] = str(pool)
    first = getattr(args, "first_mib", 96)
    total = getattr(args, "fixed_total_mib", 192)
    budget = 128 if pool else (first if name == "a" else total - first)
    command = [str(args.exe.resolve()), "serve", str(args.model.resolve()), "--unix-socket", str(sock),
               "--name", "test4b", "--backend", "mlx", "--variant", variant, "--parallel", "2",
               "--context", "4096", "--no-thinking", "--no-drafts", "--temperature", "0",
               "--prompt-cache-gib", str(budget / 1024), "--learn-conversations",
               "--learn-dir", str(store), "--learn-gib", "1", "--learn-daily-gib", "2"]
    start = time.monotonic()
    with (args.logs / f"{name}.log").open("ab") as log:
        proc = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        try:
            yield proc, sock, start
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise
            sock.unlink(missing_ok=True)


def ready(server_state, name):
    proc, sock, start = server_state
    while proc.poll() is None and time.monotonic() - start < 180:
        try:
            client.exchange(sock, "/health", receive=lambda r: r.read(), timeout=2)
        except (OSError, RuntimeError):
            time.sleep(0.05)
            continue
        record(event="ready", server=name, seconds=time.monotonic() - start)
        return
    raise RuntimeError(f"Startup failed for {name}, see {name}.log")


def request(state, name, phase, prompt=LEDGER):
    msg = dict(role="user", content=prompt)
    body = json.dumps(dict(model="test4b", messages=[msg], max_tokens=24, temperature=0,
                           stream=False, return_token_ids=True)).encode()
    start = time.monotonic()
    res = client.exchange(state[1], "/v1/chat/completions", body)
    elapsed = time.monotonic() - start
    choice = res["choices"][0]
    ids = res["tensorfold"]["token_ids"]
    usage = res["usage"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    if not ids or len(ids) != usage["completion_tokens"] or not 0 <= cached <= usage["prompt_tokens"]:
        raise ValueError("Incomplete reply")
    record(event="reply", server=name, phase=phase, seconds=elapsed, ids=ids, usage=usage,
           finish=choice["finish_reason"], request_sha=client.digest(body),
           token_sha256=client.digest(json.dumps(ids).encode()),
           text_sha256=client.digest(json.dumps(choice["message"], sort_keys=True).encode()))


def sample(pool, phase, expected=None):
    if pool:
        stat = cache_pool.status(pool)
        record(event="sample", phase=phase, **stat)
        if expected is not None and stat["observed_reserved_mib"] != expected:
            raise ValueError(f"Expected {expected} MiB reserved during {phase}")


def exercise(args, root):
    pool = root / "pool" if args.shared else None
    if pool:
        cache_pool.initialize(pool, 192, 64, 16)
    record(event="setup", binary=fingerprint(args.exe), variants=args.variants, shared=args.shared,
           rounds=args.rounds, total_mib=192, first_mib=None if pool else args.first_mib)
    with ExitStack() as stack:
        servers = {name: stack.enter_context(server(args, root, pool, name, variant))
                   for name, variant in zip(("a", "b"), args.variants)}
        for name, state in servers.items():
            ready(state, name)
        sample(pool, "opened", 128)
        for i in range(args.rounds):
            for name, state in servers.items():
                phase = f"{i}-{name}"
                request(state, name, phase + "-first")
                request(state, name, phase + "-repeat")
                time.sleep(0.32)
                sample(pool, phase)
    sample(pool, "closed", 0)


def main():
    cli = argparse.ArgumentParser(description="Pair of local Gemma servers sharing 192 MiB of snapshot capacity")
    cli.add_argument("exe", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("logs", type=Path, help="Fresh private directory for the two server logs")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--first-mib", type=int, default=96, help="Static share for server A, B gets the rest")
    mode.add_argument("--shared", action="store_true", help="Use one pool instead of two fixed budgets")
    cli.add_argument("--variants", nargs=2, default=["bit217", "bit245"])
    cli.add_argument("--rounds", type=int, default=3)
    args = cli.parse_args()
    if not 1 <= args.first_mib < 192:
        cli.error("Reserve a positive budget for both servers")
    if args.rounds < 1:
        cli.error("Use at least one full round")
    args.logs.mkdir(mode=0o700)
    with tempfile.TemporaryDirectory(prefix="tfpool-", dir="/tmp") as tmp:
        exercise(args, Path(tmp))


if __name__ == "__main__":
    main()
