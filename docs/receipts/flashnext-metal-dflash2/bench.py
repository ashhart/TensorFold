import argparse
import fcntl
import hashlib
import json
import os
import pathlib
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request

parser = argparse.ArgumentParser()
parser.add_argument("binary", type=pathlib.Path)
parser.add_argument("output", type=pathlib.Path)
parser.add_argument("arms", nargs="+", choices=["mtp", "bf16", "q4"])
parser.add_argument("--model", required=True, type=pathlib.Path)
parser.add_argument("--drafter", required=True, type=pathlib.Path)
parser.add_argument("--tokens", type=int, default=64)
parser.add_argument("--reps", type=int, default=2)
parser.add_argument("--long", action="store_true")
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
prompts = {
    "prose": "Explain how a public library decides which books to buy. Include a concrete example and a paragraph on the tradeoffs.",
    "code": "Write a Python implementation of an LRU cache with constant-time get and put. Include types and explain how eviction works.",
}
if args.long:
    prompts["ring-wrap"] = ("The library keeps a shelf of records, and each record is updated only after a request is accepted. " * 140
                            + "Based on the text above, describe the purpose of the shelf in three sentences.")

def request(port, endpoint, value=None, timeout=420):
    data = json.dumps(value).encode() if value is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{endpoint}", data,
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()) from exc

def sample(port, prompt, drafted, tokens):
    payload = {
        "model": "flashnext", "messages": [{"role": "user", "content": prompt}],
        "temperature": 0, "enable_thinking": False, "seed": 1234, "max_tokens": tokens,
        "return_token_ids": True, "ignore_eos": True, "draft": drafted, "stream": False,
    }
    start = time.monotonic()
    response = request(port, "/v1/chat/completions", payload)
    runtime = response["tensorfold"]
    ids = runtime["token_ids"]
    assert len(ids) == tokens, runtime
    cached = response["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    assert cached == 0, response["usage"]
    return {"request": payload, "usage": response["usage"], "tensorfold": runtime,
            "speculative": response.get("speculative", {}), "wall_seconds": time.monotonic() - start,
            "ids_sha256": hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()}

def run(arm, index):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(args.binary.resolve()), "serve", str(args.model.resolve()), "--host", "127.0.0.1",
               "--port", str(port), "--name", "flashnext", "--context", "8192",
               "--parallel", "1", "--ssd-experts", "4", "--ple-on-ssd",
               "--prompt-cache-gib", "0", "--no-update-check", "--no-thinking"]
    if arm != "mtp":
        command += ["--drafter", str(args.drafter.resolve())]
        command += ["--drafter-bits", "4" if arm == "q4" else "0"]
    stem = args.output / f"{index:02d}-{arm}"
    flags = iter(command[3:])
    public_flags = []
    for flag in flags:
        if flag in {"--host", "--port"}:
            next(flags)
        elif flag == "--drafter":
            next(flags)
            public_flags.extend([flag, "<drafter-checkpoint>"])
        else:
            public_flags.append(flag)
    record = {"arm": arm, "flags": public_flags, "rows": []}
    with stem.with_suffix(".log").open("w") as log:
        start = time.monotonic()
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"server exited {server.returncode}; see {log.name}")
                try:
                    record["after_load"] = request(port, "/v1/memory", timeout=2)
                    break
                except (OSError, RuntimeError):
                    if time.monotonic() - start > 360:
                        raise
                    time.sleep(0.5)
            record["load_wall_seconds"] = time.monotonic() - start
            print(f"{arm} loaded in {record['load_wall_seconds']:.1f}s", flush=True)
            sample(port, "Count slowly from one.", True, 8)
            for name, prompt in prompts.items():
                tokens = 8 if name == "ring-wrap" else args.tokens
                plain = sample(port, prompt, False, tokens)
                record["rows"].append({"name": name, "mode": "plain", **plain})
                for rep in range(args.reps):
                    drafted = sample(port, prompt, True, tokens)
                    a = plain["tensorfold"]["token_ids"]
                    b = drafted["tensorfold"]["token_ids"]
                    mismatch = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                    record["rows"].append({"name": name, "mode": "drafted", "rep": rep,
                                           "first_mismatch": mismatch, **drafted})
                    print(f"{arm} {name} rep {rep + 1}: {drafted['tensorfold'].get('tokens_per_second', 0):.2f} tok/s, first mismatch {mismatch}", flush=True)
            record["after_requests"] = request(port, "/v1/memory")
        finally:
            stem.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
            if server.poll() is None:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait()

with open("/tmp/tensorfold-speech.lock", "a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for index, arm in enumerate(args.arms):
        run(arm, index)
