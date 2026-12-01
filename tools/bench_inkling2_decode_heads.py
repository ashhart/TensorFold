#!/usr/bin/env python3
"""Collect cold one/four-stream exact-decode receipts, or compare two saved receipts before timing."""
import argparse
import concurrent.futures
import hashlib
import json
import re
import statistics
import threading
import time
from pathlib import Path

from bench_evidence import token_equal
from bench_openai import stream

BASE = "c13f43e3dfba00b22c2c3230f47a19575a1b5a99"
CONTEXTS = (2048, 8192, 16320, 16384)


def prompt(keys, lane):
    """Different first tokens prevent one lane from sharing a live prefix with another."""
    return [1000 + (i * 7919 + lane * 1031) % 50000 for i in range(keys)]


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def request(args, keys, lane, temperature, barrier=None):
    if barrier is not None:
        barrier.wait()
    ids = prompt(keys, lane)
    result = stream(args.base, args.model, {"kind": "completion", "prompt": ids},
                    args.tokens, temperature, 104729 + lane)
    times = result.get("output_times")
    span = times[-1] - times[0] if times and len(times) > 1 else None
    result["decode_tps"] = (result["tokens"] - 1) / span if span and result.get("tokens") else None
    return {"keys": keys, "lane": lane, "temperature": temperature, "seed": 104729 + lane,
            "prompt_sha256": digest(ids), **result}


def collect(args):
    # An untimed request initializes pipelines; every measured prompt still needs cached_tokens == 0.
    request(args, 32, 99, 0)
    rows = []
    for keys in CONTEXTS:
        for temperature in (0, 1):
            for rep in range(args.reps):
                for lane in range(4):
                    rows.append({"streams": 1, "rep": rep, **request(args, keys, lane, temperature)})
                barrier = threading.Barrier(4)
                started = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [pool.submit(request, args, keys, lane, temperature, barrier) for lane in range(4)]
                    group = [f.result() for f in futures]
                wall = time.perf_counter() - started
                rows.extend({"streams": 4, "rep": rep, "group_wall_s": wall, **row} for row in group)
                print(f"{args.label}: keys={keys} temperature={temperature} rep={rep + 1}", flush=True)
    return {"schema": 1, "label": args.label, "head": args.head, "binary_sha256": args.binary_sha256,
            "checkpoint_revision": args.checkpoint_revision, "model": args.model, "backend": args.backend,
            "precision": args.precision, "draft_mode": args.draft_mode, "tokens": args.tokens,
            "reps": args.reps, "contexts": list(CONTEXTS), "rows": rows}


def index(receipt):
    if receipt.get("contexts") != list(CONTEXTS) or receipt.get("reps", 0) < 1:
        raise ValueError("incomplete context/repetition matrix")
    out = {}
    for row in receipt["rows"]:
        key = tuple(row[k] for k in ("keys", "temperature", "rep", "streams", "lane"))
        if key in out:
            raise ValueError(f"duplicate cell {key}")
        if (not row.get("complete") or row.get("cache_state") != "cold" or row.get("cached_tokens") != 0
                or row.get("prompt_tokens") != row["keys"] or row.get("tokens") != receipt["tokens"]
                or row.get("completion") != "truncated" or row.get("finish_reasons") != ["length"]
                or row.get("prompt_sha256") != digest(prompt(row["keys"], row["lane"]))
                or row.get("seed") != 104729 + row["lane"] or token_equal(row, row) is not True
                or not row.get("output_sha256") or not row.get("decode_tps")):
            raise ValueError(f"unverified usage/token/timing cell {key}")
        out[key] = row
    expected = {(k, t, r, s, lane) for k in CONTEXTS for t in (0, 1)
                for r in range(receipt["reps"]) for s in (1, 4) for lane in range(4)}
    if set(out) != expected:
        raise ValueError("missing or unexpected cells")
    for (k, t, r, s, lane), row in out.items():
        solo = out[k, t, 0, 1, lane]
        if token_equal(row, solo) is not True or row["output_sha256"] != solo["output_sha256"]:
            raise ValueError(f"solo/concurrent/repeat token mismatch {(k, t, r, s, lane)}")
    return out


def compare(left, right):
    if left.get("head") != BASE or right.get("head") == BASE:
        raise ValueError("need exact task main and a distinct committed candidate")
    for field in ("schema", "checkpoint_revision", "model", "backend", "precision", "draft_mode", "tokens", "reps"):
        if left.get(field) != right.get(field) or left.get(field) in (None, ""):
            raise ValueError(f"metadata mismatch: {field}")
    for receipt in (left, right):
        for field, size in (("head", 40), ("binary_sha256", 64)):
            if not re.fullmatch(f"[0-9a-f]{{{size}}}", receipt.get(field, "")):
                raise ValueError(f"missing exact {field}")
    a, b = index(left), index(right)
    for key in a:
        if token_equal(a[key], b[key]) is not True or a[key]["output_sha256"] != b[key]["output_sha256"]:
            raise ValueError(f"main/candidate token mismatch {key}")
    rows = []
    for keys in CONTEXTS:
        for temperature in (0, 1):
            for streams in (1, 4):
                cells = [k for k in a if k[0] == keys and k[1] == temperature and k[3] == streams]
                rates = [statistics.median(data[k]["decode_tps"] for k in cells) for data in (a, b)]
                ttft = [statistics.median(data[k]["ttft_s"] for k in cells) for data in (a, b)]
                aggregate = []
                if streams == 4:
                    for data in (a, b):
                        groups = [[data[keys, temperature, rep, streams, lane] for lane in range(4)]
                                  for rep in range(left["reps"])]
                        aggregate.append(statistics.median(
                            sum(row["tokens"] - 1 for row in group) /
                            (max(row["output_times"][-1] for row in group) -
                             min(row["output_times"][0] for row in group)) for group in groups))
                rows.append({"keys": keys, "temperature": temperature, "streams": streams,
                             "main_decode_tps_median": rates[0], "candidate_decode_tps_median": rates[1],
                             "ratio": rates[1] / rates[0], "aggregate_decode_output_window_tps": aggregate,
                             "main_ttft_s_median": ttft[0],
                             "candidate_ttft_s_median": ttft[1]})
    return {"tokens_equal": True, "cache_off_verified": True, "solo_concurrent_repeat_equal": True,
            "main": left["head"], "candidate": right["head"], "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--base", default="http://127.0.0.1:8080")
    for flag in ("model", "label", "head", "binary-sha256", "checkpoint-revision", "backend", "precision", "draft-mode"):
        c.add_argument("--" + flag, required=True)
    c.add_argument("--tokens", type=int, default=64)
    c.add_argument("--reps", type=int, default=3)
    c.add_argument("--output", type=Path, required=True)
    d = sub.add_parser("compare")
    d.add_argument("main", type=Path)
    d.add_argument("candidate", type=Path)
    d.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "collect":
        if args.tokens < 2 or args.reps < 1:
            p.error("tokens >= 2 and reps >= 1 required")
        result = collect(args)
    else:
        result = compare(json.loads(args.main.read_text()), json.loads(args.candidate.read_text()))
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
