#!/usr/bin/env python3
"""Run matched ABBA blocks comparing base and head kv_tier_bench binaries with exact row-digest parity."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path


def run_once(binary, workload, cpu):
    """Execute one benchmark workload, optionally pinned to one CPU, and parse its summary line."""
    cmd = [str(binary.resolve()), workload]
    if cpu is not None:
        cmd = ["taskset", "-c", str(cpu), *cmd]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode:
        raise SystemExit(f"{binary} failed on {workload}: {proc.stderr}")
    rows = {}
    for line in proc.stderr.splitlines():
        parts = line.strip().split()
        if len(parts) != 6:
            continue
        name, ops, misses, hits, ns, digest = parts
        rows[name] = {
            "ops": int(ops),
            "misses": int(misses),
            "hits": int(hits),
            "ns": int(ns),
            "digest": digest,
        }
    if not rows:
        raise SystemExit(f"{binary} emitted no measurements for {workload}: {proc.stderr}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline kv_tier_bench executable")
    parser.add_argument("head", type=Path, help="candidate kv_tier_bench executable")
    parser.add_argument("--blocks", type=int, default=4, help="ABBA blocks (4 = 8 samples per arm)")
    parser.add_argument("--cpu", type=int, default=None, help="CPU core index for taskset pinning")
    parser.add_argument("--workload", default="all", help="workload name or 'all'")
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")

    _ = run_once(args.base, args.workload, args.cpu)
    _ = run_once(args.head, args.workload, args.cpu)

    samples = {}
    for label in ("base", "head", "head", "base") * args.blocks:
        binary = args.base if label == "base" else args.head
        rows = run_once(binary, args.workload, args.cpu)
        for name, row in rows.items():
            entry = samples.setdefault(name, {
                "ops": row["ops"],
                "digest": row["digest"],
                "base_us": [],
                "head_us": [],
                "base_misses": None,
                "head_misses": None,
                "base_hits": None,
                "head_hits": None,
            })
            if row["ops"] != entry["ops"] or row["digest"] != entry["digest"]:
                raise SystemExit(f"parity mismatch on {name} ({label}): {row} vs {entry}")
            entry[f"{label}_us"].append(row["ns"] / 1e3)
            if entry[f"{label}_misses"] is None:
                entry[f"{label}_misses"] = row["misses"]
                entry[f"{label}_hits"] = row["hits"]
            elif entry[f"{label}_misses"] != row["misses"] or entry[f"{label}_hits"] != row["hits"]:
                raise SystemExit(f"non-deterministic counts on {name} ({label})")

    report = []
    for name, e in samples.items():
        base_med = statistics.median(e["base_us"])
        head_med = statistics.median(e["head_us"])
        speedup = base_med / head_med if head_med > 0 else 0.0
        pct = (head_med - base_med) / base_med * 100.0 if base_med > 0 else 0.0
        non_overlap = max(e["head_us"]) < min(e["base_us"]) or max(e["base_us"]) < min(e["head_us"])
        report.append({
            "workload": name,
            "ops": e["ops"],
            "digest": e["digest"],
            "base_misses": e["base_misses"],
            "head_misses": e["head_misses"],
            "base_hit_pct": round(100.0 * e["base_hits"] / e["ops"], 2),
            "head_hit_pct": round(100.0 * e["head_hits"] / e["ops"], 2),
            "base_median_us": round(base_med, 2),
            "head_median_us": round(head_med, 2),
            "base_range_us": [round(min(e["base_us"]), 2), round(max(e["base_us"]), 2)],
            "head_range_us": [round(min(e["head_us"]), 2), round(max(e["head_us"]), 2)],
            "latency_pct": round(pct, 1),
            "speedup": round(speedup, 2),
            "non_overlapping": non_overlap,
        })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
