#!/usr/bin/env python3
"""Run matched ABBA benchmarks comparing baseline and candidate dfloat11_bench binaries with SHA-256 parity checks."""

import argparse
import json
import os
import statistics
import subprocess
from pathlib import Path


def run_once(exe: Path, cpu: int | None) -> list[dict]:
    """Execute one dfloat11_bench process and parse its tab-separated workload lines."""
    cmd = [str(exe.resolve())]
    if cpu is not None:
        cmd = ["taskset", "-c", str(cpu), *cmd]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        raise SystemExit(f"{exe} failed (rc={proc.returncode}):\n{proc.stderr}")
    rows = []
    for line in proc.stderr.splitlines():
        parts = line.strip().split("\t")
        if len(parts) != 6:
            continue
        rows.append({
            "name": parts[0],
            "elements": int(parts[1]),
            "raw_bytes": int(parts[2]),
            "compressed_bytes": int(parts[3]),
            "us": float(parts[4]),
            "digest": parts[5],
        })
    if not rows:
        raise SystemExit(f"{exe} produced no benchmark rows:\n{proc.stderr}")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline dfloat11_bench executable")
    parser.add_argument("head", type=Path, help="candidate dfloat11_bench executable")
    parser.add_argument("--blocks", type=int, default=4, help="number of ABBA blocks (2*blocks samples per arm)")
    parser.add_argument("--cpu", type=int, default=None, help="optional Linux CPU id for taskset pinning")
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    if args.cpu is not None and not hasattr(os, "sched_setaffinity"):
        parser.error("--cpu requires Linux taskset support")

    order = ("base", "head", "head", "base") * args.blocks
    exes = {"base": args.base, "head": args.head}
    meta = {}
    samples: dict[str, dict[str, list[float]]] = {}
    digests: dict[str, str] = {}

    for arm in order:
        for row in run_once(exes[arm], args.cpu):
            name = row["name"]
            if name not in meta:
                meta[name] = {k: row[k] for k in ("elements", "raw_bytes", "compressed_bytes")}
                samples[name] = {"base": [], "head": []}
                digests[name] = row["digest"]
            elif row["digest"] != digests[name]:
                raise SystemExit(f"digest mismatch on {name} ({arm}): {row['digest']} != {digests[name]}")
            samples[name][arm].append(row["us"])

    for name, m in meta.items():
        base_s = samples[name]["base"]
        head_s = samples[name]["head"]
        base_med = statistics.median(base_s)
        head_med = statistics.median(head_s)
        speedup = base_med / head_med
        delta_pct = (head_med - base_med) / base_med * 100.0
        disjoint = max(head_s) < min(base_s)
        print(json.dumps({
            "workload": name,
            "elements": m["elements"],
            "raw_bytes": m["raw_bytes"],
            "compressed_bytes": m["compressed_bytes"],
            "digest": digests[name],
            "base_median_us": round(base_med, 3),
            "head_median_us": round(head_med, 3),
            "delta_pct": round(delta_pct, 2),
            "speedup": round(speedup, 2),
            "disjoint": disjoint,
            "base_us": [round(x, 3) for x in base_s],
            "head_us": [round(x, 3) for x in head_s],
        }), flush=True)


if __name__ == "__main__":
    main()
