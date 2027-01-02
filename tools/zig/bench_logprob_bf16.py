#!/usr/bin/env python3
"""Run matched ABBA CPU benchmarks for lanes.logprob.bf16Row and require bit-exact row digests."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path


def run_arm(binary, pin):
    cmd = [str(binary.resolve())]
    if pin is not None:
        cmd = ["taskset", "-c", str(pin)] + cmd
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode:
        raise SystemExit(f"{binary} failed (rc={proc.returncode}): {proc.stderr}")
    rows = {}
    for line in proc.stderr.splitlines():
        parts = line.split()
        if len(parts) != 6:
            continue
        name, width, iters, cpu_ns, wall_ns, digest = parts
        rows[name] = {
            "width": int(width),
            "iters": int(iters),
            "cpu_us": int(cpu_ns) / int(iters) / 1e3,
            "wall_us": int(wall_ns) / int(iters) / 1e3,
            "digest": digest,
        }
    if not rows:
        raise SystemExit(f"{binary} emitted no benchmark rows: {proc.stderr}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline logprob_bf16_bench executable")
    parser.add_argument("head", type=Path, help="candidate logprob_bf16_bench executable")
    parser.add_argument("--blocks", type=int, default=4, help="mirrored ABBA blocks (2*blocks samples per arm)")
    parser.add_argument("--pin", type=int, default=None, help="optional Linux CPU core id for taskset pinning")
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    order = ("base", "head", "head", "base") * args.blocks
    binaries = {"base": args.base, "head": args.head}
    records = {}
    expected_cases = None
    for step, label in enumerate(order):
        rows = run_arm(binaries[label], args.pin)
        if expected_cases is None:
            expected_cases = tuple(rows.keys())
        elif tuple(rows.keys()) != expected_cases:
            raise SystemExit(f"case set mismatch at step {step} ({label}): {tuple(rows.keys())} != {expected_cases}")
        for name, item in rows.items():
            slot = records.setdefault(name, {
                "width": item["width"],
                "iters": item["iters"],
                "digest": item["digest"],
                "cpu_us": {"base": [], "head": []},
                "wall_us": {"base": [], "head": []},
            })
            if (item["width"], item["iters"], item["digest"]) != (slot["width"], slot["iters"], slot["digest"]):
                raise SystemExit(f"parity mismatch on {name} at step {step} ({label}): {item} != {slot}")
            slot["cpu_us"][label].append(item["cpu_us"])
            slot["wall_us"][label].append(item["wall_us"])
    for name, slot in records.items():
        b_cpu = statistics.median(slot["cpu_us"]["base"])
        h_cpu = statistics.median(slot["cpu_us"]["head"])
        b_wall = statistics.median(slot["wall_us"]["base"])
        h_wall = statistics.median(slot["wall_us"]["head"])
        print(json.dumps({
            "case": name,
            "width": slot["width"],
            "iters": slot["iters"],
            "digest": slot["digest"],
            "cpu_us": slot["cpu_us"],
            "wall_us": slot["wall_us"],
            "median_cpu_us": {"base": round(b_cpu, 3), "head": round(h_cpu, 3)},
            "median_wall_us": {"base": round(b_wall, 3), "head": round(h_wall, 3)},
            "cpu_speedup": round(b_cpu / h_cpu, 3),
            "cpu_change_pct": round((h_cpu / b_cpu - 1.0) * 100.0, 2),
            "non_overlapping_cpu": max(slot["cpu_us"]["head"]) < min(slot["cpu_us"]["base"]),
        }), flush=True)


if __name__ == "__main__":
    main()
