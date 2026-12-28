#!/usr/bin/env python3
"""Compare two exp_pack_bench builds with exact SHA-256 parity and ABBA timing."""
import argparse
import statistics
import subprocess
from pathlib import Path


CASES = [
    ("bf16_64k", "decode_page", 400),
    ("bf16_64k", "encode_page", 400),
    ("bf16_64k", "exp_decode", 600),
    ("bf16_64k", "exp_encode", 600),
    ("bf16_64k", "exp_plan", 1000),
    ("fp16_64k", "decode_page", 250),
    ("fp16_64k", "encode_page", 400),
    ("fp16_64k", "exp_decode", 300),
    ("fp16_bf16p_64k", "decode_page", 400),
    ("bf16_pos_64k", "decode_page", 300),
    ("bf16_4k_odd", "decode_page", 4000),
    ("bf16_4k_odd", "encode_page", 4000),
]


def measure(args, fixture, op, iterations):
    """Run four-sample ABBA blocks for one (fixture, op) cell and verify identical SHA-256 outputs."""
    times = {"base": [], "head": []}
    reference = None
    for side in ("base", "head", "head", "base") * args.blocks:
        cmd = [str(getattr(args, side).resolve()), fixture, op, str(iterations)]
        if args.cpu is not None:
            cmd = ["taskset", "-c", str(args.cpu), *cmd]
        run = subprocess.run(cmd, capture_output=True, check=True, timeout=60)
        parts = run.stderr.decode().strip().split()
        ns, raw_len, enc_len = int(parts[0]), int(parts[1]), int(parts[2])
        exact = (raw_len, enc_len, parts[3], parts[4])
        if reference is None:
            reference = exact
        elif exact != reference:
            raise SystemExit(f"{fixture}/{op}: output fingerprint mismatch {exact} != {reference}")
        times[side].append(ns / iterations / 1000.0)
    base, head = (statistics.median(times[side]) for side in ("base", "head"))
    pct = (head / base - 1.0) * 100.0
    print(f"{fixture:<15} {op:<12} ({raw_len}->{enc_len} B): "
          f"{base:7.2f} -> {head:7.2f} us ({pct:+5.1f}%, {base/head:.2f}x)", flush=True)
    print(f"  base us: {[round(x, 2) for x in times['base']]}", flush=True)
    print(f"  head us: {[round(x, 2) for x in times['head']]}", flush=True)


def main():
    """Parse arguments and run every benchmark cell."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--cpu", type=int, default=None)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    for fixture, op, iterations in CASES:
        measure(args, fixture, op, iterations)


if __name__ == "__main__":
    main()
