#!/usr/bin/env python3
"""Compare text prompt radix walks with alternating CPU timings and exact page fingerprints."""

import argparse
import json
import re
import statistics
import subprocess
from pathlib import Path

CASES = (
    ("hit", 8_192, 16, 0),
    ("hit", 131_072, 32, 7),
    ("late_edit", 65_536, 32, 3),
    ("early_edit", 65_536, 16, 3),
    ("hit", 128, 16, 0),
)


def measure(args, mode, tokens, page, ahead):
    iterations = args.iterations * (32 if mode == "early_edit" or tokens < 1024 else 1)
    reference = None
    times = {"base": [], "head": []}
    for label in ("base", "head", "head", "base") * args.blocks:
        proc = subprocess.run([getattr(args, label).resolve(), mode, str(tokens), str(page), str(ahead), str(iterations)],
                              capture_output=True, text=True, timeout=60)
        if proc.returncode:
            raise SystemExit(f"{label} failed for {mode}/{tokens}/{page}/{ahead}: {proc.stderr}")
        ns, count, digest = proc.stderr.split()
        signature = int(count), digest
        if reference is None:
            reference = signature
        if signature != reference or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise SystemExit(f"matched cache pages changed for {mode}/{tokens}/{page}/{ahead}")
        times[label].append(int(ns) / iterations / 1e3)
    print(json.dumps({"case": mode, "tokens": tokens, "page": page, "ahead": ahead,
                      "matched_pages": reference[0], "page_sha256": reference[1], "us_per_walk": times,
                      "median_us": {key: statistics.median(t) for key, t in times.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline prompt_radix_tree_bench executable")
    parser.add_argument("head", type=Path, help="candidate prompt_radix_tree_bench executable")
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=2500)
    args = parser.parse_args()
    if args.blocks < 1 or args.iterations < 1:
        parser.error("--blocks and --iterations must be positive")
    for case in CASES:
        measure(args, *case)


if __name__ == "__main__":
    main()
