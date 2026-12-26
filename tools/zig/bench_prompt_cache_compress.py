#!/usr/bin/env python3
"""Compare prompt_cache_compress .auto chunk encoding between a base and head build, with output parity."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path


def benchmark(args, size):
    expected = None
    samples = {"base": [], "head": []}
    for label in ("base", "head", "head", "base") * args.blocks:
        result = subprocess.run([getattr(args, label).resolve(), str(size), str(args.iterations)],
                                capture_output=True, text=True, timeout=300)
        if result.returncode:
            raise SystemExit(f"{label} failed at size {size}: {result.stderr}")
        elapsed, stored, digest, *verdicts = result.stderr.splitlines()[-1].split()
        signature = stored, digest, verdicts
        if expected is None:
            expected = signature
        if signature != expected or verdicts != ["ok"]:
            raise SystemExit(f"encoded-output parity failed at size {size}: {signature}")
        samples[label].append(int(elapsed) / args.iterations / 1e6)
    print(json.dumps({"bytes": size, "stored": int(expected[0]), "digest": expected[1],
                      "ms_per_encode": samples,
                      "median_ms": {key: statistics.median(t) for key, t in samples.items()}}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline prompt_cache_compress_bench executable")
    parser.add_argument("head", type=Path, help="candidate prompt_cache_compress_bench executable")
    parser.add_argument("--size", type=int, nargs="+", default=[4 << 20])
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=40)
    args = parser.parse_args()
    if args.blocks < 1 or args.iterations < 1:
        parser.error("--blocks and --iterations must be positive")
    for size in args.size:
        benchmark(args, size)


if __name__ == "__main__":
    main()
