#!/usr/bin/env python3
"""Compare two json_parse_bench executables, checking exact parsed-byte parity."""
import argparse
import statistics
import subprocess
from pathlib import Path


CASES = (
    ("short", "prose", 1, 300_000),
    ("prose", "prose", 512, 12_000),
    ("escaped code", "code", 512, 4_000),
    ("dense UTF-8", "utf8", 384, 4_000),
)


def measure(args, name, fixture, repeats, iterations):
    times = {"base": [], "head": []}
    expected = None
    for side in ("base", "head", "head", "base") * args.blocks:
        cmd = [str(getattr(args, side).resolve()), fixture, str(repeats), str(iterations)]
        run = subprocess.run(cmd, capture_output=True, check=True, timeout=45)
        header, exact = run.stderr.split(b"\n", 1)
        ns, size = map(int, header.split())
        output = (size, exact)
        if expected is None:
            expected = output
        elif output != expected:
            raise SystemExit(f"{name}: the parsed documents or input sizes differ")
        times[side].append(ns / iterations)
    base, head = (statistics.median(times[side]) for side in ("base", "head"))
    print(f"{name}, {size} bytes: {base:.2f} -> {head:.2f} ns/request ({(head/base-1)*100:+.1f}%)", flush=True)
    print(f"  ns/request by run: {times}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--blocks", type=int, default=4)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    for case in CASES:
        measure(args, *case)


if __name__ == "__main__":
    main()
