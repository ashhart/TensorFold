#!/usr/bin/env python3
"""Compare tokenizer-check builds on fresh prose and source prompts, checking every token ID."""

import argparse
import json
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="baseline tokenizer-check executable")
    parser.add_argument("head", type=Path, help="candidate tokenizer-check executable")
    parser.add_argument("tokenizer", type=Path, help="path to tokenizer.json")
    parser.add_argument("--pairs", type=int, default=4, help="number of ABBA blocks")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")

    workloads = {
        "prose": (ROOT / "CONTRIBUTING.md").read_bytes(),
        "code": b"\n".join((ROOT / "zig/src/core/tokenizer" / name).read_bytes() for name in (
            "steps.zig", "tokenizer.zig",
        )),
    }
    # Every process has a cold tokenizer memo. Warm only the OS tokenizer file cache.
    args.tokenizer.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        cases, out = Path(tmp) / "cases.json", Path(tmp) / "out.json"
        for name, prompt in workloads.items():
            cases.write_text(json.dumps({"encode": [prompt.hex()], "decode": []}))
            reference = None
            times = {"base": [], "head": []}
            for label in ("base", "head", "head", "base") * args.pairs:
                subprocess.run([getattr(args, label).resolve(), args.tokenizer, cases, out],
                               check=True, timeout=90)
                result = json.loads(out.read_text())
                encoded, = result["encode"]
                if reference is None:
                    reference = encoded
                if not encoded or encoded != reference or result["encode_bytes"] != len(prompt):
                    raise SystemExit(f"{name}: {label} did not encode the same prompt to identical token IDs")
                times[label].append(result["encode_ms"])
            print(json.dumps({"workload": name, "bytes": len(prompt), "tokens": len(reference),
                              "encode_ms": times, "median_ms": {k: statistics.median(v) for k, v in times.items()}}))


if __name__ == "__main__":
    main()
