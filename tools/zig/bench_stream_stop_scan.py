"""Alternate paired streaming-stop benches; reject any result-bit mismatch."""

import argparse
import json
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("head", type=Path)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--reps", type=int, default=128)
    parser.add_argument("--raw", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds <= 0 or args.reps <= 0:
        parser.error("positive rounds and reps required")

    digests = {}
    history = defaultdict(list)
    with args.raw.open("w") as raw:
        for round_id in range(args.rounds):
            samples = defaultdict(lambda: {"base": [], "head": []})
            for slot, arm in enumerate(("base", "head", "head", "base")):
                binary = getattr(args, arm).resolve()
                proc = subprocess.run(
                    ["taskset", "-c", str(args.cpu), str(binary), str(args.reps)],
                    capture_output=True, check=True, text=True, timeout=90,
                )
                cells = set()
                for line in proc.stderr.splitlines():
                    pattern, chunk, count, ns, digest = line.split(",")
                    key = f"{pattern}/{chunk}/{count}"
                    if key in cells or int(ns) <= 0:
                        raise ValueError(f"bad sample for {key}")
                    cells.add(key)
                    if digests.setdefault(key, digest) != digest:
                        raise ValueError(f"output bits differ for {key} in {arm}")
                    samples[key][arm].append(int(ns))
                    raw.write(json.dumps({"round": round_id, "slot": slot, "arm": arm,
                                          "fixture": key, "cpu_ns": int(ns), "digest": digest}) + "\n")
                if not cells or cells != digests.keys():
                    raise ValueError("missing benchmark cells")
            for key, rows in samples.items():
                a, b = (statistics.mean(rows[arm]) for arm in ("base", "head"))
                history[key].append((a, b, a / b))

    if len(digests) != len(set(digests.values())):
        raise ValueError("fixture fingerprints were not distinct")
    print(json.dumps({key: {"base_ns": statistics.median(a), "head_ns": statistics.median(b),
                            "paired_speedup": statistics.median(ratios),
                            "range": [min(ratios), max(ratios)]}
                      for key, runs in history.items() for a, b, ratios in [zip(*runs)]}, indent=2))


if __name__ == "__main__":
    main()
