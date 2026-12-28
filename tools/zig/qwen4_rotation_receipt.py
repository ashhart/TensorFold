"""Validate released Qwen4 rotation case logs and prepare the precommit reference."""
import argparse
import json
import math
from pathlib import Path
import re
import statistics

FIELDS = ("verify", "picks", "state", "next", "next_picks")
KEYS = {(seed, rep, accepted) for seed in range(2) for rep in range(1, 4) for accepted in range(17)}
KEYS.update((seed, 0, 8) for seed in range(2))

def load(path, mode):
    text = path.read_text()
    if f"PASS Qwen4 released gate mode={mode}: 102 scored cases" not in text:
        raise ValueError(f"{path}: missing completed gate")
    rows = {}
    for line in text.splitlines():
        if not line.startswith("RELEASE_CASE "):
            continue
        pieces = dict(word.split("=", 1) for word in line.split()[1:])
        if pieces.pop("mode") != mode:
            raise ValueError(f"{path}: wrong frame layout")
        case = {k: int(pieces[k]) for k in ("seed", "rep", "accept")}
        key = (case["seed"], case["rep"], case["accept"])
        if key not in KEYS or key in rows:
            raise ValueError(f"{path}: unexpected or duplicate case {key}")
        for field in FIELDS:
            value = pieces[field]
            if not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(f"{path}: malformed {field} digest")
            case[field] = value
        elapsed = float(pieces["commit_ms"])
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"{path}: invalid commit interval")
        case["commit_ms"] = elapsed
        rows[key] = case
    if set(rows) != KEYS:
        raise ValueError(f"{path}: missing cases: {sorted(KEYS - set(rows))}")
    return rows

def reference(args):
    rows = load(args.resident, "resident")
    # Preserve execution order, which the split gate checks before acceptance.
    expected = [{k: v for k, v in row.items() if k != "commit_ms"} for row in rows.values()]
    args.output.write_text(json.dumps(expected, indent=2) + "\n")

def compare(args):
    resident = load(args.resident, "resident")
    split = load(args.split, "split")
    for key in KEYS:
        for field in FIELDS:
            if resident[key][field] != split[key][field]:
                raise ValueError(f"case {key}: {field} differs")
    timing = []
    for accepted in range(17):
        row = {"accepted": accepted}
        for mode, cases in (("resident", resident), ("split", split)):
            samples = [cases[key]["commit_ms"] for key in sorted(KEYS) if key[1] and key[2] == accepted]
            row[mode] = {"samples_ms": samples, "median_ms": statistics.median(samples),
                         "min_ms": min(samples), "max_ms": max(samples)}
        timing.append(row)
    report = {"scored_exact_cases": 102, "warmup_exact_cases": 2, "equal_fields": FIELDS,
              "clock": "CUDA stream events bracketing engine.keep after verified logits are downloaded",
              "timings_by_acceptance": timing}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS 102 scored and 2 warmup cases: all verification, state and next-decode digests match")
    for r in timing:
        print(f"accepted={r['accepted']:2d} resident_ms={r['resident']['median_ms']:.6f} split_ms={r['split']['median_ms']:.6f}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    ref = sub.add_parser("reference")
    ref.add_argument("resident", type=Path)
    ref.add_argument("output", type=Path)
    ref.set_defaults(run=reference)
    cmp = sub.add_parser("compare")
    cmp.add_argument("resident", type=Path)
    cmp.add_argument("split", type=Path)
    cmp.add_argument("output", type=Path)
    cmp.set_defaults(run=compare)
    args = parser.parse_args()
    args.run(args)

if __name__ == "__main__":
    main()
