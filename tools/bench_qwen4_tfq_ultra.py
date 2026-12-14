"""Compare a freshly started TFQ server's greedy streams with the same-format Vulkan fixture."""
import argparse
import hashlib
import json
from pathlib import Path

import bench_concurrent as bench

FIXTURE = Path(__file__).resolve().parents[1] / "docs/receipts/qwen4-b70-tfq/ultra-vulkan-greedy.json"


def measure(base, model, cases, cached):
    lengths = {len(case["output_ids"]) for case in cases}
    if len(lengths) != 1:
        raise ValueError("concurrent requests must have the same generation length")
    expected = {case["name"]: case for case in cases}
    runs = bench.together(base, model, [(case, None) for case in cases], lengths.pop(), 0)
    aggregate = bench.aggregates(runs)
    results = []
    for run in runs:
        case = expected[run["prompt"]]
        encoded = ",".join(map(str, case["output_ids"])).encode("ascii")
        matched = run["token_sha256"] == hashlib.sha256(encoded).hexdigest()
        valid = (
            run["complete"] and not run.get("error") and matched
            and run["tokens"] == len(case["output_ids"]) and run["prompt_tokens"] == case["input_tokens"]
            and run["cached_tokens"] == (case["input_tokens"] - 1 if cached else 0)
        )
        fields = ("prompt", "tokens", "prompt_tokens", "cached_tokens", "token_sha256", "ttft_s", "decode_tps", "error")
        results.append({**{key: run.get(key) for key in fields}, "matches_vulkan": matched, "passed": bool(valid)})
    valid_overlap = len(cases) == 1 or not cached or (aggregate.get("steady_overlap_s") or 0) > 0
    return {"passed": all(row["passed"] for row in results) and valid_overlap,
            "requests": results, "aggregate": aggregate}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", help="base URL for a fresh native HTTP server")
    parser.add_argument("model", help="served model name")
    parser.add_argument("--output", required=True, type=Path, help="JSON receipt path")
    parser.add_argument("--fixture", type=Path, default=FIXTURE, help="checked-in Vulkan token fixture for the served pack")
    args = parser.parse_args()
    fixture = json.loads(args.fixture.read_text())
    cases = fixture["cases"]
    runs = {}
    for workload, selected, cached in (
        ("release-color", cases[:1], False), ("solo-cold", cases[1:2], False),
        ("solo-resumed", cases[1:2], True), ("four-cold", cases[2:], False),
        ("four-resumed", cases[2:], True),
    ):
        runs[workload] = measure(args.base, args.model, selected, cached)
    passed = all(row["passed"] for row in runs.values())
    args.output.write_text(json.dumps({"checkpoint": fixture["checkpoint"], "passed": passed, "rows": runs}, indent=2) + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
