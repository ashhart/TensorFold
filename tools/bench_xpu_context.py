"""Measure cold TTFT and warm shared decode for exact-length raw token prompts."""
import argparse
import json
import math
from pathlib import Path
import time

import bench_concurrent as bench


def _positive_finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _exact_int(value, expected):
    return type(value) is int and value == expected


def _finite_json(value):
    if type(value) is float and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_finite_json(v) for v in value]
    return value


def observe(base, model, case, tokens, width, cached, expected=None):
    runs = bench.together(base, model, [(case, 1234)] * width, tokens, 0)
    stats = bench.aggregates(runs)
    prompt_length = len(case["prompt"])
    token_hashes = {run.get("token_sha256") for run in runs}
    passed = len(runs) == width and len(token_hashes) == 1 and all(
        run.get("complete") is True and not run.get("error")
        and isinstance(run.get("token_sha256"), str) and bool(run["token_sha256"])
        and _exact_int(run.get("tokens"), tokens) and _exact_int(run.get("prompt_tokens"), prompt_length)
        and _exact_int(run.get("cached_tokens"), prompt_length - 1 if cached else 0)
        and _positive_finite(run.get("ttft_s")) and _positive_finite(run.get("decode_tps")) for run in runs
    )
    if expected is not None:
        passed = passed and token_hashes == {expected}
    if width > 1:
        passed = passed and _positive_finite(stats.get("steady_overlap_s"))
    fields = ("tokens", "prompt_tokens", "cached_tokens", "ttft_s", "decode_tps", "token_sha256", "error")
    return {"passed": bool(passed), "requests": [{k: r.get(k) for k in fields} for r in runs], "aggregate": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("model")
    parser.add_argument("--lengths", type=int, nargs="+", default=[2048, 8192, 32768, 65504])
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--resume", action="store_true", help="use a fresh prompt-cache-enabled server for cold, resumed and four shared requests")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.tokens < 2 or min(args.lengths) < 2 or len(args.lengths) != len(set(args.lengths)):
        parser.error("lengths must be distinct and all token counts must be at least two")
    if args.output.exists():
        parser.error("output already exists")
    report = {"temperature": 0, "tokens": args.tokens, "resume": args.resume, "rows": []}
    for length in args.lengths:
        case = {"name": f"context-{length}", "kind": "completion",
                "prompt": [(i * 7919 + length * 17 + 13) % 200000 for i in range(length)]}
        start = time.monotonic()
        cold = observe(args.base, args.model, case, args.tokens, 1, False)
        first = cold["requests"][0] if cold.get("requests") else {}
        ttft = first.get("ttft_s")
        row = {"context": length, "cold": cold,
               "prompt_tokens_per_cold_ttft": length / ttft if _positive_finite(ttft) else None}
        if cold["passed"] and args.resume:
            for key, width in (("resumed", 1), ("shared", 4)):
                row[key] = observe(args.base, args.model, case, args.tokens, width, True, first["token_sha256"])
        row["passed"] = all(part["passed"] for part in row.values() if isinstance(part, dict))
        report["rows"].append(row)
        report["passed"] = len(report["rows"]) == len(args.lengths) and all(r["passed"] for r in report["rows"])
        args.output.write_text(json.dumps(_finite_json(report), indent=2, allow_nan=False) + "\n")
        print(f'{length} input tokens, {time.monotonic() - start:.1f}s, passed={row["passed"]}', flush=True)
        if not row["passed"]:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
