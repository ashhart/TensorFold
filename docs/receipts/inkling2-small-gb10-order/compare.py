"""Validate four cold runs and compare prefill, first output and decode by prompt length."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import sys

lengths = [512, 513, 2048, 8192, 32768, 65536, 196608]
arms = ["baseline", "order", "order", "baseline"]


def compare(rows):
    if [(r["arm"], r["prompt_tokens"]) for r in rows] != [(a, n) for a in arms for n in lengths]:
        raise ValueError("expected complete baseline, order, order, baseline runs")
    for i, n in enumerate(lengths):
        group = rows[i::len(lengths)]
        for r in group:
            ids = r["ids"]
            digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
            if (r["cached_tokens"] != 0 or r["drafts"] is not False or r["tokens"] != 64 or
                    len(ids) != 64 or ids != group[0]["ids"] or digest != r["token_sha256"]):
                raise ValueError(f"invalid cold result or token mismatch at {n}")
        for key in ("prefill_s", "ttft_s", "decode_tps"):
            a, b, c, d = (r[key] for r in group)
            base, candidate = mean([a, d]), mean([b, c])
            print(f"{n:6} {key:10} {base:9.3f} {candidate:9.3f} {100*(candidate/base-1):+7.2f}%")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("runs.jsonl")
    compare([json.loads(line) for line in path.read_text().splitlines()])
