"""Check cold, cache and concurrency evidence from both builds. Prints rates, not a speed gate."""
import json
import re
import statistics
from pathlib import Path


def require(ok, what):
    if not ok:
        raise SystemExit(f"failed: {what}")


def equal(rows, count, size, case):
    require(len(rows) == count, case)
    require(all(n == size and re.fullmatch("[a-f0-9]{64}", t or "") and
                re.fullmatch("[a-f0-9]{64}", o or "") for n, t, o in rows), case)
    require(all(row == rows[0] for row in rows), case)


def fingerprint(r):
    require(r["complete"] and r["ttft_s"] > 0, "completion")
    return [r["tokens"], r["token_sha256"], r["output_sha256"]]


data = [json.loads(s) for s in Path(__file__).with_name("panels.jsonl").read_text().splitlines()]


def select(panel, **fields):
    return [r for r in data if r["panel"] == panel and all(r[k] == v for k, v in fields.items())]


require(len(data) == 52, "number of observations")
for run, sizes in (("short", [2048, 8192]), ("long", [2048, 8192, 32768, 65536])):
    for n in sizes:
        rows = select("cold", run=run, prompt_tokens=n)
        require([r["source"] for r in rows] == ["base", "head"] and all(r["cached_tokens"] == 0 for r in rows), n)
        equal([fingerprint(r) for r in rows], 2, 16, n)
        print(run, n, "TTFT seconds", *[r["ttft_s"] for r in rows])

for kind in ("chat", "raw"):
    rows = select("cache", prompt=kind)
    equal([fingerprint(r) for r in rows], 8, 64, kind)
    for arm in ("base", "head"):
        group = [r for r in rows if r["source"] == arm]
        require([r["phase"] for r in group] == ["first", "repeated", "concurrent", "concurrent"], kind)
        reuse = [r["cached_tokens"] for r in group]
        require(reuse[0] == 0 and (kind == "raw" or reuse[1] > 0), kind)
        print(kind, arm, "cached tokens", reuse)

for temp in (0, 0.8):
    for lanes in (1, 2):
        rows = select("concurrent", temperature=temp, lanes=lanes)
        starts = [r for r in rows if r["rep"] == r["stream"] == 0]
        require(len(starts) == 2 and all(r["plain_drafted"] == 0 for r in starts), "serial draft count")
        require(starts[1]["solo_accepted"] > 0, "no accepted draft on head")
        for rep in range(2):
            for stream in range(lanes):
                group = [r for r in rows if (r["rep"], r["stream"]) == (rep, stream)]
                require([r["source"] for r in group] == ["base", "head"], "pair")
                require(lanes == 1 or all(r["overlap"] for r in group), "overlap")
                equal([r[k] for r in group for k in ("serial", "alone", "concurrent")], 6, 128, "concurrent")
        print(temp, lanes, "median aggregate tok/s",
              *[statistics.median(r["aggregate_tps"] for r in rows if r["source"] == a) for a in ("base", "head")])
