#!/usr/bin/env python3
"""Print the tables of decode-rows.jsonl: each row on main and on the head, its change and a 90% interval."""
import collections
import json
import math
import pathlib
import statistics
import sys

# Student's t for a two-sided 90% interval, by degrees of freedom
T90 = {1: 6.314, 2: 2.920, 3: 2.353, 4: 2.132, 5: 2.015, 6: 1.943, 7: 1.895, 8: 1.860, 9: 1.833, 10: 1.812}


def welch(main, head):
    """The change in percent of main's mean, and its 90% Welch interval."""
    mean, change = statistics.mean(main), statistics.mean(head) - statistics.mean(main)
    a, b = (statistics.variance(v) / len(v) for v in (main, head))
    freedom = (a + b) ** 2 / (a * a / (len(main) - 1) + b * b / (len(head) - 1))
    half = T90[max(1, min(10, int(freedom)))] * math.sqrt(a + b)
    return [100 * x / mean for x in (change, change - half, change + half)]


def builds():
    return {"main": [], "head": []}


def read(path):
    """By row, a value a start: tokens a second and ms a round; by group of several streams, its seconds; every hash."""
    sums, groups, hashes = collections.defaultdict(collections.Counter), {}, collections.defaultdict(list)
    for group in map(json.loads, pathlib.Path(path).read_text(encoding="utf-8").splitlines()):
        for i, digest in enumerate(group["token_sha256"]):
            setting = group["setting"][i] if isinstance(group["setting"], list) else group["setting"]
            seed = None if setting == "greedy" else 1234 + i
            hashes[group["prompts"][i], setting, seed, group["asked"][i]].append(digest)
        if group["warm"]:
            continue
        add = {"tokens": group["tokens"], "seconds": group["seconds"], "rounds": max(group["rounds"])}
        sums[group["row"], group["build"], group["start"]].update(add)
        if len(group["prompts"]) > 1:
            pair = groups.setdefault((group["row"], " + ".join(group["prompts"])), builds())
            pair[group["build"]].append(group["seconds"])
    speed, round_ms = collections.defaultdict(builds), collections.defaultdict(builds)
    for (row, build, _), s in sums.items():
        speed[row][build].append(s["tokens"] / s["seconds"])
        round_ms[row][build].append(1000 * s["seconds"] / s["rounds"])
    return speed, round_ms, groups, hashes


def table(title, unit, rows, digits=2):
    print(f"### {title}\n\n| {unit} | starts | main | head | change | 90% interval |\n|---|---:|---:|---:|---:|---:|")
    for name, v in rows.items():
        change, low, high = welch(v["main"], v["head"])
        main, head = (statistics.mean(v[build]) for build in ("main", "head"))
        print(f"| {name} | {len(v['main'])} + {len(v['head'])} | {main:.{digits}f} | {head:.{digits}f} | "
              f"{change:+.2f}% | {low:+.2f}% to {high:+.2f}% |")
    print()


def main(path):
    speed, round_ms, groups, hashes = read(path)
    lone = [row for row in speed if row.startswith("short 1 ")]
    table("Two to four streams", "tokens a second", {row: v for row, v in speed.items() if row not in lone})
    table("One stream", "tokens a second", {row: speed[row] for row in lone})
    table("One stream, the time a round", "milliseconds", {row: round_ms[row] for row in lone})
    longer = {f"{row}: {names}": v for (row, names), v in groups.items() if welch(v["main"], v["head"])[0] > 0}
    if longer:
        table(f"Groups of several streams that take longer on the head, of {len(groups)}", "seconds", longer)
    odd = [key for key, digests in hashes.items() if len(set(digests)) != 1]
    print(f"{sum(map(len, hashes.values()))} replies to {len(hashes)} requests, "
          f"{len(odd)} of them with more than one token hash")
    return bool(odd)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).with_name("decode-rows.jsonl")))
