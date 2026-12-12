import argparse
import json
from pathlib import Path
import statistics
import math

from bench_burst_client import digest


def read(path):
    with path.open() as f:
        records = [json.loads(line) for line in f]
    if not records or records[0].get("event") != "setup":
        raise ValueError("Missing setup record")
    meta = records[0]
    fingerprint = meta.get("binary", "")
    if len(fingerprint) != 64 or len(bytes.fromhex(fingerprint)) != 32:
        raise ValueError("Missing binary fingerprint")
    if type(meta.get("shared")) is not bool or len(meta.get("variants", [])) != 2:
        raise ValueError("Invalid server setup")
    replies = {}
    for r in records[1:]:
        if r["event"] != "reply":
            continue
        phase = r["phase"]
        if phase in replies:
            raise ValueError(f"Duplicate phase {phase}")
        replies[phase] = r
        u = r["usage"]
        if not r["finish"] or not r["ids"] or len(r["ids"]) != u["completion_tokens"]:
            raise ValueError(f"Incomplete response in {phase}")
        if u["total_tokens"] != u["prompt_tokens"] + u["completion_tokens"]:
            raise ValueError(f"Invalid usage in {phase}")
        if not 0 <= u["prompt_tokens_details"]["cached_tokens"] <= u["prompt_tokens"]:
            raise ValueError(f"Invalid reuse in {phase}")
        for key in ("token_sha256", "text_sha256", "request_sha"):
            if len(r[key]) != 64 or len(bytes.fromhex(r[key])) != 32:
                raise ValueError(f"Malformed {key} in {phase}")
        if r["token_sha256"] != digest(json.dumps(r["ids"]).encode()):
            raise ValueError(f"Token hash mismatch in {phase}")
        if not math.isfinite(r["seconds"]) or r["seconds"] <= 0:
            raise ValueError(f"Invalid elapsed time in {phase}")
    if meta.get("workload") == "fanout":
        names = {f"{i}-{s}" for i in range(meta["rounds"]) for s in "ab"}
        expected = {f"{phase}-{q}" for phase in names for q in (17, 43, 75, 96)}
        groups = [r for r in records if r["event"] == "group"]
        if len(groups) != len(names) or {g["phase"] for g in groups} != names:
            raise ValueError("Missing batch results")
        for g in groups:
            if g["correct"] != 4 or not math.isfinite(g["seconds"]) or g["seconds"] <= 0:
                raise ValueError("Invalid batch result")
        for r in replies.values():
            if r["correct"] is not True or not 0 < r["first"] <= r["seconds"]:
                raise ValueError("Incorrect code lookup or invalid first-token time")
        meta["batch_sum_s"] = sum(g["seconds"] for g in groups)
    elif "workload" in meta:
        raise ValueError("Unknown workload")
    elif "rounds" in meta:
        expected = {f"{i}-{name}-{kind}" for i in range(meta["rounds"])
                    for name in ("a", "b") for kind in ("first", "repeat")}
    else:
        expected = {"first", "active", "contender", "protected", "restored", "changed", "after-recovery"}
    if not replies or set(replies) != expected:
        raise ValueError("Incomplete trial")
    if meta["shared"]:
        samples = [r for r in records if r["event"] == "sample"]
        if not samples or samples[0]["phase"] != "opened" or samples[-1]["phase"] != "closed":
            raise ValueError("Missing pool lifetime")
        if samples[0]["observed_reserved_mib"] != 128 or samples[-1]["observed_reserved_mib"]:
            raise ValueError("Unexpected opening or closing reservation")
        for row in samples:
            if not 0 <= row["observed_reserved_mib"] <= meta["total_mib"] == row["total_mib"]:
                raise ValueError("Invalid sampled capacity")
    return meta, replies


def verify(control, candidate):
    old, before = control
    new, after = candidate
    for key in ("variants", "total_mib", "rounds", "workload", "serial"):
        if old.get(key) != new.get(key):
            raise ValueError(f"Changed {key}")
    if old["shared"] or before.keys() != after.keys():
        raise ValueError("Expected paired trials and a fixed baseline")
    for phase, a in before.items():
        b = after[phase]
        for key in ("server", "request_sha", "ids", "token_sha256", "text_sha256", "finish"):
            if a[key] != b[key]:
                raise ValueError(f"Changed {key} in {phase}")
        for key in ("prompt_tokens", "completion_tokens", "total_tokens", "completion_tokens_details"):
            if a["usage"].get(key) != b["usage"].get(key):
                raise ValueError(f"Changed {key} in {phase}")


def totals(run):
    setup, replies = run
    result = {"binary": setup["binary"], "shared": setup["shared"], "matching": len(replies),
              "cached": {k: r["usage"]["prompt_tokens_details"]["cached_tokens"] for k, r in replies.items()}}
    if setup.get("workload") == "fanout":
        result["sum_batch_s"] = setup["batch_sum_s"]
        result["worst_first_s"] = max(r["first"] for r in replies.values())
        if setup["rounds"] > 1:
            result["worst_switch_first_s"] = max(
                r["first"] for k, r in replies.items() if not k.startswith("0-"))
    elif "rounds" in setup:
        result["sum_request_s"] = sum(r["seconds"] for r in replies.values())
        result["median_repeat_s"] = statistics.median(
            r["seconds"] for k, r in replies.items() if k.endswith("-repeat"))
        if setup["rounds"] > 1:
            result["median_switch_s"] = statistics.median(
                r["seconds"] for k, r in replies.items() if not k.startswith("0-") and k.endswith("-first"))
    else:
        result["active_gap_s"] = replies["active"]["worst_gap"]
        result["contender_s"] = replies["contender"]["seconds"]
    return result


def main():
    cli = argparse.ArgumentParser(description="Check matched cache pool or contention runs")
    cli.add_argument("fixed", type=Path)
    cli.add_argument("candidate", type=Path)
    args = cli.parse_args()
    left, right = read(args.fixed), read(args.candidate)
    verify(left, right)
    print(json.dumps(dict(fixed=totals(left), candidate=totals(right)), indent=2))


if __name__ == "__main__":
    main()
