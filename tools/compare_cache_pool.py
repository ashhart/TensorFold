import argparse
import json
from pathlib import Path
import statistics
import math

from bench_burst_client import digest


def _non_neg_int(value):
    return type(value) is int and value >= 0


def _pos_finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def _non_neg_finite(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _sha64(value):
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        return len(bytes.fromhex(value)) == 32
    except ValueError:
        return False


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON value: {value}")


def read(path):
    with path.open() as f:
        records = [json.loads(line, parse_constant=_reject_constant) for line in f]
    if not records or not all(isinstance(r, dict) and isinstance(r.get("event"), str) for r in records):
        raise ValueError("Malformed receipt record")
    if records[0].get("event") != "setup":
        raise ValueError("Missing setup record")
    meta = records[0]
    if not _sha64(meta.get("binary")):
        raise ValueError("Missing binary fingerprint")
    variants = meta.get("variants")
    if type(meta.get("shared")) is not bool or not isinstance(variants, list) or len(variants) != 2:
        raise ValueError("Invalid server setup")
    replies = {}
    for r in records[1:]:
        if r["event"] == "setup":
            raise ValueError("Duplicate setup record")
        if r["event"] != "reply":
            continue
        phase = r.get("phase")
        if not isinstance(phase, str) or not phase:
            raise ValueError("Missing phase name")
        if phase in replies:
            raise ValueError(f"Duplicate phase {phase}")
        replies[phase] = r
        u = r.get("usage")
        if not isinstance(u, dict):
            raise ValueError(f"Invalid usage in {phase}")
        ids = r.get("ids")
        if (not isinstance(r.get("finish"), str) or not r["finish"]
                or not isinstance(ids, list) or not ids or not all(type(x) is int for x in ids)
                or not _non_neg_int(u.get("completion_tokens")) or len(ids) != u["completion_tokens"]):
            raise ValueError(f"Incomplete response in {phase}")
        if (not _non_neg_int(u.get("prompt_tokens")) or not _non_neg_int(u.get("total_tokens"))
                or u["total_tokens"] != u["prompt_tokens"] + u["completion_tokens"]):
            raise ValueError(f"Invalid usage in {phase}")
        details = u.get("prompt_tokens_details")
        if (not isinstance(details, dict) or not _non_neg_int(details.get("cached_tokens"))
                or not 0 <= details["cached_tokens"] <= u["prompt_tokens"]):
            raise ValueError(f"Invalid reuse in {phase}")
        for key in ("token_sha256", "text_sha256", "request_sha"):
            if not _sha64(r.get(key)):
                raise ValueError(f"Malformed {key} in {phase}")
        if r["token_sha256"] != digest(json.dumps(ids).encode()):
            raise ValueError(f"Token hash mismatch in {phase}")
        if not _pos_finite(r.get("seconds")):
            raise ValueError(f"Invalid elapsed time in {phase}")
    if meta.get("workload") == "fanout":
        if type(meta.get("rounds")) is not int or meta["rounds"] < 1:
            raise ValueError("Invalid rounds in setup")
        batches = {f"{i}-{server}": server for i in range(meta["rounds"]) for server in ("a", "b")}
        expected = {f"{phase}-{q}": server for phase, server in batches.items() for q in (17, 43, 75, 96)}
        groups = [r for r in records if r["event"] == "group"]
        if len(groups) != len(batches) or {g.get("phase") for g in groups} != batches.keys():
            raise ValueError("Missing batch results")
        for g in groups:
            if type(g.get("correct")) is not int or g["correct"] != 4 or not _pos_finite(g.get("seconds")):
                raise ValueError("Invalid batch result")
        for r in replies.values():
            if r.get("correct") is not True or not _pos_finite(r.get("first")) or r["first"] > r["seconds"]:
                raise ValueError("Incorrect code lookup or invalid first-token time")
        meta["batch_sum_s"] = sum(g["seconds"] for g in groups)
    elif "workload" in meta:
        raise ValueError("Unknown workload")
    elif "rounds" in meta:
        if type(meta["rounds"]) is not int or meta["rounds"] < 1:
            raise ValueError("Invalid rounds in setup")
        expected = {f"{i}-{name}-{kind}": name for i in range(meta["rounds"])
                    for name in ("a", "b") for kind in ("first", "repeat")}
    else:
        expected = {"first": "a", "active": "a", "contender": "b", "protected": "a",
                    "restored": "a", "changed": "a", "after-recovery": "b"}
    if replies.keys() != expected.keys():
        raise ValueError("Incomplete trial")
    for phase, server in expected.items():
        if replies[phase].get("server") != server:
            raise ValueError(f"Expected server {server} in {phase}")
    if "workload" not in meta and "rounds" not in meta:
        if not _non_neg_finite(replies["active"].get("worst_gap")):
            raise ValueError("Invalid worst_gap in active")
    if meta["shared"]:
        if type(meta.get("total_mib")) is not int or meta["total_mib"] <= 0:
            raise ValueError("Invalid total capacity")
        samples = [r for r in records if r["event"] == "sample"]
        if not samples or samples[0].get("phase") != "opened" or samples[-1].get("phase") != "closed":
            raise ValueError("Missing pool lifetime")
        if (type(samples[0].get("observed_reserved_mib")) is not int
                or samples[0]["observed_reserved_mib"] != 128
                or type(samples[-1].get("observed_reserved_mib")) is not int
                or samples[-1]["observed_reserved_mib"] != 0):
            raise ValueError("Unexpected opening or closing reservation")
        for row in samples:
            obs, cap = row.get("observed_reserved_mib"), row.get("total_mib")
            if type(obs) is not int or type(cap) is not int or not 0 <= obs <= meta["total_mib"] == cap:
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
