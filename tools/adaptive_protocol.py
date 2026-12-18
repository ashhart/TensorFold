"""Fixed serving workload and offline checks for adaptive lane experiments."""
import hashlib
import json
import math
import re
import statistics

SLOTS = ("A1", "B1", "B2", "A2")
FEATURES = ("TF_EDIT_CACHE", "TF_SUFFIX_VOTE", "TF_ADAPTIVE_DEPTH")
SWITCHES = tuple(key.removeprefix("TF_").lower() for key in FEATURES)
COUNTS = ("voted_tokens", "voted_accepted", "adjusted_estimates")
NAMES = ("prose", "code", "sampled", "edit0", "edit1", "edit2", "pattern")
IDENTITY = ("prompt_tokens", "ids_sha256", "body_sha256", "tokens", "token_sha256", "output_sha256", "finish")
SCHEDULE = [(name, mode) for name in NAMES for mode in ("plain", "draft")] + [
    ("prose", "pair"), ("code", "pair")]
VERSION = "adaptive-1"
TIMES = ("sent", "first", "last", "completed")
DIGESTS = ("model_sha256", "device_sha256", "launch_sha256", "client_sha256")
SIZES = ("reps", "tokens", "context", "lanes", "cache_gib", "ram_gib")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def cases(prefix, suffix):
    items = {
        "prose": "Explain why the same river can erode one bank and build up the other. Use a meander as an example.",
        "code": "Write a Python iterator that merges sorted event streams by timestamp. Explain the handling of ties.",
        "sampled": "Describe a quiet lighthouse at dawn from the perspective of someone finishing a night shift.",
        "pattern": ("Copy the pattern for each of the eight new locations. Use one sentence per line.\n"
                    "Lisbon is home to a research station near the old town.\n"
                    "Oslo is home to a research station by the sea.\n"
                    "Nairobi is home to a research station along the river.\n"
                    "Lima is home to a research station on a hill.\n"
                    "New locations are Seoul, Bergen, Jaipur, Quito, Dakar, Kyoto, Perth and Vienna."),
    }
    for index, marker in enumerate(("cedar", "quartz", "amber")):
        items[f"edit{index}"] = prefix + "\nThe selected material is " + marker + ".\n" + suffix + (
            "\nIdentify the selected material and explain how its properties might influence a designer.")
    return {name: {"name": name, "kind": "chat", "prompt": text} for name, text in items.items()}


def settings(name, rep):
    return (0.7 if name == "sampled" else 0.0), 1701 + rep


def require(ok, why):
    if not ok:
        raise ValueError(why)


def valid_hash(value, length=64):
    return isinstance(value, str) and re.fullmatch(rf"[a-f0-9]{{{length}}}", value) is not None


def natural(value):
    return type(value) is int and value >= 0


def positive(value):
    if type(value) not in (float, int):
        return False
    try:
        return math.isfinite(value) and value > 0
    except OverflowError:
        return False


def check_features(row, features, label):
    counters = row["adaptive"]
    if not features:
        require(counters is None, "switches enabled on control " + label)
        return
    require(isinstance(counters, dict) and all(counters[k] is (key in features)
            for k, key in zip(SWITCHES, FEATURES)), "server settings mismatch " + label)
    require(all(natural(counters[k]) for k in COUNTS), "invalid adaptive counters " + label)
    voted, kept, adjusted = (counters[k] for k in COUNTS)
    require(kept <= voted <= row["drafted"] and kept <= row["accepted"], "invalid vote counts " + label)
    require(not voted or counters["suffix_vote"], "unexpected votes " + label)
    require(not adjusted or counters["adaptive_depth"], "unexpected tuning " + label)


def check_row(row, name, mode, rep, target, features):
    label = f"{name}/{mode}/{rep}"
    require(isinstance(row, dict), "invalid row " + label)
    require(type(row.get("rep")) is int and (row.get("name"), row.get("mode"), row.get("rep")) == (name, mode, rep),
            "schedule mismatch " + label)
    require(type(row.get("temperature")) in (int, float) and type(row.get("seed")) is int
            and (row["temperature"], row["seed"]) == settings(name, rep), "sampling mismatch " + label)
    require(row.get("complete") is True and not row.get("error") and row.get("finish") in ("stop", "length"),
            "incomplete stream " + label)
    require(all(valid_hash(row.get(k)) for k in IDENTITY if k.endswith("sha256")), "missing digest " + label)
    require(natural(row.get("tokens")) and row["tokens"] == target, "reply length mismatch " + label)
    prompt, cached = row.get("prompt_tokens"), row.get("cached_tokens")
    require(natural(prompt) and prompt > 0 and natural(cached) and cached <= prompt, "invalid usage " + label)
    require(row.get("rendered") == prompt and natural(row.get("rendered")), "render length mismatch " + label)
    require(positive(row.get("ttft_s")) and positive(row.get("decode_tps")), "missing timing " + label)
    times = row.get("times_s")
    require(isinstance(times, dict), "invalid client timeline " + label)
    sent, first, last, completed = (times.get(k) for k in TIMES)
    require(all(positive(x) for x in (sent, first, last, completed)) and sent < first < last <= completed,
            "invalid client timeline " + label)
    require(math.isclose(row["ttft_s"], first - sent) and math.isclose(row["decode_tps"], (target - 1) / (last - first)),
            "client timing mismatch " + label)
    if name.startswith("edit"):
        require(prompt >= 8192, "short edit fixture " + label)
    require(mode == "draft" and name in ("edit1", "edit2") or cached == 0, "cold request reused state " + label)
    require(all(natural(row[k]) for k in ("drafted", "accepted", "rounds")) and
            row["rounds"] > 0 and row["accepted"] <= min(row["drafted"], target), "invalid draft evidence " + label)
    check_features(row, features, label)
    if mode == "plain":
        require(row["drafted"] == 0, "serial control drafted " + label)
    if mode == "pair":
        require(row["overlap"] is True and positive(row["aggregate_tps"]), "unmeasured overlap " + label)


def validate(report):
    require(isinstance(report, dict) and report.get("protocol") == VERSION and report.get("slot") in SLOTS,
            "unknown protocol or slot")
    config = report.get("config")
    require(isinstance(config, dict), "invalid configuration")
    require(valid_hash(report.get("binary_sha256")) and valid_hash(config.get("checkpoint"), 40),
            "unknown binary or weights")
    require(config.get("drafter") in ("none", "embedded") or valid_hash(config.get("drafter"), 40), "unknown drafter")
    require(all(valid_hash(config.get(k)) for k in DIGESTS), "identity missing")
    require(config.get("backend") in ("metal", "cuda", "hip"), "unknown backend")
    require(all(natural(config.get(k)) and config[k] > 0 for k in SIZES),
            "invalid configuration")
    require(2 <= config["reps"] <= 100 and config["lanes"] >= 2 and 16 <= config["tokens"] <= 4096 and
            config["context"] >= 13000 + config["tokens"], "invalid repetitions, context, tokens or lanes")
    features = report.get("features")
    require(isinstance(features, list) and features == sorted(set(features)) and set(features) <= set(FEATURES)
            and bool(features) == report["slot"].startswith("B"), "arm settings mismatch")
    require(natural(report.get("started_ns")) and report["started_ns"] > 0 and natural(report.get("ended_ns"))
            and report["started_ns"] < report["ended_ns"], "invalid capture interval")
    require(isinstance(report.get("rows"), list) and len(report["rows"]) == len(SCHEDULE) * config["reps"],
            "missing or extra requests")
    refs = {}
    previous = 0
    for index, row in enumerate(report["rows"]):
        rep, pos = divmod(index, len(SCHEDULE))
        name, mode = SCHEDULE[pos]
        check_row(row, name, mode, rep, config["tokens"], features)
        identity = tuple(row[k] for k in IDENTITY)
        require(refs.setdefault((name, rep), identity) == identity, f"serial mismatch {name}/{rep}")
        if (name, mode) == ("code", "pair"):
            pair = report["rows"][index - 1:index + 1]
            left, right = (r["times_s"] for r in pair)
            require(max(left["first"], right["first"]) < min(left["last"], right["last"]), "no concurrent decode")
            start = min(left["sent"], right["sent"])
            end = max(left["completed"], right["completed"])
            require(start >= previous and all(math.isclose(r["aggregate_tps"], 2 * config["tokens"] / (end - start))
                                              for r in pair), "inconsistent pair timing")
            previous = end
        elif mode != "pair":
            require(row["times_s"]["sent"] >= previous, "serial requests overlap")
            previous = row["times_s"]["completed"]
    require(any(r["accepted"] for r in report["rows"] if r["mode"] == "draft"), "no draft accepted")
    for switch, metric in (("TF_SUFFIX_VOTE", "voted_tokens"), ("TF_ADAPTIVE_DEPTH", "adjusted_estimates")):
        if switch in features:
            require(any(row["adaptive"][metric] for row in report["rows"]), "no measured activity for " + switch)
    return refs


def metrics(reports, name, mode):
    rows = [r for report in reports for r in report["rows"] if (r["name"], r["mode"]) == (name, mode)]
    def median(key):
        return statistics.median(r[key] for r in rows)

    first = sorted(r["ttft_s"] for r in rows)
    drafted = sum(r["drafted"] for r in rows)
    activity = {key: sum((r["adaptive"] or {}).get(key, 0) for r in rows) for key in COUNTS}
    return {"samples": len(rows), **activity, "ttft_median_s": median("ttft_s"),
            "ttft_p95_s": first[math.ceil(0.95 * len(first)) - 1],
            "rounds_median": median("rounds"), "drafted": drafted, "accepted": sum(r["accepted"] for r in rows),
            "decode_median_tps": median("decode_tps"), "cached_median": median("cached_tokens"),
            "acceptance": sum(r["accepted"] for r in rows) / drafted if drafted else None,
            "pair_total_tps": median("aggregate_tps") if mode == "pair" else None}


def compare(reports):
    require(isinstance(reports, (list, tuple)) and len(reports) == len(SLOTS)
            and all(isinstance(r, dict) for r in reports)
            and tuple(r.get("slot") for r in reports) == SLOTS, "expected A1 B1 B2 A2")
    identities = [validate(r) for r in reports]
    for i, report in enumerate(reports):
        require(report["config"] == reports[0]["config"], "configuration mismatch")
        require(report["binary_sha256"] == reports[0]["binary_sha256"], "binary mismatch")
        require(identities[i] == identities[0], "cross-run token, fixture or output drift")
        if i:
            require(report["started_ns"] > reports[i - 1]["ended_ns"], "captures overlap or are out of order")
    require(reports[1]["features"] == reports[2]["features"], "candidate settings changed")
    if "TF_EDIT_CACHE" in reports[1]["features"]:
        for report in reports[1:3]:
            for row in report["rows"]:
                if (row["name"], row["mode"]) == ("edit2", "draft"):
                    require(row["cached_tokens"] >= 2048, "edited prefix reuse unproven")
    cells = {}
    for name, mode in SCHEDULE:
        a = metrics(reports[::3], name, mode)
        b = metrics(reports[1:3], name, mode)
        early, late = (metrics([reports[i]], name, mode)["decode_median_tps"] for i in (0, 3))
        drift = 100 * (late / early - 1)
        decode_change = 100 * (b["decode_median_tps"] / a["decode_median_tps"] - 1)
        ttft_change = 100 * (b["ttft_median_s"] / a["ttft_median_s"] - 1)
        require(all(math.isfinite(x) for x in (drift, decode_change, ttft_change)), "non-finite comparison metric")
        cells[name + "/" + mode] = {"control": a, "candidate": b,
            "control_decode_drift_pct": drift,
            "decode_change_pct": decode_change,
            "ttft_change_pct": ttft_change}
    return {"protocol": VERSION, "paired_tokens_equal": True, "features": reports[1]["features"],
            "binary_sha256": reports[0]["binary_sha256"],
            "config": {k: reports[0]["config"][k] for k in (*DIGESTS, *SIZES, "backend", "checkpoint", "drafter")},
            "inputs": [digest(r) for r in reports], "cells": cells}
